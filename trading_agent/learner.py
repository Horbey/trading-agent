"""Self-improvement loop: champion / challenger with walk-forward validation.

1. Reflect on recent trades (live journal + in-sample backtest) -> mistake tags.
2. Generate challengers: mistake-driven nudges, learned allocation weights, optional LLM
   proposals and small random perturbations (exploration).
3. Score every candidate on several consecutive walk-forward folds (default 5 x 9 months, i.e.
   different regimes / cycle phases). A challenger replaces the champion only if it wins the
   majority of folds, improves the mean score by a margin, is not clearly worse in the most
   recent fold and stays inside the drawdown limit in every fold.
4. Everything (candidates, verdicts, lessons) is written to the journal; old versions are kept
   so the agent can roll back if live results diverge from expectations.
5. Memory: a candidate that failed against the current champion is not tested again for
   RETEST_AFTER_MS; retired versions compete again in every cycle (the market may have turned back
   in their favour); versions that were rolled back after live losses are never re-adopted as they were.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from typing import Callable, Optional

from .backtest import MarketHistory, run_backtest
from .config import HardLimits, StrategyParams, param_space
from .journal import Journal
from .reflection import bucket_weight_update, classify, hypotheses, summarize

MONTH_MS = 30 * 86_400_000
RETEST_AFTER_MS = 56 * 86_400_000   # 8 weeks: the 45-month test window has barely moved before that
MAX_COMEBACKS = 10                  # retired versions re-tested per cycle (longest untested first)


@dataclass
class Evaluation:
    name: str
    params: StrategyParams
    folds: list[dict]          # metrics per walk-forward fold, oldest first

    @property
    def scores(self) -> list[float]:
        return [max(-FOLD_SCORE_CAP, min(FOLD_SCORE_CAP, f["score"])) for f in self.folds]

    @property
    def mean_score(self) -> float:
        return sum(self.scores) / len(self.scores)

    def summary(self) -> dict:
        return {"mean_score": round(self.mean_score, 4),
                "fold_scores": [round(x, 3) for x in self.scores],
                "fold_returns": [f["total_return"] for f in self.folds],
                "worst_drawdown": max(f["max_drawdown"] for f in self.folds),
                "trades": sum(f["trades"] for f in self.folds)}


FOLD_SCORE_CAP = 5.0   # one spectacular fold must not dominate the decision


def make_folds(now_ms: int, n_folds: int = 5, fold_months: int = 9) -> list[tuple[int, int]]:
    """Consecutive, non-overlapping out-of-sample windows ending now (oldest first).
    5 x 9 months covers ~3.75 years: bull, bear and sideways phases of the 4-year cycle."""
    length = fold_months * MONTH_MS
    return [(now_ms - (k + 1) * length, now_ms - k * length) for k in range(n_folds)][::-1]


def evaluate(name: str, p: StrategyParams, history: MarketHistory, limits: HardLimits,
             folds: list[tuple[int, int]]) -> Evaluation:
    frames = history.frames(p)
    return Evaluation(name, p, [run_backtest(history, p, limits, s, e, frames=frames).metrics for s, e in folds])


def accept(ch: Evaluation, champ: Evaluation, limits: HardLimits, margin: float = 0.10) -> tuple[bool, str]:
    """Robustness gate. A challenger must:
    - stay inside the drawdown limit in EVERY fold,
    - win the majority of folds (works across regimes, not only the latest one),
    - improve the mean fold score by a margin,
    - not be clearly worse in the most recent fold (the market we trade now)."""
    n = len(ch.folds)
    worst_dd = max(f["max_drawdown"] for f in ch.folds)
    if worst_dd > limits.max_validation_drawdown:
        return False, f"fold drawdown {worst_dd:.1%} above limit"
    if sum(f["trades"] for f in ch.folds) < 4 * n:
        return False, "too few trades"
    diffs = [c - b for c, b in zip(ch.scores, champ.scores)]
    wins = sum(d > 0 for d in diffs)
    # Folds where the change makes no difference at all
    # are neutral, not losses: the majority is counted among the folds the change actually affects.
    changed = sum(abs(d) > 1e-9 for d in diffs)
    if changed < 2 or wins < math.ceil(0.6 * changed):
        return False, f"not robust: better in only {wins}/{changed} affected folds"
    gain = ch.mean_score - champ.mean_score
    if gain <= max(abs(champ.mean_score) * margin, 0.05):
        return False, f"mean fold score gain too small ({gain:+.3f})"
    if diffs[-1] < -max(abs(champ.scores[-1]) * 0.25, 0.1):
        return False, "clearly worse in the most recent fold"
    return True, f"mean fold score {champ.mean_score:.3f} -> {ch.mean_score:.3f}, wins {wins}/{n} folds"


def perturb(p: StrategyParams, rng: random.Random, n_changes: int = 2) -> tuple[str, StrategyParams]:
    """Move n_changes parameters by 1-2 steps. Values are clamped to the bounds; a move that the
    clamp would turn into a no-op (parameter already at its limit) goes the other way instead."""
    space = param_space(p.bar_scale)
    names = rng.sample(sorted(space), n_changes)
    changes = {}
    for name in names:
        lo, hi, step = space[name]
        cur = getattr(p, name)
        delta = rng.choice((-2, -1, 1, 2)) * step
        if not lo <= cur + delta <= hi:
            delta = -delta
        changes[name] = min(max(cur + delta, lo), hi)
    new = p.with_changes(**changes)
    label = ", ".join(f"{k} {getattr(p, k)}->{getattr(new, k)}" for k in changes)
    return "explore " + label, new


def reflect_trades(journal: Journal, candles_by_symbol: dict) -> list[tuple[dict, list[str]]]:
    """Tag live trades that have enough post-exit data and store the tags + lessons."""
    tagged = []
    for t in journal.unreflected():
        tags = classify(t, candles_by_symbol.get(t["symbol"], []))
        if tags is None:
            continue
        journal.mark_reflected(t["id"], tags)
        journal.lesson("reflection", "trade", f"{t['symbol']} {t['side']} {t['strategy']} "
                       f"{t['r_multiple']:+.2f}R ({t['exit_reason']}): {', '.join(tags)}",
                       {"trade_id": t["id"], "tags": tags})
        tagged.append((t, tags))
    return tagged


def comebacks(journal: Journal) -> tuple[list[tuple[str, StrategyParams]], set[str]]:
    """(retired versions that may compete again, fingerprints banned because they failed live)."""
    tested = journal.last_tested()
    banned, retired = set(), {}
    for v in journal.versions():
        p = StrategyParams.from_dict(json.loads(v["params"]))
        if v["status"] == "rolled_back":
            banned.add(p.fingerprint())
        elif v["status"] == "retired":
            retired.setdefault(p.fingerprint(), (f"comeback of {v['version']}", p))
    order = sorted((fp for fp in retired if fp not in banned), key=lambda fp: tested.get(fp, 0))
    return [retired[fp] for fp in order[:MAX_COMEBACKS]], banned


def improve(history: MarketHistory, journal: Journal, limits: HardLimits = HardLimits(),
            now_ms: Optional[int] = None, n_folds: int = 5, fold_months: int = 9,
            n_explore: int = 12, seed: Optional[int] = None,
            llm_proposer: Optional[Callable[[dict], list[tuple[str, StrategyParams]]]] = None,
            log: Callable[[str], None] = print) -> dict:
    now_ms = now_ms or max(b.close_time for bars in history.bars.values() for b in bars)
    folds = make_folds(now_ms, n_folds, fold_months)
    rng = random.Random(seed)

    version, champ_p = journal.champion()
    champ = evaluate(version, champ_p, history, limits, folds)
    cs = champ.summary()
    log(f"champion {version}: mean fold score {cs['mean_score']}, fold scores {cs['fold_scores']}, "
        f"fold returns {cs['fold_returns']}, worst DD {cs['worst_drawdown']:.1%}")

    # --- learn from mistakes: in-sample backtest trades + live trades ------------------------
    bt = run_backtest(history, champ_p, limits, folds[0][0], folds[-1][1])
    bt_rows = [t.to_row() for t in bt.trades]
    tagged = [(r, tags) for r in bt_rows
              if (tags := classify(r, history.bars[r["symbol"]])) is not None]
    live_rows = journal.trades(limit=500)
    tagged += [(t, t["tags"]) for t in live_rows if t["reflected"]]
    for line in summarize(tagged)[:6]:
        log("  mistake pattern: " + line)

    old_versions, banned = comebacks(journal)
    comeback_fps = {p.fingerprint() for _, p in old_versions}
    known_bad = (journal.rejected_since(version, now_ms - RETEST_AFTER_MS) | banned) - comeback_fps
    candidates: list[tuple[str, StrategyParams]] = old_versions + hypotheses(tagged, champ_p)
    weighted, wreport = bucket_weight_update(bt_rows + live_rows, champ_p)
    candidates.append(("learned allocation weights", weighted))
    # exploration: draw again when an idea is already known to fail, so every cycle covers new ground
    taken = known_bad | {champ_p.fingerprint()} | {p.fingerprint() for _, p in candidates}
    found = 0
    for _ in range(n_explore * 20):
        if found >= n_explore:
            break
        name, p = perturb(champ_p, rng)
        if p.fingerprint() not in taken:
            taken.add(p.fingerprint())
            candidates.append((name, p))
            found += 1
    if llm_proposer:
        try:
            candidates += llm_proposer({"champion": champ_p.to_dict(), "walk_forward": cs, "fold_metrics": champ.folds,
                                        "mistakes": summarize(tagged), "bucket_report": wreport,
                                        "recent_live_trades": live_rows[:30]})
        except Exception as exc:  # LLM is optional; never let it break learning
            log(f"  LLM review skipped: {type(exc).__name__}")

    seen, results, skipped = {champ_p.fingerprint()}, [], 0
    for name, p in candidates:
        if p.fingerprint() in seen:
            continue
        seen.add(p.fingerprint())
        if p.fingerprint() in known_bad:
            skipped += 1
            log(f"  skip {name}: already rejected (memory)")
            continue
        ev = evaluate(name, p, history, limits, folds)
        ok, why = accept(ev, champ, limits)
        results.append((ev, ok, why))
        # no effect in any fold is no evidence: don't remember it
        if any(abs(x - y) > 1e-9 for x, y in zip(ev.scores, champ.scores)):
            journal.record_experiment(p.fingerprint(), version, name, now_ms, ok, ev.mean_score, why)
        log(f"  {'PASS' if ok else 'fail'} {name}: mean {ev.mean_score:.3f} - {why}")

    winners = [r for r in results if r[1]]
    summary = {"champion": version, "champion_walk_forward": cs, "candidates": len(results),
               "skipped_known_bad": skipped, "adopted": None}
    if winners:
        best = max(winners, key=lambda r: r[0].mean_score)[0]
        new_version = journal.next_version_name()
        journal.set_status(version, "retired")
        journal.save_version(new_version, best.params, version, "champion", best.name, best.summary())
        journal.lesson("learner", "adoption", f"Adopted {new_version} ({best.name}): mean walk-forward score "
                       f"{champ.mean_score:.3f} -> {best.mean_score:.3f}", {"from": version, "to": new_version})
        summary["adopted"] = new_version
        log(f"ADOPTED {new_version}: {best.name}")
    else:
        journal.lesson("learner", "no_change", f"Kept {version}: none of {len(results)} challengers beat it out-of-sample.")
        log(f"kept champion {version}")
    journal.update_metrics(version, cs)
    return summary


def check_rollback(journal: Journal, mode: str, min_trades: int = 15, threshold_r: float = -0.3,
                   log: Callable[[str], None] = print) -> Optional[str]:
    """If the live champion clearly under-performs, revert to its parent version."""
    version, _ = journal.champion()
    trades = [t for t in journal.trades(mode=mode) if t["params_version"] == version]
    if len(trades) < min_trades:
        return None
    avg_r = sum(t["r_multiple"] for t in trades) / len(trades)
    if avg_r >= threshold_r:
        return None
    parent = next((v["parent"] for v in journal.versions() if v["version"] == version), None)
    if not parent:
        return None
    journal.set_status(version, "rolled_back")
    journal.set_status(parent, "champion")
    journal.lesson("learner", "rollback", f"Rolled back {version} -> {parent}: live expectancy {avg_r:.2f}R "
                   f"over {len(trades)} trades", {"from": version, "to": parent})
    log(f"ROLLBACK {version} -> {parent}")
    return parent
