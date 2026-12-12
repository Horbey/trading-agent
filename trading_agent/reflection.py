"""Learning from mistakes: classify every closed trade, then turn recurring mistakes into
concrete, bounded parameter hypotheses. Hypotheses are only *candidates* - the learner
adopts them only if they also win out-of-sample."""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from typing import Optional

from .config import TREND_STRATEGIES, StrategyParams

POST_EXIT_BARS = 12   # look 12 bars past the exit (scales with the trade's timeframe and R size)

TAG_TEXT = {
    "STOPPED_THEN_REVERSED": "Stopped out, then price moved >=1.5R in the trade's direction: stop too tight / too close to noise.",
    "GAVE_BACK_PROFIT": "Trade reached >=2R open profit but finished below +0.5R: trailing stop too loose.",
    "EXITED_TOO_EARLY": "Profitable exit, but price ran another >=2R afterwards: trailing stop too tight.",
    "WEAK_TREND_ENTRY": "Losing trend trade entered while the regime trend was weak.",
    "AGAINST_CYCLE": "Loss on the side the 4-year cycle argued against (long in BEAR / short in EARLY_BULL).",
    "HIGH_VOL_ENTRY": "Loss after entering during extreme volatility (top-decile ATR%).",
    "CHASED_EXTENSION": "Loss after entering >2.5 ATR away from the fast EMA (chased the move).",
    "TIME_DECAY": "Closed by the time stop without reaching the objective.",
    "CLEAN_WIN": "Worked as designed.",
    "CLEAN_LOSS": "Valid setup that simply failed (acceptable cost of business).",
}


def post_exit_excursion_r(trade: dict, candles: list) -> Optional[float]:
    """Max move in the trade's direction after exit, in R units. None if not enough bars yet."""
    start = bisect.bisect_left(candles, trade["exit_time"], key=lambda c: c.open_time)
    after = candles[start:start + POST_EXIT_BARS]
    if len(after) < POST_EXIT_BARS:
        return None
    unit = abs(trade["entry_price"] - trade["initial_stop"])
    if unit <= 0:
        return 0.0
    if trade["side"] == "LONG":
        return (max(c.high for c in after) - trade["exit_price"]) / unit
    return (trade["exit_price"] - min(c.low for c in after)) / unit


def classify(trade: dict, candles: list) -> Optional[list[str]]:
    """Return mistake tags for one closed trade (dict as stored in the journal)."""
    post = post_exit_excursion_r(trade, candles)
    if post is None:
        return None
    ctx = trade.get("context") or {}
    r, mfe = trade["r_multiple"], trade["mfe_r"]
    tags = []
    if trade["exit_reason"] == "STOP" and r < 0 and post >= 1.5:
        tags.append("STOPPED_THEN_REVERSED")
    if mfe >= 2.0 and r < 0.5:
        tags.append("GAVE_BACK_PROFIT")
    if r > 0 and post >= 2.0 and trade["exit_reason"] in ("STOP", "TIME_STOP"):
        tags.append("EXITED_TOO_EARLY")
    if r < 0:
        if trade["strategy"] in TREND_STRATEGIES and abs(ctx.get("regime_strength") or 0) < 0.75:
            tags.append("WEAK_TREND_ENTRY")
        phase = ctx.get("cycle_phase")
        if (trade["side"] == "LONG" and phase == "BEAR") or (trade["side"] == "SHORT" and phase == "EARLY_BULL"):
            tags.append("AGAINST_CYCLE")
        if (ctx.get("atr_pct_rank") or 0) >= 0.9:
            tags.append("HIGH_VOL_ENTRY")
        ext = ctx.get("extension_atr")
        if ext is not None and abs(ext) > 2.5:
            tags.append("CHASED_EXTENSION")
    if trade["exit_reason"] == "TIME_STOP" and r < 0.5:
        tags.append("TIME_DECAY")
    if not tags:
        tags.append("CLEAN_WIN" if r > 0 else "CLEAN_LOSS")
    return tags


def hypotheses(tagged: list[tuple[dict, list[str]]], p: StrategyParams, min_count: int = 3) -> list[tuple[str, StrategyParams]]:
    """Turn recurring mistakes into candidate parameter sets (each a single, bounded nudge)."""
    counts = Counter(tag for _, tags in tagged for tag in tags)
    n_all = max(len(tagged), 1)
    n_loss = max(sum(1 for t, _ in tagged if t["r_multiple"] < 0), 1)
    out: list[tuple[str, StrategyParams]] = []

    def frequent(tag):
        # mistake tags are measured against the trades they can occur in
        base = n_all if tag in ("GAVE_BACK_PROFIT", "EXITED_TOO_EARLY", "TIME_DECAY") else n_loss
        return counts[tag] >= min_count and counts[tag] / base >= 0.15

    if frequent("STOPPED_THEN_REVERSED"):
        out.append(("widen stops (stopped then reversed)", p.with_changes(stop_atr=p.stop_atr + 0.5)))
        out.append(("widen MR stops (stopped then reversed)", p.with_changes(mr_stop_atr=p.mr_stop_atr + 0.5)))
    if frequent("GAVE_BACK_PROFIT"):
        out.append(("tighter trailing (gave back profit)", p.with_changes(trail_atr=p.trail_atr - 0.5)))
        out.append(("earlier breakeven (gave back profit)", p.with_changes(breakeven_at_r=max(p.breakeven_at_r - 0.5, 0.5))))
    if frequent("EXITED_TOO_EARLY"):
        out.append(("looser trailing (exited too early)", p.with_changes(trail_atr=p.trail_atr + 0.5)))
    if frequent("WEAK_TREND_ENTRY"):
        out.append(("demand stronger trend", p.with_changes(regime_min_strength=p.regime_min_strength + 0.25)))
        out.append(("demand higher ADX", p.with_changes(regime_adx_min=p.regime_adx_min + 2)))
    if frequent("CHASED_EXTENSION"):
        out.append(("longer breakout lookback (chasing)", p.with_changes(donchian_len=p.donchian_len + 10 * p.bar_scale)))
    if frequent("TIME_DECAY"):
        out.append(("shorter time stop", p.with_changes(max_bars_in_trade=p.max_bars_in_trade - 12 * p.bar_scale)))
    if frequent("AGAINST_CYCLE"):
        # Cycle bias is already applied; reduce the counter-cycle weights further in the matching regimes.
        w = dict(p.weights)
        for k in w:
            regime, _strat, side = k.split("/")
            if (side == "LONG" and regime == "BEAR") or (side == "SHORT" and regime == "BULL"):
                w[k] = w[k] * 0.5
        out.append(("cut counter-cycle allocations", p.with_changes(weights=w)))
    return out


def bucket_weight_update(trades: list[dict], p: StrategyParams, prior_n: float = 10.0,
                         prior_r: float = 0.1) -> tuple[StrategyParams, dict]:
    """Bayesian-shrunk expectancy per regime/strategy/side bucket -> scaled allocation weight.
    Losing buckets get cut (down to 0), winning buckets are restored, never above 1."""
    buckets = defaultdict(list)
    for t in trades:
        buckets[f"{t.get('regime')}/{t['strategy']}/{t['side']}"].append(t["r_multiple"])
    w = dict(p.weights)
    report = {}
    for key, rs in buckets.items():
        if key not in w or w[key] == 0 and sum(rs) <= 0:
            continue
        post = (sum(rs) + prior_n * prior_r) / (len(rs) + prior_n)
        factor = max(0.0, min(1.0 + 1.5 * post, 1.25))
        if len(rs) >= 20 and post < -0.2:
            factor = 0.0
        new = round(min(max(w[key] * factor if w[key] > 0 else 0.25 * factor, 0.0), 1.0), 3)
        report[key] = {"n": len(rs), "posterior_r": round(post, 3), "old": w[key], "new": new}
        w[key] = new
    return p.with_changes(weights=w), report


def summarize(tagged: list[tuple[dict, list[str]]]) -> list[str]:
    counts = Counter(tag for _, tags in tagged for tag in tags)
    return [f"{tag} x{n}: {TAG_TEXT.get(tag, '')}" for tag, n in counts.most_common()]
