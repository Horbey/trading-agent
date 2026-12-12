"""Offline tests (no network). Run:  python3 -m unittest discover -s tests -v"""
from __future__ import annotations

import math
import random
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from trading_agent import indicators as ind
from trading_agent.backtest import run_backtest
from trading_agent.config import HardLimits, StrategyParams, PARAM_SPACE
from trading_agent.cycle import classify_phase, cycle_state
from trading_agent.data import Candle
from trading_agent.engine import Engine, SimBroker
from trading_agent.journal import Journal
from trading_agent.learner import RETEST_AFTER_MS, Evaluation, accept, comebacks, improve
from trading_agent.reflection import classify, hypotheses
from trading_agent.regime import regime_series
from trading_agent.risk import position_size
from trading_agent.strategies import Signal
from trading_agent.synthetic import DAY, H4, make_candles, ms, synthetic_history


class IndicatorTests(unittest.TestCase):
    def test_sma_ema(self):
        self.assertEqual(ind.sma([1, 2, 3, 4], 2), [None, 1.5, 2.5, 3.5])
        e = ind.ema([1, 2, 3, 4, 5], 3)
        self.assertIsNone(e[1])
        self.assertAlmostEqual(e[2], 2.0)
        self.assertAlmostEqual(e[3], 3.0)

    def test_rsi_bounds_and_trend(self):
        up = [100 + i for i in range(40)]
        self.assertEqual(ind.rsi(up, 14)[-1], 100.0)
        down = [100 - i for i in range(40)]
        self.assertLess(ind.rsi(down, 14)[-1], 1)

    def test_atr_constant_range(self):
        n = 30
        a = ind.atr([11.0] * n, [9.0] * n, [10.0] * n, 14)
        self.assertAlmostEqual(a[-1], 2.0)
        self.assertIsNone(a[13])

    def test_fast_rolling_versions_match_naive(self):
        rng = random.Random(5)
        xs = [100 + rng.gauss(0, 5) for _ in range(300)]
        hs = [x + abs(rng.gauss(0, 1)) for x in xs]
        ls = [x - abs(rng.gauss(0, 1)) for x in xs]
        mid, up, lo = ind.bollinger(xs, 20, 2.0)
        for i in range(19, 300):
            w = xs[i - 19:i + 1]
            m = sum(w) / 20
            sd = math.sqrt(sum((v - m) ** 2 for v in w) / 20)
            self.assertAlmostEqual(up[i], m + 2 * sd, places=6)
        dh, dl = ind.donchian_prior(hs, ls, 15)
        for i in range(15, 300):
            self.assertEqual(dh[i], max(hs[i - 15:i]))
            self.assertEqual(dl[i], min(ls[i - 15:i]))
        vals = [None if i % 17 == 0 else x for i, x in enumerate(xs)]
        rank = ind.rolling_percentile_rank(vals, 40)
        for i in range(40, 300):
            hist = [v for v in vals[i - 40:i] if v is not None]
            expect = None if vals[i] is None else sum(1 for v in hist if v <= vals[i]) / len(hist)
            self.assertEqual(rank[i], expect)

    def test_donchian_excludes_current_bar(self):
        hi, lo = ind.donchian_prior([1, 2, 3, 10], [1, 1, 1, 1], 3)
        self.assertEqual(hi[3], 3)           # bar 3's own high (10) is not included


class CycleTests(unittest.TestCase):
    def test_phase_classification(self):
        self.assertEqual(classify_phase(200, 5, 0.05, 1200), "EARLY_BULL")
        self.assertEqual(classify_phase(530, 3, 0.02, 900), "LATE_BULL")
        self.assertEqual(classify_phase(650, 120, 0.45, 800), "BEAR")
        self.assertEqual(classify_phase(960, 425, 0.6, 497), "BOTTOMING")
        self.assertEqual(classify_phase(1300, 700, 0.2, 150), "PRE_HALVING")

    def test_cycle_state_uses_only_past_data(self):
        start = ms(date(2024, 4, 20))
        prices = [60_000 * (1.002 ** i) for i in range(530)] + [60_000 * (1.002 ** 530) * (0.997 ** i) for i in range(430)]
        daily = make_candles(prices, start, DAY, 0.001)
        st = cycle_state(daily, as_of_ms=daily[500].open_time)
        self.assertEqual(st.phase, "LATE_BULL")
        st = cycle_state(daily)
        self.assertIn(st.phase, ("BEAR", "BOTTOMING"))
        self.assertGreater(st.drawdown_from_high, 0.3)
        self.assertLessEqual(st.long_bias, 1.0)
        self.assertLessEqual(st.short_bias, 1.0)


class TimeframeParamTests(unittest.TestCase):
    def test_defaults_scale_with_timeframe(self):
        from trading_agent.config import defaults_for, param_space
        same, scaled = defaults_for("1h", False), defaults_for("1h", True)
        self.assertEqual(same.ema_fast, 20)
        self.assertEqual(scaled.ema_fast, 80)                 # same 80-hour horizon as EMA20 on 4h
        self.assertAlmostEqual(scaled.stop_atr, 4.0)          # 2 x sqrt(4): same price distance
        self.assertEqual(param_space(16)["donchian_len"][1], 60 * 16)
        self.assertEqual(defaults_for("4h").to_dict(), StrategyParams().to_dict())


class RegimeTests(unittest.TestCase):
    def test_bull_bear_sideways(self):
        start = ms(date(2020, 1, 1))
        rng = random.Random(7)
        bull = make_candles([100 * 1.004 ** i * (1 + rng.gauss(0, .003)) for i in range(400)], start, DAY)
        bear = make_candles([100 * 0.996 ** i * (1 + rng.gauss(0, .003)) for i in range(400)], start, DAY)
        flat = make_candles([100 + 3 * math.sin(i / 5) for i in range(400)], start, DAY, 0.002)
        self.assertEqual(regime_series(bull)[-1].label, "BULL")
        self.assertEqual(regime_series(bear)[-1].label, "BEAR")
        self.assertEqual(regime_series(flat)[-1].label, "SIDEWAYS")


class RiskTests(unittest.TestCase):
    def sig(self, entry=100.0, stop=95.0, side="LONG", mult=1.0):
        return Signal("BTCUSDT", "trend_breakout", side, entry, stop, "t", risk_multiplier=mult)

    def test_risk_never_exceeds_one_percent(self):
        lim = HardLimits()
        qty, risk, _ = position_size(self.sig(), 10_000, 1e9, lim)
        self.assertLessEqual(qty * 5, 10_000 * lim.max_risk_per_trade + 1e-9)

    def test_leverage_cap(self):
        qty, _, _ = position_size(self.sig(stop=99.99), 10_000, 1e9, HardLimits())
        self.assertLessEqual(qty * 100, 10_000 * 2 + 1e-6)

    def test_invalid_stop_and_exhausted_budget(self):
        self.assertEqual(position_size(self.sig(stop=101), 10_000, 1e9, HardLimits())[0], 0)
        self.assertEqual(position_size(self.sig(), 10_000, 0.0, HardLimits())[0], 0)
        self.assertEqual(position_size(self.sig(mult=1.5), 10_000, 1e9, HardLimits())[0], 0)


class BrokerEngineTests(unittest.TestCase):
    def test_stop_gap_fills_at_open_and_accounts_fees(self):
        b = SimBroker(10_000, HardLimits())
        bar = Candle(0, 100, 101, 99, 100, 1, H4 - 1)
        pos = b.open(Signal("BTCUSDT", "trend_breakout", "LONG", 100, 95, "t", 1.0), 10, bar, "v")
        gap = Candle(H4, 90, 91, 85, 88, 1, 2 * H4 - 1)
        ct = b.check_stop("BTCUSDT", gap)
        self.assertEqual(ct.exit_reason, "STOP")
        self.assertLess(ct.exit_price, 90.01)
        self.assertLess(ct.r_multiple, -1.5)        # gap risk is real and recorded
        self.assertAlmostEqual(b.balance, 10_000 + ct.pnl, places=6)

    def test_funding_scales_with_bar_length(self):
        costs = []
        for step in (900_000, H4):
            b = SimBroker(10_000, HardLimits())
            bar = Candle(0, 100, 101, 99, 100, 1, step - 1)
            b.open(Signal("BTCUSDT", "trend_breakout", "LONG", 100, 95, "t", 1.0), 10, bar, "v")
            before = b.balance
            b.charge_funding("BTCUSDT", Candle(step, 100, 101, 99, 100, 1, 2 * step - 1))
            costs.append(before - b.balance)
        self.assertAlmostEqual(costs[1] / costs[0], 16.0)

    def test_backtest_runs_and_respects_limits(self):
        h = synthetic_history()
        res = run_backtest(h, StrategyParams(), HardLimits())
        self.assertGreater(res.metrics["trades"], 5)
        for t in res.trades:
            self.assertLessEqual(t.position.risk_amount, res.initial_equity * 3 * 0.0101)   # equity can grow
            self.assertLessEqual(t.position.qty * t.position.entry_price,
                                 max(e for _, e in res.equity_curve) * 2.01)

    def test_no_lookahead_in_regime_alignment(self):
        h = synthetic_history(400)
        f = h.frames(StrategyParams())["BTCUSDT"]
        for i in range(250, 400 * 6, 97):
            r = f.regime[i]
            bar = f.candles[i]
            j = max(k for k, d in enumerate(h.daily["BTCUSDT"]) if d.close_time <= bar.close_time)
            self.assertEqual(r.close, h.daily["BTCUSDT"][j].close)


class ReflectionLearnerTests(unittest.TestCase):
    def trade(self, **kw):
        base = dict(id="x", symbol="BTCUSDT", side="LONG", strategy="trend_breakout", entry_price=100,
                    initial_stop=95, exit_price=95, exit_time=0, exit_reason="STOP", r_multiple=-1.0,
                    mfe_r=0.2, context={"regime_strength": 0.4, "cycle_phase": "BEAR"})
        base.update(kw)
        return base

    def test_classify_stopped_then_reversed(self):
        after = make_candles([96, 100, 104, 106] + [105] * 10, 0, H4, 0.0)
        tags = classify(self.trade(), after)
        self.assertIn("STOPPED_THEN_REVERSED", tags)
        self.assertIn("WEAK_TREND_ENTRY", tags)
        self.assertIn("AGAINST_CYCLE", tags)
        self.assertIsNone(classify(self.trade(), after[:3]))    # waits for post-exit data

    def test_hypotheses_are_bounded(self):
        p = StrategyParams(stop_atr=PARAM_SPACE["stop_atr"][1])
        tagged = [(self.trade(), ["STOPPED_THEN_REVERSED"])] * 10
        for _, cand in hypotheses(tagged, p):
            for k, (lo, hi, _) in PARAM_SPACE.items():
                self.assertTrue(lo <= getattr(cand, k) <= hi)
            self.assertTrue(all(0 <= w <= 1 for w in cand.weights.values()))

    def test_accept_requires_majority_of_folds(self):
        lim = HardLimits()
        f = lambda s, dd=0.1: {"score": s, "max_drawdown": dd, "trades": 10, "total_return": 0}
        champ = Evaluation("c", StrategyParams(), [f(1), f(1), f(1), f(1), f(1)])
        lucky = Evaluation("l", StrategyParams(), [f(0.5), f(0.5), f(0.5), f(0.9), f(5)])
        robust = Evaluation("r", StrategyParams(), [f(1.3), f(1.2), f(0.9), f(1.4), f(1.2)])
        risky = Evaluation("x", StrategyParams(), [f(3, 0.4)] * 5)
        self.assertFalse(accept(lucky, champ, lim)[0])
        self.assertTrue(accept(robust, champ, lim)[0])
        self.assertFalse(accept(risky, champ, lim)[0])

    def test_improve_keeps_history_and_never_touches_hard_limits(self):
        h = synthetic_history()
        with tempfile.TemporaryDirectory() as d:
            j = Journal(Path(d) / "a.sqlite")
            lim = HardLimits()
            improve(h, j, lim, n_folds=3, fold_months=6, n_explore=3, seed=1, log=lambda *_: None)
            self.assertEqual(lim, HardLimits())
            versions = j.versions()
            self.assertEqual(sum(v["status"] == "champion" for v in versions), 1)
            self.assertTrue(j.lessons())
            j.close()

    @staticmethod
    def fake_evaluate(score_of):
        def ev(name, p, history, limits, folds):
            s = score_of(p)
            return Evaluation(name, p, [{"score": s, "max_drawdown": 0.1, "trades": 10, "total_return": 0}] * len(folds))
        return ev

    def test_rejected_ideas_are_remembered_and_expire(self):
        h, quiet, now = synthetic_history(), (lambda *_: None), 2_000_000_000_000
        with tempfile.TemporaryDirectory() as d:
            j = Journal(Path(d) / "a.sqlite")
            kw = dict(n_folds=3, fold_months=6, n_explore=4, seed=1, log=quiet)
            with mock.patch("trading_agent.learner.evaluate", self.fake_evaluate(
                    lambda p: 1.0 if p == StrategyParams() else 0.5)):
                improve(h, j, now_ms=now, **kw)
                first = {e["fingerprint"] for e in j.experiments(1000)}
                self.assertTrue(first)
                j.close()
                j = Journal(Path(d) / "a.sqlite")                 # memory survives a restart
                again = improve(h, j, now_ms=now + 7 * 86_400_000, **kw)
                self.assertTrue(all(e["times"] == 1 for e in j.experiments(1000)))
                self.assertGreaterEqual(again["candidates"], 4)    # same seed, yet only new ideas
                improve(h, j, now_ms=now + 8 * 86_400_000 + RETEST_AFTER_MS, **kw)
                self.assertTrue(any(e["times"] == 2 for e in j.experiments(1000) if e["fingerprint"] in first))
            j.close()

    def test_ideas_without_any_effect_are_not_remembered_as_failures(self):
        with tempfile.TemporaryDirectory() as d:
            j = Journal(Path(d) / "a.sqlite")
            with mock.patch("trading_agent.learner.evaluate", self.fake_evaluate(lambda p: 1.0)):
                improve(synthetic_history(), j, n_folds=3, fold_months=6, n_explore=3, seed=1, log=lambda *_: None)
            self.assertEqual(j.experiments(), [])
            j.close()

    def test_retired_version_can_return_but_rolled_back_one_cannot(self):
        h = synthetic_history()
        good, bad = StrategyParams(donchian_len=25), StrategyParams(donchian_len=35)
        with tempfile.TemporaryDirectory() as d:
            j = Journal(Path(d) / "a.sqlite")
            j.save_version("v1", good, None, "retired", "", {})
            j.save_version("v2", bad, "v1", "rolled_back", "", {})
            j.save_version("v3", StrategyParams(), "v1", "champion", "", {})
            old, banned = comebacks(j)
            self.assertEqual([n for n, _ in old], ["comeback of v1"])
            self.assertEqual(banned, {bad.fingerprint()})
            score = {good.fingerprint(): 2.0, bad.fingerprint(): 3.0}
            with mock.patch("trading_agent.learner.evaluate",
                            self.fake_evaluate(lambda p: score.get(p.fingerprint(), 1.0))):
                # the failed version is proposed again and would score best, but must stay out
                res = improve(h, j, n_folds=3, fold_months=6, n_explore=2, seed=1, log=lambda *_: None,
                              llm_proposer=lambda _: [("again", bad)])
            self.assertEqual(res["adopted"], "v4")
            self.assertEqual(j.champion()[1].fingerprint(), good.fingerprint())
            self.assertEqual(res["skipped_known_bad"], 1)
            j.close()


if __name__ == "__main__":
    unittest.main()
