"""Sub-strategies. Each looks only at data up to bar i (closed) and proposes an entry.

The regime/cycle-aware *allocation* (how much risk, if any, a signal receives) is done in
`risk_multiplier`, using the learnable weight table plus the 4-year-cycle bias."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .config import TREND_STRATEGIES, StrategyParams
from .features import Frame


@dataclass
class Signal:
    symbol: str
    strategy: str
    side: str              # LONG | SHORT
    entry: float           # reference price (bar close)
    stop: float
    reason: str
    risk_multiplier: float = 0.0
    context: dict = field(default_factory=dict)


def _ok(*xs) -> bool:
    return all(x is not None for x in xs)


def trend_breakout(f: Frame, i: int, p: StrategyParams) -> list[Signal]:
    c, atr = f.candles[i], f.atr[i]
    if not _ok(f.don_hi[i], f.ema_fast[i], f.ema_slow[i], atr):
        return []
    out = []
    if c.close > f.don_hi[i] and f.ema_fast[i] > f.ema_slow[i]:
        out.append(Signal(f.symbol, "trend_breakout", "LONG", c.close, c.close - p.stop_atr * atr,
                          f"close above {p.donchian_len}-bar high in uptrend"))
    if c.close < f.don_lo[i] and f.ema_fast[i] < f.ema_slow[i]:
        out.append(Signal(f.symbol, "trend_breakout", "SHORT", c.close, c.close + p.stop_atr * atr,
                          f"close below {p.donchian_len}-bar low in downtrend"))
    return out


def trend_pullback(f: Frame, i: int, p: StrategyParams) -> list[Signal]:
    if i < 4:
        return []
    c, atr, ef, es = f.candles[i], f.atr[i], f.ema_fast[i], f.ema_slow[i]
    rsis = [r for r in f.rsi[i - 3:i + 1] if r is not None]
    if not _ok(atr, ef, es) or len(rsis) < 4:
        return []
    out = []
    if ef > es and c.low <= ef < c.close and c.close > c.open and min(rsis) <= p.pullback_rsi:
        out.append(Signal(f.symbol, "trend_pullback", "LONG", c.close, c.close - p.stop_atr * atr,
                          "pullback to fast EMA held in uptrend"))
    if ef < es and c.high >= ef > c.close and c.close < c.open and max(rsis) >= 100 - p.pullback_rsi:
        out.append(Signal(f.symbol, "trend_pullback", "SHORT", c.close, c.close + p.stop_atr * atr,
                          "pullback to fast EMA rejected in downtrend"))
    return out


def mean_reversion(f: Frame, i: int, p: StrategyParams) -> list[Signal]:
    if i < 1:
        return []
    c, prev, atr = f.candles[i], f.candles[i - 1], f.atr[i]
    if not _ok(atr, f.bb_lo[i], f.bb_lo[i - 1], f.rsi[i - 1]):
        return []
    out = []
    if prev.close < f.bb_lo[i - 1] and c.close > f.bb_lo[i] and f.rsi[i - 1] <= p.mr_rsi_low:
        out.append(Signal(f.symbol, "mean_reversion", "LONG", c.close, c.close - p.mr_stop_atr * atr,
                          "re-entered lower Bollinger band from oversold"))
    if prev.close > f.bb_up[i - 1] and c.close < f.bb_up[i] and f.rsi[i - 1] >= p.mr_rsi_high:
        out.append(Signal(f.symbol, "mean_reversion", "SHORT", c.close, c.close + p.mr_stop_atr * atr,
                          "re-entered upper Bollinger band from overbought"))
    return out


ALL = (trend_breakout, trend_pullback, mean_reversion)


def risk_multiplier(sig: Signal, f: Frame, i: int, p: StrategyParams) -> tuple[float, dict]:
    """Return (multiplier in [0,1], explanation). 0 means: do not trade."""
    regime = f.regime[i]
    label = regime.label if regime else "UNKNOWN"
    why = {"regime": label}
    if label == "UNKNOWN":
        return 0.0, {**why, "blocked": "regime unknown (insufficient history)"}
    w = p.weights.get(f"{label}/{sig.strategy}/{sig.side}", 0.0)
    why["weight"] = w
    if sig.strategy in TREND_STRATEGIES and abs(regime.strength) < p.regime_min_strength:
        return 0.0, {**why, "blocked": "trend too weak"}
    mult = w
    cy = f.cycle[i]
    if p.cycle_bias_enabled and cy is not None:
        cb = cy.long_bias if sig.side == "LONG" else cy.short_bias
        why["cycle_phase"], why["cycle_bias"] = cy.phase, cb
        mult *= cb
    rank = f.atr_pct_rank[i]
    if rank is not None and rank >= p.high_vol_percentile:
        why["high_vol"] = True
        mult *= 0.5
    if mult < p.min_risk_multiplier:
        return 0.0, {**why, "blocked": f"multiplier {mult:.2f} below minimum"}
    return min(mult, 1.0), why


def _enforce_min_stop(sig: Signal, p: StrategyParams) -> None:
    """Cost awareness: on low timeframes an ATR stop can be so close that fees and slippage
    dominate the trade. Widen it to min_stop_pct; position size shrinks so the risk stays the same."""
    min_dist = sig.entry * p.min_stop_pct
    if abs(sig.entry - sig.stop) < min_dist:
        sig.stop = sig.entry - min_dist if sig.side == "LONG" else sig.entry + min_dist


def best_signal(f: Frame, i: int, p: StrategyParams) -> tuple[Optional[Signal], list[dict]]:
    """Evaluate all sub-strategies; return the signal with the highest risk allocation."""
    candidates, rejected = [], []
    for strat in ALL:
        for sig in strat(f, i, p):
            _enforce_min_stop(sig, p)
            mult, why = risk_multiplier(sig, f, i, p)
            if mult <= 0:
                rejected.append({"strategy": sig.strategy, "side": sig.side, **why})
                continue
            sig.risk_multiplier = mult
            sig.context = {**f.snapshot(i), "allocation": why}
            candidates.append(sig)
    if not candidates:
        return None, rejected
    return max(candidates, key=lambda s: s.risk_multiplier), rejected
