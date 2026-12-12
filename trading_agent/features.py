"""Feature frame: all indicators for one symbol on the signal timeframe, plus the daily regime and
BTC cycle state that were known at each signal-bar close (no look-ahead)."""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Optional, Sequence

from . import indicators as ind
from .config import StrategyParams
from .cycle import CycleState, cycle_series
from .regime import RegimeState, regime_series

_ATR_CACHE: dict = {}


@dataclass
class Frame:
    symbol: str
    candles: list
    ema_fast: list
    ema_slow: list
    atr: list
    atr_pct_rank: list
    rsi: list
    bb_mid: list
    bb_up: list
    bb_lo: list
    don_hi: list
    don_lo: list
    regime: list            # RegimeState per bar (daily regime of the last CLOSED day)
    cycle: list             # CycleState per bar (BTC, last closed day)
    index_by_time: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.candles)

    def snapshot(self, i: int) -> dict:
        c = self.candles[i]
        r: RegimeState = self.regime[i]
        cy: Optional[CycleState] = self.cycle[i]
        atr = self.atr[i]
        return {
            "close": c.close,
            "atr": atr,
            "atr_pct": (atr / c.close) if atr else None,
            "atr_pct_rank": self.atr_pct_rank[i],
            "rsi": self.rsi[i],
            "ema_fast": self.ema_fast[i],
            "ema_slow": self.ema_slow[i],
            "extension_atr": ((c.close - self.ema_fast[i]) / atr) if atr and self.ema_fast[i] else None,
            "regime": r.label if r else "UNKNOWN",
            "regime_strength": r.strength if r else 0.0,
            "regime_adx": r.adx if r else None,
            "cycle_phase": cy.phase if cy else "UNKNOWN",
            "cycle_days_since_halving": cy.days_since_halving if cy else None,
            "cycle_drawdown": cy.drawdown_from_high if cy else None,
        }


def _aligned(daily: Sequence, series: list, bars: Sequence) -> list:
    """For each signal bar, the value of the last daily candle that CLOSED at or before the bar close."""
    closes = [d.close_time for d in daily]
    out = []
    for b in bars:
        j = bisect.bisect_right(closes, b.close_time) - 1
        out.append(series[j] if j >= 0 else None)
    return out


def build_frame(symbol: str, bars: Sequence, daily: Sequence, btc_daily: Sequence,
                p: StrategyParams, cycle_cache: Optional[list] = None) -> Frame:
    closes = [b.close for b in bars]
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]
    key = (symbol, len(bars), bars[0].open_time if bars else 0, bars[-1].open_time if bars else 0, p.atr_len)
    if key not in _ATR_CACHE:
        atr = ind.atr(highs, lows, closes, p.atr_len)
        atr_pct = [a / c if a else None for a, c in zip(atr, closes)]
        _ATR_CACHE.clear() if len(_ATR_CACHE) > 64 else None
        bar_ms = (bars[1].open_time - bars[0].open_time) if len(bars) > 1 else 14_400_000
        window = max(30, int(30 * 86_400_000 / bar_ms))          # 30 days of bars
        _ATR_CACHE[key] = (atr, ind.rolling_percentile_rank(atr_pct, window))
    atr, rank = _ATR_CACHE[key]
    mid, up, lo = ind.bollinger(closes, p.mr_bb_len, p.mr_bb_std)
    dh, dl = ind.donchian_prior(highs, lows, p.donchian_len)
    regimes = regime_series(daily, p.regime_adx_min, p.regime_min_strength)
    cycles = cycle_cache if cycle_cache is not None else cycle_series(btc_daily)
    return Frame(
        symbol=symbol, candles=list(bars),
        ema_fast=ind.ema(closes, p.ema_fast), ema_slow=ind.ema(closes, p.ema_slow),
        atr=atr, atr_pct_rank=rank, rsi=ind.rsi(closes, 14),
        bb_mid=mid, bb_up=up, bb_lo=lo, don_hi=dh, don_lo=dl,
        regime=_aligned(daily, regimes, bars), cycle=_aligned(btc_daily, cycles, bars),
        index_by_time={b.open_time: i for i, b in enumerate(bars)})
