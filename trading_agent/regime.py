"""Market regime (BULL / BEAR / SIDEWAYS) on the daily timeframe, per symbol."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from . import indicators as ind


@dataclass
class RegimeState:
    label: str            # BULL | BEAR | SIDEWAYS | UNKNOWN
    strength: float       # -1 (strong bear) .. +1 (strong bull)
    adx: Optional[float]
    close: float
    sma50: Optional[float]
    sma200: Optional[float]

    def to_dict(self):
        return self.__dict__.copy()


def _sign(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def regime_series(daily: Sequence, adx_min: float = 18.0, min_strength: float = 0.5) -> list[RegimeState]:
    """Trend score = mean of 5 votes:
        close vs SMA200, SMA50 vs SMA200, SMA200 slope (20d), close vs EMA50, EMA50 slope (10d).
    SIDEWAYS when trend strength is weak OR ADX shows no directional movement."""
    closes = [c.close for c in daily]
    highs = [c.high for c in daily]
    lows = [c.low for c in daily]
    s50, s200 = ind.sma(closes, 50), ind.sma(closes, 200)
    e50 = ind.ema(closes, 50)
    adx = ind.adx(highs, lows, closes, 14)
    out = []
    for i, c in enumerate(closes):
        if s200[i] is None or i < 220 or e50[i - 10] is None:
            out.append(RegimeState("UNKNOWN", 0.0, adx[i], c, s50[i], s200[i]))
            continue
        votes = [
            _sign(c - s200[i]),
            _sign(s50[i] - s200[i]),
            _sign(s200[i] - s200[i - 20]),
            _sign(c - e50[i]),
            _sign(e50[i] - e50[i - 10]),
        ]
        strength = sum(votes) / len(votes)
        if abs(strength) < min_strength or (adx[i] is not None and adx[i] < adx_min):
            label = "SIDEWAYS"
        else:
            label = "BULL" if strength > 0 else "BEAR"
        out.append(RegimeState(label, strength, adx[i], c, s50[i], s200[i]))
    return out
