"""Bitcoin 4-year (halving) cycle awareness.

Combines two views, both computed only from information available at the evaluated date:
1. Time since the last halving (halving dates are known in advance -> no look-ahead).
2. Price structure of the current cycle: cycle high since the halving, drawdown from it and
   how long ago it was printed.

Historical reference (daily closes, approximate):
    halving        -> cycle top            (days)  -> cycle bottom (days after top)
    2012-11-28     -> 2013-12-04           371     -> 2015-01-14  406
    2016-07-09     -> 2017-12-17           526     -> 2018-12-15  363
    2020-05-11     -> 2021-11-10           548     -> 2022-11-21  376
    2024-04-20     -> 2025-10-06 (approx.) 534     -> ? (pattern suggests roughly Q4 2026)
The pattern is an empirical tendency over very few samples, not a law. The agent therefore
uses it only to *scale down* risk on the side that the cycle argues against - never to
scale risk up beyond the hard limits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from typing import Optional, Sequence

HALVINGS = [date(2012, 11, 28), date(2016, 7, 9), date(2020, 5, 11), date(2024, 4, 20)]
NEXT_HALVING_ESTIMATE = date(2028, 4, 15)   # block-height based estimate; refine when closer

# Typical durations derived from past cycles (days)
TYPICAL_TOP_AFTER_HALVING = (480, 600)
TYPICAL_BOTTOM_AFTER_TOP = (330, 420)

# Risk multipliers per phase (<= 1.0: the cycle can only reduce risk)
PHASE_BIAS = {
    "EARLY_BULL":       {"LONG": 1.0, "SHORT": 0.35},
    "LATE_BULL":        {"LONG": 0.7, "SHORT": 0.6},   # top window: protect gains
    "BEAR":             {"LONG": 0.35, "SHORT": 1.0},
    "BOTTOMING":        {"LONG": 0.6, "SHORT": 0.5},   # shorts near cycle lows are dangerous
    "PRE_HALVING":      {"LONG": 1.0, "SHORT": 0.5},
}

PHASE_DESCRIPTION = {
    "EARLY_BULL": "Post-halving expansion: historically the strongest part of the cycle.",
    "LATE_BULL": "Inside the historical cycle-top window (~16-20 months after halving).",
    "BEAR": "Post-top bear market: rallies tend to fail, trend shorts favoured.",
    "BOTTOMING": "Historical bottoming window (~11-14 months after the top): chop, capitulation"
                 " spikes and accumulation.",
    "PRE_HALVING": "Recovery / accumulation into the next halving.",
}


@dataclass
class CycleState:
    as_of: str
    phase: str
    days_since_halving: int
    days_to_next_halving: int
    last_halving: str
    cycle_high: Optional[float]
    cycle_high_date: Optional[str]
    days_since_cycle_high: Optional[int]
    drawdown_from_high: Optional[float]
    expected_bottom_window: Optional[tuple[str, str]]
    long_bias: float
    short_bias: float
    description: str

    def to_dict(self) -> dict:
        return asdict(self)


def _to_date(ms: int) -> date:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).date()


def last_halving(d: date) -> date:
    past = [h for h in HALVINGS if h <= d]
    return past[-1] if past else HALVINGS[0]


def classify_phase(days_since_halving: int, days_since_high: Optional[int],
                   drawdown: Optional[float], days_to_next: int) -> str:
    """Time + structure classification. drawdown is positive (0.3 = 30% below cycle high)."""
    if days_to_next <= 300 and (days_since_high is None or days_since_high > 300):
        return "PRE_HALVING"
    top_confirmed = (drawdown is not None and drawdown >= 0.30 and days_since_high is not None
                     and days_since_high >= 30 and days_since_halving >= 365)
    if not top_confirmed:
        if days_since_halving < TYPICAL_TOP_AFTER_HALVING[0]:
            return "EARLY_BULL"
        if days_since_halving <= 760:
            return "LATE_BULL"
        # Very late in the cycle without a 30% drawdown: treat as bottoming/recovery.
        return "BOTTOMING" if days_to_next > 300 else "PRE_HALVING"
    if days_since_high >= TYPICAL_BOTTOM_AFTER_TOP[0] - 60:
        return "BOTTOMING"
    return "BEAR"


def cycle_state(btc_daily: Sequence, as_of_ms: Optional[int] = None) -> CycleState:
    """btc_daily: closed BTC daily candles (objects with open_time, high, close).
    Only candles with open_time <= as_of are used."""
    if as_of_ms is None:
        as_of_ms = btc_daily[-1].open_time if btc_daily else int(datetime.now(timezone.utc).timestamp() * 1000)
    today = _to_date(as_of_ms)
    halving = last_halving(today)
    dsh = (today - halving).days
    next_h = next((h for h in HALVINGS if h > today), NEXT_HALVING_ESTIMATE)
    dtn = (next_h - today).days

    hi, hi_date, last_close = None, None, None
    for c in btc_daily:
        if c.open_time > as_of_ms:
            break
        d = _to_date(c.open_time)
        last_close = c.close
        if d >= halving and (hi is None or c.close > hi):
            hi, hi_date = c.close, d
    dsh_high = (today - hi_date).days if hi_date else None
    dd = (1 - last_close / hi) if hi and last_close else None

    phase = classify_phase(dsh, dsh_high, dd, dtn)
    window = None
    if hi_date and phase in ("BEAR", "BOTTOMING"):
        from datetime import timedelta
        window = ((hi_date + timedelta(days=TYPICAL_BOTTOM_AFTER_TOP[0])).isoformat(),
                  (hi_date + timedelta(days=TYPICAL_BOTTOM_AFTER_TOP[1])).isoformat())
    bias = PHASE_BIAS[phase]
    return CycleState(
        as_of=today.isoformat(), phase=phase, days_since_halving=dsh, days_to_next_halving=dtn,
        last_halving=halving.isoformat(), cycle_high=hi,
        cycle_high_date=hi_date.isoformat() if hi_date else None,
        days_since_cycle_high=dsh_high, drawdown_from_high=round(dd, 4) if dd is not None else None,
        expected_bottom_window=window, long_bias=bias["LONG"], short_bias=bias["SHORT"],
        description=PHASE_DESCRIPTION[phase])


def cycle_series(btc_daily: Sequence) -> list[CycleState]:
    """Cycle state for every daily candle (incremental, O(n))."""
    out = []
    hi, hi_date, cur_halving = None, None, None
    for c in btc_daily:
        today = _to_date(c.open_time)
        halving = last_halving(today)
        if halving != cur_halving:
            cur_halving, hi, hi_date = halving, None, None
        if today >= halving and (hi is None or c.close > hi):
            hi, hi_date = c.close, today
        dsh = (today - halving).days
        next_h = next((h for h in HALVINGS if h > today), NEXT_HALVING_ESTIMATE)
        dtn = (next_h - today).days
        dsh_high = (today - hi_date).days if hi_date else None
        dd = (1 - c.close / hi) if hi else None
        phase = classify_phase(dsh, dsh_high, dd, dtn)
        bias = PHASE_BIAS[phase]
        out.append(CycleState(today.isoformat(), phase, dsh, dtn, halving.isoformat(), hi,
                              hi_date.isoformat() if hi_date else None, dsh_high,
                              round(dd, 4) if dd is not None else None, None,
                              bias["LONG"], bias["SHORT"], PHASE_DESCRIPTION[phase]))
    return out
