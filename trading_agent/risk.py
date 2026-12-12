"""Position sizing inside the hard limits."""
from __future__ import annotations

import math

from .config import HardLimits


def position_size(sig, equity: float, daily_budget_left: float, limits: HardLimits) -> tuple[float, float, str]:
    """Return (quantity, risk_amount, note). Quantity 0 means: do not trade.

    risk_budget  = equity * max_risk_per_trade * signal.risk_multiplier   (multiplier <= 1)
                   capped by what is left of the shared daily loss budget
    risk/unit    = |entry - stop| + entry * sizing_cost_rate
    notional cap = equity * max_leverage
    """
    if equity <= 0:
        return 0.0, 0.0, "no equity"
    if not (0 < sig.risk_multiplier <= 1):
        return 0.0, 0.0, "invalid risk multiplier"
    distance = abs(sig.entry - sig.stop)
    if distance <= 0 or (sig.side == "LONG" and sig.stop >= sig.entry) or (sig.side == "SHORT" and sig.stop <= sig.entry):
        return 0.0, 0.0, "invalid stop"
    budget = equity * limits.max_risk_per_trade * sig.risk_multiplier
    budget = min(budget, daily_budget_left)
    if budget <= equity * limits.max_risk_per_trade * 0.1:
        return 0.0, 0.0, "daily loss budget exhausted"
    per_unit = distance + sig.entry * limits.sizing_cost_rate
    qty = budget / per_unit
    max_qty = equity * limits.max_leverage / sig.entry
    qty = min(qty, max_qty)
    if not math.isfinite(qty) or qty <= 0:
        return 0.0, 0.0, "size not finite"
    return qty, qty * distance, "ok"


def round_step(qty: float, step: float) -> float:
    """Round DOWN to the exchange step size."""
    if step <= 0:
        return qty
    return math.floor(qty / step + 1e-9) * step
