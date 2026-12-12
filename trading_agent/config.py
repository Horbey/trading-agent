"""Configuration: hard risk limits (never changed by the learner) and tunable strategy params."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace

SYMBOLS = ("BTCUSDT", "ETHUSDT")


@dataclass(frozen=True)
class HardLimits:
    """Safety envelope. The self-improvement loop can NOT modify these values."""
    max_risk_per_trade: float = 0.01      # 1% of equity at risk per trade (to the stop)
    max_daily_loss: float = 0.02          # shared daily budget: realised + open risk
    max_leverage: float = 2.0             # notional <= 2x equity
    max_open_positions: int = 10          # one position per coin
    max_consecutive_losses: int = 4       # circuit breaker ...
    pause_hours_after_streak: float = 24  # ... pauses new entries for 24h (any timeframe)
    fee_rate: float = 0.0005              # taker fee per side
    slippage_rate: float = 0.0002         # adverse slippage per fill
    funding_rate_per_8h: float = 0.0001   # charged on every open position (conservative)
    sizing_cost_rate: float = 0.002       # cost buffer added to the stop distance when sizing
    max_validation_drawdown: float = 0.25 # learner rejects candidates exceeding this OOS


TREND_STRATEGIES = ("trend_breakout", "trend_pullback")
STRATEGIES = TREND_STRATEGIES + ("mean_reversion",)
REGIMES = ("BULL", "BEAR", "SIDEWAYS")
SIDES = ("LONG", "SHORT")


def default_weights() -> dict[str, float]:
    """Risk allocation per regime/strategy/side, in [0, 1]. 1 = full base risk."""
    w = {}
    for regime in REGIMES:
        for strat in STRATEGIES:
            for side in SIDES:
                w[f"{regime}/{strat}/{side}"] = 0.0
    for strat in TREND_STRATEGIES:
        w[f"BULL/{strat}/LONG"] = 1.0
        w[f"BEAR/{strat}/SHORT"] = 1.0
    w["BULL/mean_reversion/LONG"] = 0.5
    w["BEAR/mean_reversion/SHORT"] = 0.5
    w["SIDEWAYS/mean_reversion/LONG"] = 0.75
    w["SIDEWAYS/mean_reversion/SHORT"] = 0.75
    return w


@dataclass
class StrategyParams:
    ema_fast: int = 20
    ema_slow: int = 50
    donchian_len: int = 20
    atr_len: int = 14
    stop_atr: float = 2.0
    trail_atr: float = 3.0
    breakeven_at_r: float = 1.5
    pullback_rsi: float = 45.0
    mr_bb_len: int = 20
    mr_bb_std: float = 2.0
    mr_rsi_low: float = 30.0
    mr_rsi_high: float = 70.0
    mr_stop_atr: float = 1.5
    min_stop_pct: float = 0.0     # cost awareness: stop never closer than this % of price
    max_bars_in_trade: int = 60
    regime_adx_min: float = 18.0
    regime_min_strength: float = 0.5
    min_risk_multiplier: float = 0.2
    high_vol_percentile: float = 0.9
    cycle_bias_enabled: bool = True
    bar_scale: int = 1          # 4h-bars per signal bar (1h -> 4, 15m -> 16): widens lookback bounds
    weights: dict = field(default_factory=default_weights)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "StrategyParams":
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in known}
        weights = default_weights()
        weights.update({k: float(v) for k, v in clean.get("weights", {}).items() if k in weights})
        clean["weights"] = weights
        return clamp_params(cls(**clean))

    def with_changes(self, **changes) -> "StrategyParams":
        return clamp_params(replace(self, **changes))

    def fingerprint(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


# Search space for the learner: name -> (low, high, step). Ints stay ints.
PARAM_SPACE: dict[str, tuple[float, float, float]] = {
    "ema_fast": (8, 40, 2),
    "ema_slow": (30, 120, 5),
    "donchian_len": (10, 60, 5),
    "stop_atr": (1.0, 4.0, 0.25),
    "trail_atr": (1.5, 6.0, 0.25),
    "breakeven_at_r": (0.0, 3.0, 0.5),
    "pullback_rsi": (30.0, 55.0, 2.5),
    "mr_bb_len": (10, 40, 5),
    "mr_bb_std": (1.5, 3.0, 0.25),
    "mr_rsi_low": (15.0, 40.0, 2.5),
    "mr_rsi_high": (60.0, 85.0, 2.5),
    "mr_stop_atr": (0.75, 3.0, 0.25),
    "min_stop_pct": (0.0, 0.04, 0.0025),
    "max_bars_in_trade": (12, 180, 6),
    "regime_adx_min": (10.0, 30.0, 2.0),
    "regime_min_strength": (0.25, 1.0, 0.25),
}
INT_PARAMS = {"ema_fast", "ema_slow", "donchian_len", "atr_len", "mr_bb_len", "max_bars_in_trade"}
# Lookbacks measured in bars. On lower timeframes their upper bound (and search step) is scaled so
# the learner can choose anything from "same bars as 4h" (faster) to "same hours as 4h" (time-scaled).
BAR_PARAMS = {"ema_fast", "ema_slow", "donchian_len", "mr_bb_len", "max_bars_in_trade"}
# ATR multiples: an ATR on a lower timeframe is ~sqrt(time ratio) smaller (1h ATR ~ 1/2 of 4h ATR),
# so the same stop in price terms needs a larger multiple.
ATR_PARAMS = {"stop_atr", "trail_atr", "mr_stop_atr"}
INTERVAL_SCALE = {"4h": 1, "1h": 4, "30m": 8, "15m": 16}


def param_space(bar_scale: int = 1) -> dict[str, tuple[float, float, float]]:
    root = bar_scale ** 0.5
    out = {}
    for k, (lo, hi, step) in PARAM_SPACE.items():
        if k in BAR_PARAMS:
            out[k] = (lo, hi * bar_scale, step * bar_scale)
        elif k in ATR_PARAMS:
            out[k] = (lo, hi * root, step * root)
        else:
            out[k] = (lo, hi, step)
    return out


def defaults_for(interval: str, time_scaled: bool = True) -> "StrategyParams":
    """Default parameters for a signal timeframe.
    time_scaled=True keeps the 4h lookback horizon in hours (EMA 20 on 4h -> EMA 80 on 1h);
    False keeps the same number of bars (a faster strategy)."""
    k = INTERVAL_SCALE[interval]
    base = StrategyParams(bar_scale=k)
    if not time_scaled or k == 1:
        return base
    changes = {name: getattr(base, name) * k for name in BAR_PARAMS}
    changes.update({name: getattr(base, name) * k ** 0.5 for name in ATR_PARAMS})
    return base.with_changes(**changes)


def clamp_params(p: StrategyParams) -> StrategyParams:
    changes = {}
    for name, (lo, hi, _step) in param_space(p.bar_scale).items():
        v = getattr(p, name)
        v = min(max(v, lo), hi)
        changes[name] = int(round(v)) if name in INT_PARAMS else round(float(v), 4)
    if changes["ema_fast"] >= changes["ema_slow"]:
        changes["ema_fast"] = max(int(PARAM_SPACE["ema_fast"][0]), changes["ema_slow"] - 10)
    weights = {k: round(min(max(float(v), 0.0), 1.0), 4) for k, v in p.weights.items()}
    return replace(p, weights=weights, **changes)
