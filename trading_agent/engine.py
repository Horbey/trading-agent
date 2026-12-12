"""The decision engine shared by backtest and live trading.

Per symbol and closed bar (any timeframe: 15m / 30m / 1h / 4h):
  1. broker.check_stop()      stop hit inside the bar (stop has priority over anything else)
  2. manage open position     regime flip / mean-reversion target / time stop -> exit at close,
                              otherwise trail the stop (only ever tightens)
  3. entry                    best regime- and cycle-weighted signal, sized by the risk module
"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional, Protocol

from .config import TREND_STRATEGIES, HardLimits, StrategyParams
from .features import Frame
from .risk import position_size
from .strategies import Signal, best_signal


@dataclass
class Position:
    id: str
    symbol: str
    side: str
    strategy: str
    qty: float
    entry_price: float
    entry_time: int
    stop: float
    initial_stop: float
    risk_amount: float
    params_version: str
    context: dict = field(default_factory=dict)
    bars_held: int = 0
    best_price: float = 0.0
    worst_price: float = 0.0
    fees_paid: float = 0.0

    def direction(self) -> int:
        return 1 if self.side == "LONG" else -1

    def to_dict(self):
        return asdict(self)


@dataclass
class ClosedTrade:
    position: Position
    exit_price: float
    exit_time: int
    exit_reason: str
    pnl: float                 # net of fees & funding
    r_multiple: float
    mae_r: float
    mfe_r: float

    def to_row(self) -> dict:
        p = self.position
        return {
            "id": p.id, "symbol": p.symbol, "side": p.side, "strategy": p.strategy,
            "params_version": p.params_version, "qty": p.qty, "entry_price": p.entry_price,
            "entry_time": p.entry_time, "initial_stop": p.initial_stop, "risk_amount": p.risk_amount,
            "exit_price": self.exit_price, "exit_time": self.exit_time, "exit_reason": self.exit_reason,
            "pnl": self.pnl, "r_multiple": self.r_multiple, "mae_r": self.mae_r, "mfe_r": self.mfe_r,
            "bars_held": p.bars_held, "regime": p.context.get("regime"),
            "cycle_phase": p.context.get("cycle_phase"), "context": p.context,
        }


class Broker(Protocol):
    def equity(self, marks: dict[str, float]) -> float: ...
    def position(self, symbol: str) -> Optional[Position]: ...
    def check_stop(self, symbol: str, bar) -> Optional[ClosedTrade]: ...
    def open(self, sig: Signal, qty: float, bar, version: str) -> Optional[Position]: ...
    def close(self, symbol: str, price: float, time_ms: int, reason: str) -> ClosedTrade: ...
    def update_stop(self, symbol: str, new_stop: float) -> None: ...
    def charge_funding(self, symbol: str, bar) -> None: ...


def finalize_trade(pos: Position, exit_price: float, exit_time: int, reason: str,
                   exit_fee: float, funding_and_fees: float) -> ClosedTrade:
    gross = (exit_price - pos.entry_price) * pos.qty * pos.direction()
    pnl = gross - funding_and_fees - exit_fee
    risk = pos.risk_amount if pos.risk_amount > 0 else 1e-9
    mfe = (pos.best_price - pos.entry_price) * pos.direction() * pos.qty / risk
    mae = (pos.worst_price - pos.entry_price) * pos.direction() * pos.qty / risk
    return ClosedTrade(pos, exit_price, exit_time, reason, pnl, pnl / risk, mae, mfe)


class SimBroker:
    """Bar-based simulated futures account (USDT margined, one-way). Used by backtests."""

    def __init__(self, equity: float, limits: HardLimits):
        self.balance = equity
        self.limits = limits
        self.positions: dict[str, Position] = {}

    # ---- state -------------------------------------------------------------------------
    def export_state(self) -> dict:
        return {"balance": self.balance, "positions": {k: v.to_dict() for k, v in self.positions.items()}}

    def import_state(self, state: dict) -> None:
        self.balance = state["balance"]
        self.positions = {k: Position(**v) for k, v in state.get("positions", {}).items()}

    # ---- broker protocol ----------------------------------------------------------------
    def equity(self, marks: dict[str, float]) -> float:
        upnl = sum((marks.get(s, p.entry_price) - p.entry_price) * p.qty * p.direction()
                   for s, p in self.positions.items())
        return self.balance + upnl

    def position(self, symbol):
        return self.positions.get(symbol)

    def open(self, sig: Signal, qty: float, bar, version: str) -> Optional[Position]:
        d = 1 if sig.side == "LONG" else -1
        fill = sig.entry * (1 + d * self.limits.slippage_rate)
        fee = fill * qty * self.limits.fee_rate
        self.balance -= fee
        pos = Position(id=f"trade-{uuid.uuid4().hex[:12]}", symbol=sig.symbol, side=sig.side,
                       strategy=sig.strategy, qty=qty, entry_price=fill, entry_time=bar.close_time,
                       stop=sig.stop, initial_stop=sig.stop, risk_amount=abs(fill - sig.stop) * qty,
                       params_version=version, context=sig.context, best_price=fill, worst_price=fill,
                       fees_paid=fee)
        self.positions[sig.symbol] = pos
        return pos

    def check_stop(self, symbol, bar) -> Optional[ClosedTrade]:
        pos = self.positions.get(symbol)
        if not pos:
            return None
        if pos.side == "LONG" and bar.low <= pos.stop:
            price = min(pos.stop, bar.open)          # gap through the stop fills at the open
            pos.worst_price = min(pos.worst_price, price)
            return self._exit(pos, price, bar.close_time, "STOP")
        if pos.side == "SHORT" and bar.high >= pos.stop:
            price = max(pos.stop, bar.open)
            pos.worst_price = max(pos.worst_price, price)
            return self._exit(pos, price, bar.close_time, "STOP")
        return None

    def charge_funding(self, symbol, bar):
        pos = self.positions.get(symbol)
        if pos:
            share = (bar.close_time - bar.open_time + 1) / 28_800_000      # fraction of an 8h funding period
            cost = bar.close * pos.qty * self.limits.funding_rate_per_8h * share
            self.balance -= cost
            pos.fees_paid += cost

    def close(self, symbol, price, time_ms, reason) -> ClosedTrade:
        return self._exit(self.positions[symbol], price, time_ms, reason)

    def update_stop(self, symbol, new_stop):
        self.positions[symbol].stop = new_stop

    def _exit(self, pos: Position, price: float, time_ms: int, reason: str) -> ClosedTrade:
        fill = price * (1 - pos.direction() * self.limits.slippage_rate)
        fee = fill * pos.qty * self.limits.fee_rate
        gross = (fill - pos.entry_price) * pos.qty * pos.direction()
        self.balance += gross - fee
        del self.positions[pos.symbol]
        return finalize_trade(pos, fill, time_ms, reason, fee, pos.fees_paid)


def _day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).date().isoformat()


class Engine:
    def __init__(self, params: StrategyParams, limits: HardLimits, broker, version: str,
                 on_close: Optional[Callable[[ClosedTrade], None]] = None,
                 on_decision: Optional[Callable[[dict], None]] = None):
        self.p, self.limits, self.broker, self.version = params, limits, broker, version
        self.on_close, self.on_decision = on_close, on_decision
        self.marks: dict[str, float] = {}
        self.day: Optional[str] = None
        self.day_start_equity = 0.0
        self.day_realized = 0.0
        self.consecutive_losses = 0
        self.pause_until = 0

    # ---- persistence (live modes) -----------------------------------------------------------
    def export_state(self) -> dict:
        return {k: getattr(self, k) for k in
                ("marks", "day", "day_start_equity", "day_realized", "consecutive_losses", "pause_until")}

    def import_state(self, st: dict) -> None:
        for k, v in st.items():
            setattr(self, k, v)

    # ---- main step ---------------------------------------------------------------------------
    def process(self, f: Frame, i: int, allow_entry: bool = True) -> list[ClosedTrade]:
        bar = f.candles[i]
        self.marks[f.symbol] = bar.close
        self._roll_day(bar.close_time)
        closed: list[ClosedTrade] = []

        ct = self.broker.check_stop(f.symbol, bar)
        if ct:
            closed.append(ct)
        pos = self.broker.position(f.symbol)
        if pos:
            pos.bars_held += 1
            if pos.side == "LONG":
                pos.best_price, pos.worst_price = max(pos.best_price, bar.high), min(pos.worst_price, bar.low)
            else:
                pos.best_price, pos.worst_price = min(pos.best_price, bar.low), max(pos.worst_price, bar.high)
            self.broker.charge_funding(f.symbol, bar)
            reason = self._exit_reason(pos, f, i)
            if reason:
                closed.append(self.broker.close(f.symbol, bar.close, bar.close_time, reason))
            else:
                new_stop = self._trail(pos, f, i)
                if new_stop is not None:
                    self.broker.update_stop(f.symbol, new_stop)
        for ct in closed:
            self._register(ct, bar.close_time)

        if allow_entry and self.broker.position(f.symbol) is None:
            self._maybe_enter(f, i)
        return closed

    # ---- internals ---------------------------------------------------------------------------
    def _roll_day(self, t: int):
        d = _day(t)
        if d != self.day:
            self.day = d
            self.day_start_equity = self.broker.equity(self.marks)
            self.day_realized = 0.0

    def _register(self, ct: ClosedTrade, t: int):
        self.day_realized += ct.pnl
        if ct.pnl < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= self.limits.max_consecutive_losses:
                self.pause_until = t + int(self.limits.pause_hours_after_streak * 3_600_000)
                self.consecutive_losses = 0
                self._decide({"event": "CIRCUIT_BREAKER", "until": self.pause_until})
        else:
            self.consecutive_losses = 0
        if self.on_close:
            self.on_close(ct)

    def _exit_reason(self, pos: Position, f: Frame, i: int) -> Optional[str]:
        c = f.candles[i]
        r = f.regime[i]
        if pos.strategy == "mean_reversion" and f.bb_mid[i] is not None:
            if (pos.side == "LONG" and c.close >= f.bb_mid[i]) or (pos.side == "SHORT" and c.close <= f.bb_mid[i]):
                return "TARGET"
        if r is not None and pos.strategy in TREND_STRATEGIES:
            if (pos.side == "LONG" and r.label == "BEAR") or (pos.side == "SHORT" and r.label == "BULL"):
                return "REGIME_FLIP"
        if pos.bars_held >= self.p.max_bars_in_trade:
            return "TIME_STOP"
        return None

    def _trail(self, pos: Position, f: Frame, i: int) -> Optional[float]:
        atr = f.atr[i]
        if atr is None:
            return None
        d = pos.direction()
        candidates = [pos.stop]
        unit = abs(pos.entry_price - pos.initial_stop)
        if self.p.breakeven_at_r > 0 and (pos.best_price - pos.entry_price) * d >= self.p.breakeven_at_r * unit:
            candidates.append(pos.entry_price)
        if pos.strategy in TREND_STRATEGIES:
            candidates.append(pos.best_price - d * self.p.trail_atr * atr)
        new = max(candidates) if d == 1 else min(candidates)
        close = f.candles[i].close
        if (d == 1 and new >= close) or (d == -1 and new <= close):
            return None                       # never place a stop through the market
        return new if new != pos.stop else None

    def _decide(self, info: dict):
        if self.on_decision:
            self.on_decision(info)

    def _maybe_enter(self, f: Frame, i: int):
        bar = f.candles[i]
        if bar.close_time < self.pause_until:
            return
        sig, rejected = best_signal(f, i, self.p)
        if sig is None:
            if rejected:
                self._decide({"event": "FILTERED", "symbol": f.symbol, "time": bar.close_time, "rejected": rejected})
            return
        open_positions = [p for p in (self.broker.position(s) for s in self.marks) if p]
        if len(open_positions) >= self.limits.max_open_positions:
            return
        equity = self.broker.equity(self.marks)
        open_risk = sum(abs(p.stop - p.entry_price) * p.qty for p in open_positions
                        if (p.stop - p.entry_price) * p.direction() < 0)
        daily_loss = max(0.0, self.day_start_equity - equity)
        budget_left = self.day_start_equity * self.limits.max_daily_loss - daily_loss - open_risk
        qty, risk_amt, note = position_size(sig, equity, budget_left, self.limits)
        if qty <= 0:
            self._decide({"event": "SKIPPED", "symbol": f.symbol, "time": bar.close_time,
                          "strategy": sig.strategy, "side": sig.side, "reason": note})
            return
        pos = self.broker.open(sig, qty, bar, self.version)
        if pos:
            self._decide({"event": "ENTRY", "symbol": f.symbol, "time": bar.close_time, "strategy": sig.strategy,
                          "side": sig.side, "qty": qty, "entry": pos.entry_price, "stop": pos.stop,
                          "risk": risk_amt, "reason": sig.reason, "allocation": sig.context.get("allocation")})
