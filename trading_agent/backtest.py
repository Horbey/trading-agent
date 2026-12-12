"""Event-driven backtest using exactly the same Engine as live trading."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .config import HardLimits, StrategyParams
from .cycle import cycle_series
from .engine import ClosedTrade, Engine, SimBroker
from .features import Frame, build_frame


@dataclass
class BacktestResult:
    start_ms: int
    end_ms: int
    initial_equity: float
    final_equity: float
    trades: list[ClosedTrade]
    equity_curve: list[tuple[int, float]]
    metrics: dict = field(default_factory=dict)


@dataclass
class MarketHistory:
    """Raw candles needed to build frames: {symbol: signal-timeframe bars}, {symbol: daily}, BTC daily."""
    bars: dict
    daily: dict
    btc_daily: list
    _cycle: Optional[list] = None

    def cycles(self):
        if self._cycle is None:
            self._cycle = cycle_series(self.btc_daily)
        return self._cycle

    def frames(self, p: StrategyParams) -> dict[str, Frame]:
        return {s: build_frame(s, self.bars[s], self.daily[s], self.btc_daily, p, self.cycles())
                for s in self.bars}


def run_backtest(history: MarketHistory, p: StrategyParams, limits: HardLimits = HardLimits(),
                 start_ms: int = 0, end_ms: Optional[int] = None, equity: float = 10_000.0,
                 version: str = "backtest", frames: Optional[dict] = None) -> BacktestResult:
    frames = frames or history.frames(p)
    end_ms = end_ms or 2 ** 62
    broker = SimBroker(equity, limits)
    trades: list[ClosedTrade] = []
    engine = Engine(p, limits, broker, version, on_close=trades.append)
    times = sorted({b.open_time for f in frames.values() for b in f.candles if start_ms <= b.open_time <= end_ms})
    curve = []
    last_day = None
    for t in times:
        for sym, f in frames.items():
            i = f.index_by_time.get(t)
            if i is not None:
                engine.process(f, i)
        day = t // 86_400_000
        if day != last_day:
            curve.append((t, broker.equity(engine.marks)))
            last_day = day
    # close what is still open at the end so metrics are complete
    for sym, pos in list(broker.positions.items()):
        f = frames[sym]
        last = f.candles[max(i for tt, i in f.index_by_time.items() if tt <= (times[-1] if times else 0))]
        trades.append(broker.close(sym, last.close, last.close_time, "END_OF_TEST"))
    final = broker.balance
    curve.append((times[-1] if times else start_ms, final))
    res = BacktestResult(times[0] if times else start_ms, times[-1] if times else end_ms, equity, final, trades, curve)
    res.metrics = compute_metrics(res)
    return res


def max_drawdown(curve: list[tuple[int, float]]) -> float:
    peak, mdd = -math.inf, 0.0
    for _, v in curve:
        peak = max(peak, v)
        if peak > 0:
            mdd = max(mdd, 1 - v / peak)
    return mdd


def compute_metrics(res: BacktestResult) -> dict:
    trades = res.trades
    years = max((res.end_ms - res.start_ms) / (365.25 * 86_400_000), 1 / 365)
    total_return = res.final_equity / res.initial_equity - 1
    cagr = (res.final_equity / res.initial_equity) ** (1 / years) - 1 if res.final_equity > 0 else -1.0
    mdd = max_drawdown(res.equity_curve)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    gross_win = sum(t.pnl for t in wins)
    gross_loss = -sum(t.pnl for t in losses)
    rets = []
    for (_, a), (_, b) in zip(res.equity_curve, res.equity_curve[1:]):
        if a > 0:
            rets.append(b / a - 1)
    sharpe = 0.0
    if len(rets) > 2:
        mean = sum(rets) / len(rets)
        sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1))
        sharpe = mean / sd * math.sqrt(365) if sd > 0 else 0.0
    by_bucket = defaultdict(list)
    for t in trades:
        by_bucket[f"{t.position.context.get('regime')}/{t.position.strategy}/{t.position.side}"].append(t.r_multiple)
    return {
        "trades": len(trades),
        "total_return": round(total_return, 4),
        "cagr": round(cagr, 4),
        "max_drawdown": round(mdd, 4),
        "win_rate": round(len(wins) / len(trades), 3) if trades else 0.0,
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0),
        "expectancy_r": round(sum(t.r_multiple for t in trades) / len(trades), 3) if trades else 0.0,
        "sharpe": round(sharpe, 3),
        "score": round(objective(cagr, mdd, len(trades), years), 4),
        "by_bucket": {k: {"n": len(v), "avg_r": round(sum(v) / len(v), 3)} for k, v in sorted(by_bucket.items())},
    }


def objective(cagr: float, mdd: float, n_trades: int, years: float) -> float:
    """Calmar-like score, penalised when there are too few trades to trust it."""
    base = cagr / max(mdd, 0.05)
    min_trades = max(10, 12 * years)
    if n_trades < min_trades:
        base *= n_trades / min_trades if base > 0 else 1.0
    return base
