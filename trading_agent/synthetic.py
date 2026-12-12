"""Made-up price paths for the tests and the example. Not market data."""
from __future__ import annotations

import math
import random
from datetime import date, datetime, timezone

from .backtest import MarketHistory
from .data import Candle

DAY = 86_400_000
H4 = 14_400_000


def ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)


def make_candles(prices, start_ms, step_ms, noise=0.01, seed=1):
    rng = random.Random(seed)
    out, prev = [], prices[0]
    for i, p in enumerate(prices):
        hi = max(prev, p) * (1 + abs(rng.gauss(0, noise)))
        lo = min(prev, p) * (1 - abs(rng.gauss(0, noise)))
        t = start_ms + i * step_ms
        out.append(Candle(t, prev, hi, lo, p, 1.0, t + step_ms - 1))
        prev = p
    return out


def synthetic_history(days=900, seed=3):
    """BTC/ETH-like path: bull, bear, sideways; daily + 4h candles."""
    rng = random.Random(seed)
    start = ms(date(2023, 1, 1))
    p, path = 20_000.0, []
    for i in range(days * 6):
        drift = 0.0012 if i < days * 2 else (-0.0011 if i < days * 4 else 0.0)
        p *= math.exp(drift + rng.gauss(0, 0.012))
        path.append(p)
    bars = make_candles(path, start, H4, 0.004, seed)
    daily = []
    for d in range(days):
        chunk = bars[d * 6:(d + 1) * 6]
        daily.append(Candle(chunk[0].open_time, chunk[0].open, max(c.high for c in chunk),
                            min(c.low for c in chunk), chunk[-1].close, 6.0, chunk[-1].close_time))
    eth_bars = [Candle(c.open_time, c.open / 15, c.high / 15, c.low / 15, c.close / 15, 1, c.close_time) for c in bars]
    eth_daily = [Candle(c.open_time, c.open / 15, c.high / 15, c.low / 15, c.close / 15, 1, c.close_time) for c in daily]
    return MarketHistory({"BTCUSDT": bars, "ETHUSDT": eth_bars}, {"BTCUSDT": daily, "ETHUSDT": eth_daily}, daily)
