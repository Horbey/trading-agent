"""Closed candles from a CSV file: open_time,open,high,low,close,volume,close_time (times in ms, UTC)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Candle:
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int


def load_csv(path: Path) -> list[Candle]:
    """Read candles, oldest first. The file needs a header row with the column names above."""
    with open(path, newline="") as fh:
        rows = [Candle(int(r["open_time"]), float(r["open"]), float(r["high"]), float(r["low"]),
                       float(r["close"]), float(r["volume"]), int(r["close_time"])) for r in csv.DictReader(fh)]
    return sorted(rows, key=lambda c: c.open_time)
