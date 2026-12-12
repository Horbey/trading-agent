"""Pure-Python indicators. Every function returns a list aligned with the input (None = warm-up)."""
from __future__ import annotations

import math
from typing import Optional, Sequence

Series = list[Optional[float]]


def sma(values: Sequence[float], n: int) -> Series:
    out: Series = [None] * len(values)
    s = 0.0
    for i, v in enumerate(values):
        s += v
        if i >= n:
            s -= values[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def ema(values: Sequence[float], n: int) -> Series:
    out: Series = [None] * len(values)
    if len(values) < n:
        return out
    k = 2.0 / (n + 1)
    prev = sum(values[:n]) / n
    out[n - 1] = prev
    for i in range(n, len(values)):
        prev = values[i] * k + prev * (1 - k)
        out[i] = prev
    return out


def _wilder(values: Sequence[float], n: int, start: int) -> Series:
    """Wilder smoothing of values[start:], seeded with a simple mean."""
    out: Series = [None] * len(values)
    if len(values) - start < n:
        return out
    prev = sum(values[start:start + n]) / n
    out[start + n - 1] = prev
    for i in range(start + n, len(values)):
        prev = (prev * (n - 1) + values[i]) / n
        out[i] = prev
    return out


def true_range(highs, lows, closes) -> list[float]:
    tr = [highs[0] - lows[0]]
    for i in range(1, len(closes)):
        tr.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
    return tr


def atr(highs, lows, closes, n: int = 14) -> Series:
    """Wilder ATR (first TR uses bar 1)."""
    tr = true_range(highs, lows, closes)
    return _wilder(tr, n, 1)


def rsi(closes: Sequence[float], n: int = 14) -> Series:
    out: Series = [None] * len(closes)
    if len(closes) <= n:
        return out
    gains = [0.0] + [max(closes[i] - closes[i - 1], 0.0) for i in range(1, len(closes))]
    losses = [0.0] + [max(closes[i - 1] - closes[i], 0.0) for i in range(1, len(closes))]
    ag, al = _wilder(gains, n, 1), _wilder(losses, n, 1)
    for i in range(len(closes)):
        if ag[i] is None:
            continue
        out[i] = 100.0 if al[i] == 0 else 100.0 - 100.0 / (1 + ag[i] / al[i])
    return out


def adx(highs, lows, closes, n: int = 14) -> Series:
    size = len(closes)
    out: Series = [None] * size
    if size < 2 * n + 1:
        return out
    pdm, ndm = [0.0], [0.0]
    for i in range(1, size):
        up, down = highs[i] - highs[i - 1], lows[i - 1] - lows[i]
        pdm.append(up if up > down and up > 0 else 0.0)
        ndm.append(down if down > up and down > 0 else 0.0)
    tr = true_range(highs, lows, closes)
    s_tr, s_p, s_n = _wilder(tr, n, 1), _wilder(pdm, n, 1), _wilder(ndm, n, 1)
    dx = [0.0] * size
    first = None
    for i in range(size):
        if s_tr[i] is None or s_tr[i] == 0:
            continue
        dip, din = 100 * s_p[i] / s_tr[i], 100 * s_n[i] / s_tr[i]
        dx[i] = 0.0 if dip + din == 0 else 100 * abs(dip - din) / (dip + din)
        if first is None:
            first = i
    if first is None:
        return out
    return _wilder(dx, n, first)


def bollinger(closes: Sequence[float], n: int = 20, k: float = 2.0) -> tuple[Series, Series, Series]:
    mid = sma(closes, n)
    up: Series = [None] * len(closes)
    lo: Series = [None] * len(closes)
    s2 = 0.0
    for i, x in enumerate(closes):
        s2 += x * x
        if i >= n:
            s2 -= closes[i - n] ** 2
        if i >= n - 1:
            m = mid[i]
            sd = math.sqrt(max(s2 / n - m * m, 0.0))
            up[i], lo[i] = m + k * sd, m - k * sd
    return mid, up, lo


def donchian_prior(highs, lows, n: int) -> tuple[Series, Series]:
    """Highest high / lowest low of the n bars BEFORE bar i (no look-ahead, breakout-friendly)."""
    from collections import deque
    hi: Series = [None] * len(highs)
    lo: Series = [None] * len(lows)
    qh: deque = deque()   # indices with decreasing highs
    ql: deque = deque()   # indices with increasing lows
    for i in range(len(highs)):
        if i >= n:
            while qh[0] < i - n:
                qh.popleft()
            while ql[0] < i - n:
                ql.popleft()
            hi[i], lo[i] = highs[qh[0]], lows[ql[0]]
        while qh and highs[qh[-1]] <= highs[i]:
            qh.pop()
        qh.append(i)
        while ql and lows[ql[-1]] >= lows[i]:
            ql.pop()
        ql.append(i)
    return hi, lo


def rolling_percentile_rank(values: Series, window: int) -> Series:
    """Percentile rank (0..1) of values[i] within the trailing window."""
    import bisect
    out: Series = [None] * len(values)
    sorted_win: list[float] = []          # non-None values of values[i-window:i], kept sorted
    for i in range(len(values)):
        if i > window:
            old = values[i - window - 1]
            if old is not None:
                del sorted_win[bisect.bisect_left(sorted_win, old)]
        v = values[i]
        if v is not None and i >= window and len(sorted_win) >= window // 2:
            out[i] = bisect.bisect_right(sorted_win, v) / len(sorted_win)
        if v is not None:
            bisect.insort(sorted_win, v)
    return out
