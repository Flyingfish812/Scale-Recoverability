"""A one-line progress readout for scripts that repeat the same step many times."""

from __future__ import annotations

import sys
import time
from typing import Iterable, Iterator, Optional, TextIO

__all__ = ["track", "format_duration"]


def format_duration(seconds: float) -> str:
    """Render a duration as ``12s``, ``3m05s`` or ``1h02m``."""
    if seconds != seconds or seconds < 0:  # NaN or negative
        return "--"
    total = int(round(seconds))
    if total < 60:
        return f"{total:d}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes:d}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h{minutes:02d}m"


class _Readout:
    """Rewrite one terminal line, without leaving residue from a longer one."""

    def __init__(self, label: str, width: int, stream: TextIO) -> None:
        self.label = label
        self.width = max(int(width), 5)
        self.stream = stream
        self._previous = 0

    def draw(self, done: int, total: Optional[int], started: float) -> None:
        elapsed = time.perf_counter() - started
        if total and total > 0:
            fraction = min(max(done / total, 0.0), 1.0)
            filled = int(round(fraction * self.width))
            bar = "=" * filled + "." * (self.width - filled)
            rate = done / elapsed if elapsed > 0 else 0.0
            remaining = (total - done) / rate if rate > 0 else 0.0
            text = (f"{self.label} [{bar}] {done}/{total}"
                    f" {100.0 * fraction:5.1f}% {format_duration(elapsed)}"
                    f" eta {format_duration(remaining)}")
        else:
            text = f"{self.label} {done} {format_duration(elapsed)}"
        padding = " " * max(self._previous - len(text), 0)
        self._previous = len(text)
        self.stream.write("\r" + text + padding)
        self.stream.flush()

    def close(self, done: int, total: Optional[int], started: float) -> None:
        self.draw(done, total, started)
        self.stream.write("\n")
        self.stream.flush()


def track(
    iterable: Iterable,
    *,
    total: Optional[int] = None,
    label: str = "",
    stream: Optional[TextIO] = None,
    min_interval: float = 0.5,
    enabled: bool = True,
    width: int = 24,
) -> Iterator:
    """Yield the items of ``iterable`` while reporting progress on one line."""
    if not enabled:
        yield from iterable
        return

    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            total = None

    out = stream if stream is not None else sys.stderr
    readout = _Readout(label or "progress", width, out)
    started = time.perf_counter()
    last = started
    done = 0
    for item in iterable:
        yield item
        done += 1
        now = time.perf_counter()
        if now - last >= min_interval:
            readout.draw(done, total, started)
            last = now
    readout.close(done, total, started)
