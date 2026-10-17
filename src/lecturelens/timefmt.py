"""Timestamp formatting."""

from __future__ import annotations


def hms(seconds: float) -> str:
    """12.3 -> '0:12', 3725 -> '1:02:05'."""
    total = max(int(seconds), 0)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
