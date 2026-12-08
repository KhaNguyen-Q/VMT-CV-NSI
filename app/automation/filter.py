"""Time-bound filtering helpers for signal automation."""

import numpy as np


def _normalized_bounds(start_s, end_s):
    start_s = float(start_s)
    end_s = float(end_s)
    if not np.isfinite(start_s) or not np.isfinite(end_s):
        raise ValueError("Time bounds must be finite.")
    return min(start_s, end_s), max(start_s, end_s)


def filter_signal_by_time(times, values, start_s, end_s):
    """Return signal samples whose timestamps fall within inclusive bounds."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if times.ndim != 1 or values.ndim != 1 or times.size != values.size:
        raise ValueError("Signal times and values must be equal-length arrays.")

    start_s, end_s = _normalized_bounds(start_s, end_s)
    mask = np.isfinite(times) & (times >= start_s) & (times <= end_s)
    return times[mask], values[mask]


def filter_extrema_by_time(extrema, start_s, end_s):
    """Return tagged extrema whose timestamps fall within inclusive bounds."""
    start_s, end_s = _normalized_bounds(start_s, end_s)
    return [
        row
        for row in extrema
        if start_s <= float(row["time_s"]) <= end_s
    ]
