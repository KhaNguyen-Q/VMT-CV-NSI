"""Counts for cycles tagged by alternating top and bottom extrema.

Tagged cycle count — SONIK QA Vision Tool

Behaviour:
    Counts cycles in a time range from alternating top/bottom extrema tags.
Implementation:
    tagged_cycle_count(extrema, start_s, end_s) = min(#top, #bottom) in range.
Notes:
    Used as the "11 cycles" target for Phase 1 auto-refinement and as the
    expected cycle count in the range export.
See: docs/SONIK QA Vision tool -codebase.md §7.7, 10
"""


def tagged_cycle_count(extrema, start_s, end_s):
    """Count paired top/bottom extrema inside an inclusive time range."""
    in_range = [
        row
        for row in extrema
        if start_s <= row["time_s"] <= end_s
        and row["label"] in ("top", "bottom")
    ]
    top_count = sum(row["label"] == "top" for row in in_range)
    bottom_count = sum(row["label"] == "bottom" for row in in_range)
    return min(top_count, bottom_count)
