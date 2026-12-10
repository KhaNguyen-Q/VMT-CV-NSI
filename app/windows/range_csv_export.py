"""Formatting and calculations for the comparison window's range CSV export.

Range CSV export — SONIK QA Vision Tool

Behaviour:
    Writes timing, displacement and metadata for every labelled phase and
    cycle (Phase Summary + Cycle Detail rows).
Implementation:
    RANGE_EXPORT_COLUMNS (21 columns, trailing "Partial cycle");
    _PX_TO_MM = 0.1 fallback when the series has no finite mm;
    _range_cycle_records uses consecutive tops with a bottom between and may
    add leading or trailing partial cycles (blank period/frequency) up to the
    tagged cycle count;
    _vibration_numbers groups Phase 1->2->3; exported timestamps are relative
    to the first Phase 1 cycle; Phase 3 summaries include quiet gaps before
    the next Phase 1; cycle-detail times remain measured cycle bounds.
    write_range_export_csv (csv, floats formatted %.3f; summary = mean of
    cycles, Duration = sum).
Math:
    T_k = t_top,k+1 - t_top,k ; f_k = 1/T_k
    P2P_k = x(t_top,k) - min x(t_bottom in cycle) ; Amplitude = P2P/2
References:
    - Linear interpolation: https://en.wikipedia.org/wiki/Linear_interpolation
    - Harmonic oscillator: https://en.wikipedia.org/wiki/Harmonic_oscillator
Notes:
    Here "Amplitude" is half peak-to-peak; in automation/ "amplitude" means
    peak-to-peak. n consecutive tops give n-1 full periods; an unmatched
    endpoint segment may be added as a partial cycle to match the tagged count.
See: docs/SONIK QA Vision tool -codebase.md §4, 10
"""

import csv
import os

import numpy as np

try:
    from automation.tagged_cycles import tagged_cycle_count
except ModuleNotFoundError:
    from app.automation.tagged_cycles import tagged_cycle_count


_PX_TO_MM = 0.1

RANGE_EXPORT_COLUMNS = (
    "Vibration",
    "Phase",
    "Record Type",
    "Cycle #",
    "Cycle Start (s)",
    "Cycle End (s)",
    "Duration (s)",
    "High Peak (mm)",
    "Low Peak (mm)",
    "Peak-to-Peak (mm)",
    "Amplitude (mm)",
    "Cycle Period (s)",
    "Frequency (Hz)",
    "Cycle Count",
    "Client name",
    "Device number",
    "Date",
    "Camera",
    "FPS",
    "Treatment profile",
    # Yes/No on Cycle Detail rows (Yes = trailing cycle with no closing top, so
    # no period/frequency); blank on Phase Summary rows and in older exports.
    "Partial cycle",
)


def available_phases(ranges):
    """Return unique range labels in phase order for the export prompt."""
    phase_names = []
    seen_phases = set()
    for phase in ranges:
        label = (phase["label"] or "Unlabeled phase").strip()
        key = label.casefold()
        if key not in seen_phases:
            phase_names.append(label)
            seen_phases.add(key)

    canonical_order = {"phase 1": 0, "phase 2": 1, "phase 3": 2}
    phase_names.sort(
        key=lambda label: (
            canonical_order.get(label.casefold(), 3),
            label.casefold(),
        )
    )
    return phase_names


def ranges_for_phase(ranges, selected_phase):
    if selected_phase == "All phases":
        return list(ranges)
    return [
        phase
        for phase in ranges
        if (phase["label"] or "Unlabeled phase").strip().casefold()
        == selected_phase.casefold()
    ]


def _baseline_position_mm(series, time_s):
    times, positions = _position_series_mm(series)
    if times.size:
        return float(np.interp(time_s, times, positions))
    return None


def _position_series_mm(series):
    times = np.asarray(series["time_s"], dtype=float)
    mm = np.asarray(series["mm"], dtype=float)
    mm_mask = np.isfinite(times) & np.isfinite(mm)
    if np.any(mm_mask):
        return times[mm_mask], mm[mm_mask]

    px = np.asarray(series["px"], dtype=float)
    px_mask = np.isfinite(times) & np.isfinite(px)
    if np.any(px_mask):
        return times[px_mask], px[px_mask] * _PX_TO_MM
    return np.asarray([], dtype=float), np.asarray([], dtype=float)


def _phase_mean_position_mm(series, start_s, end_s):
    times, positions = _position_series_mm(series)
    in_phase = (times >= start_s) & (times <= end_s)
    if not np.any(in_phase):
        return None
    return float(np.mean(positions[in_phase]))


def _phase_relative_position_mm(series, time_s, phase_mean_mm):
    position = _baseline_position_mm(series, time_s)
    if position is None or phase_mean_mm is None:
        return None
    return position - phase_mean_mm


def _range_cycle_records(extrema, start_s, end_s, baseline, phase_mean_mm):
    range_extrema = [
        row
        for row in extrema
        if start_s <= row["time_s"] <= end_s
        and row["label"] in ("top", "bottom")
    ]
    tops = [row for row in range_extrema if row["label"] == "top"]
    bottoms = [row for row in range_extrema if row["label"] == "bottom"]
    expected_count = tagged_cycle_count(extrema, start_s, end_s)
    if expected_count and phase_mean_mm is None:
        raise ValueError(
            "Cannot center peak measurements because the selected phase "
            "contains no valid position samples."
        )
    cycles = []
    for start, end in zip(tops, tops[1:]):
        period = end["time_s"] - start["time_s"]
        if period <= 0:
            continue
        cycle_bottoms = [
            row
            for row in bottoms
            if start["time_s"] <= row["time_s"] <= end["time_s"]
        ]
        if not cycle_bottoms:
            continue

        high_peak = _phase_relative_position_mm(
            baseline, start["time_s"], phase_mean_mm
        )
        low_candidates = []
        for row in cycle_bottoms:
            position = _phase_relative_position_mm(
                baseline, row["time_s"], phase_mean_mm
            )
            if position is not None:
                low_candidates.append(position)
        low_peak = min(low_candidates) if low_candidates else None
        peak_to_peak = (
            high_peak - low_peak
            if high_peak is not None and low_peak is not None
            else None
        )
        cycles.append(
            {
                "start_s": start["time_s"],
                "end_s": end["time_s"],
                "duration_s": period,
                "high_peak_mm": high_peak,
                "low_peak_mm": low_peak,
                "peak_to_peak_mm": peak_to_peak,
                "amplitude_mm": peak_to_peak / 2 if peak_to_peak is not None else None,
                "period_s": period,
                "frequency_hz": 1 / period,
                "partial": False,
            }
        )

    cycle_starts = {cycle["start_s"] for cycle in cycles}
    for start in tops:
        if len(cycles) >= expected_count:
            break
        if start["time_s"] in cycle_starts or start["time_s"] >= end_s:
            continue
        high_peak = _phase_relative_position_mm(
            baseline, start["time_s"], phase_mean_mm
        )
        low_candidates = []
        for row in bottoms:
            if not start["time_s"] <= row["time_s"] <= end_s:
                continue
            position = _phase_relative_position_mm(
                baseline, row["time_s"], phase_mean_mm
            )
            if position is not None:
                low_candidates.append(position)
        low_peak = min(low_candidates) if low_candidates else None
        peak_to_peak = (
            high_peak - low_peak
            if high_peak is not None and low_peak is not None
            else None
        )
        cycles.append(
            {
                "start_s": start["time_s"],
                "end_s": end_s,
                "duration_s": end_s - start["time_s"],
                "high_peak_mm": high_peak,
                "low_peak_mm": low_peak,
                "peak_to_peak_mm": peak_to_peak,
                "amplitude_mm": peak_to_peak / 2 if peak_to_peak is not None else None,
                "period_s": None,
                "frequency_hz": None,
                "partial": True,
            }
        )
        cycle_starts.add(start["time_s"])

    if (
        len(cycles) < expected_count
        and tops
        and bottoms
        and bottoms[0]["time_s"] < tops[0]["time_s"]
    ):
        leading_bottoms = [
            row for row in bottoms if row["time_s"] < tops[0]["time_s"]
        ]
        high_peak = _phase_relative_position_mm(
            baseline, tops[0]["time_s"], phase_mean_mm
        )
        low_candidates = []
        for row in leading_bottoms:
            position = _phase_relative_position_mm(
                baseline, row["time_s"], phase_mean_mm
            )
            if position is not None:
                low_candidates.append(position)
        low_peak = min(low_candidates) if low_candidates else None
        peak_to_peak = (
            high_peak - low_peak
            if high_peak is not None and low_peak is not None
            else None
        )
        cycles.insert(
            0,
            {
                "start_s": leading_bottoms[0]["time_s"],
                "end_s": tops[0]["time_s"],
                "duration_s": tops[0]["time_s"] - leading_bottoms[0]["time_s"],
                "high_peak_mm": high_peak,
                "low_peak_mm": low_peak,
                "peak_to_peak_mm": peak_to_peak,
                "amplitude_mm": peak_to_peak / 2 if peak_to_peak is not None else None,
                "period_s": None,
                "frequency_hz": None,
                "partial": True,
            },
        )
    return cycles


def _mean(cycles, key):
    values = [cycle[key] for cycle in cycles if cycle[key] is not None]
    return float(np.mean(values)) if values else None


def _format_row(row):
    return [
        f"{value:.3f}" if isinstance(value, float) else value
        for value in (row.get(column, "") for column in RANGE_EXPORT_COLUMNS)
    ]


def _vibration_numbers(ranges):
    numbers = []
    next_phase = "phase 1"
    vibration = 0
    active_vibration = None

    for phase in ranges:
        label = (phase["label"] or "").strip().casefold()
        if label == "phase 1":
            vibration += 1
            active_vibration = vibration
            next_phase = "phase 2"
        elif label == "phase 2" and next_phase == "phase 2":
            next_phase = "phase 3"
        elif label == "phase 3" and next_phase == "phase 3":
            next_phase = None
        else:
            vibration += 1
            active_vibration = vibration
            next_phase = "phase 1"

        numbers.append(active_vibration)

    return numbers


def _phase1_timestamp_origin(ranges, extrema, baseline):
    phase1_cycles = []
    for phase in ranges:
        if (phase["label"] or "").strip().casefold() != "phase 1":
            continue
        phase_mean_mm = _phase_mean_position_mm(
            baseline, phase["start_s"], phase["end_s"]
        )
        phase1_cycles.extend(
            _range_cycle_records(
                extrema,
                phase["start_s"],
                phase["end_s"],
                baseline,
                phase_mean_mm,
            )
        )
    if not phase1_cycles:
        return 0.0
    return min(cycle["start_s"] for cycle in phase1_cycles)


def write_range_export_csv(
    path, ranges, extrema, baseline, metadata, time_origin_ranges=None
):
    """Write rebased rows, close Phase 3 summary gaps, return cycle count."""
    origin_ranges = ranges if time_origin_ranges is None else time_origin_ranges
    time_origin_s = _phase1_timestamp_origin(
        origin_ranges, extrema, baseline
    )
    metadata_values = {
        "Client name": metadata.get("Client Name", ""),
        "Device number": metadata.get("Device number", ""),
        "Date": metadata.get("Date", ""),
        "Camera": metadata.get("Camera", ""),
        "FPS": metadata.get("FPS", ""),
        "Treatment profile": metadata.get("Treatment profile", ""),
    }

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    phase_exports = []
    total_cycles = 0
    for phase, vibration in zip(ranges, _vibration_numbers(ranges)):
        phase_mean_mm = _phase_mean_position_mm(
            baseline, phase["start_s"], phase["end_s"]
        )
        cycles = _range_cycle_records(
            extrema,
            phase["start_s"],
            phase["end_s"],
            baseline,
            phase_mean_mm,
        )
        total_cycles += len(cycles)
        phase_label = phase["label"] or "Unlabeled phase"
        phase_start_s = phase["start_s"]
        if phase_label.strip().casefold() == "phase 1" and cycles:
            phase_start_s = cycles[0]["start_s"]
        phase_exports.append(
            {
                "phase": phase,
                "vibration": vibration,
                "label": phase_label,
                "start_s": phase_start_s,
                "end_s": phase["end_s"],
                "cycles": cycles,
            }
        )

    for current, following in zip(phase_exports, phase_exports[1:]):
        if (
            current["label"].strip().casefold() == "phase 3"
            and following["label"].strip().casefold() == "phase 1"
        ):
            current["end_s"] = max(
                current["end_s"], following["start_s"]
            )

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(RANGE_EXPORT_COLUMNS)
        for phase_export in phase_exports:
            phase = phase_export["phase"]
            vibration_name = f"Vibration {phase_export['vibration']}"
            phase_label = phase_export["label"]
            cycles = phase_export["cycles"]
            summary = {
                "Vibration": vibration_name,
                "Phase": phase_label,
                "Record Type": "Phase Summary",
                "Cycle #": "Total cycles",
                "Cycle Start (s)": (
                    f"START ({phase_export['start_s'] - time_origin_s:.3f})"
                ),
                "Cycle End (s)": (
                    f"END ({phase_export['end_s'] - time_origin_s:.3f})"
                ),
                "Duration (s)": sum(cycle["duration_s"] for cycle in cycles),
                "High Peak (mm)": _mean(cycles, "high_peak_mm"),
                "Low Peak (mm)": _mean(cycles, "low_peak_mm"),
                "Peak-to-Peak (mm)": _mean(cycles, "peak_to_peak_mm"),
                "Amplitude (mm)": _mean(cycles, "amplitude_mm"),
                "Cycle Period (s)": _mean(cycles, "period_s"),
                "Frequency (Hz)": _mean(cycles, "frequency_hz"),
                "Cycle Count": len(cycles),
                **metadata_values,
            }
            writer.writerow(_format_row(summary))

            for cycle_number, cycle in enumerate(cycles, start=1):
                detail = {
                    "Vibration": vibration_name,
                    "Phase": phase_label,
                    "Record Type": "Cycle Detail",
                    "Cycle #": cycle_number,
                    "Cycle Start (s)": cycle["start_s"] - time_origin_s,
                    "Cycle End (s)": cycle["end_s"] - time_origin_s,
                    "Duration (s)": cycle["duration_s"],
                    "High Peak (mm)": cycle["high_peak_mm"],
                    "Low Peak (mm)": cycle["low_peak_mm"],
                    "Peak-to-Peak (mm)": cycle["peak_to_peak_mm"],
                    "Amplitude (mm)": cycle["amplitude_mm"],
                    "Cycle Period (s)": cycle["period_s"],
                    "Frequency (Hz)": cycle["frequency_hz"],
                    "Cycle Count": len(cycles),
                    **metadata_values,
                    "Partial cycle": "Yes" if cycle["partial"] else "No",
                }
                writer.writerow(_format_row(detail))
    return total_cycles
