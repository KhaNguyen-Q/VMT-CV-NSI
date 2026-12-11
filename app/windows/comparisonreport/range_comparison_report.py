"""Build range-comparison reports from exported phase and cycle data."""

import csv
import math
import os
from inspect import signature
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QMessageBox

from windows.NSIReportformat import save_report_json
from .range_comparison_docx import save_range_reports
try:
    from analysis.comparator import (
        RANGE_METHOD_LABELS,
        baseline_coverage,
        compare_range_export,
        estimate_level_clustering,
        overall_verdict,
        summarize_level,
    )
except ModuleNotFoundError:
    from app.analysis.comparator import (
        RANGE_METHOD_LABELS,
        baseline_coverage,
        compare_range_export,
        estimate_level_clustering,
        overall_verdict,
        summarize_level,
    )

_PX_TO_MM = 1.0 / 10.0


def _range_export_boxplot_figure(comparison_rows):
    baseline_boxes = []
    comparison_boxes = []
    labels = []
    positions = []
    plotted_measurement = None
    for row in comparison_rows:
        measurement = row["measurement"]
        if measurement not in ("Amplitude (mm)", "Amplitude (mm) - SD"):
            continue
        baseline = row.get("baseline_statistics")
        values = np.asarray(row["comparison_values"], dtype=float)
        values = values[np.isfinite(values)]
        if baseline is None or not values.size:
            continue
        try:
            baseline_values = {
                key: float(baseline[key])
                for key in ("min", "q25", "median", "q75", "max")
            }
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(list(baseline_values.values())).all():
            continue

        context = [str(row["phase"]), str(row["vibration"])]
        if row["device"] is not None:
            context.insert(0, f"Device {row['device']}")
        labels.append(" / ".join(context))
        plotted_measurement = measurement
        baseline_boxes.append(
            {
                "label": "Expected baseline",
                "whislo": baseline_values["min"],
                "q1": baseline_values["q25"],
                "med": baseline_values["median"],
                "q3": baseline_values["q75"],
                "whishi": baseline_values["max"],
                "fliers": [],
            }
        )
        comparison_boxes.append(
            {
                "label": "Comparison",
                "whislo": float(np.min(values)),
                "q1": float(np.percentile(values, 25)),
                "med": float(np.median(values)),
                "q3": float(np.percentile(values, 75)),
                "whishi": float(np.max(values)),
                "fliers": [],
            }
        )
        positions.append(len(labels) * 2)

    if not baseline_boxes:
        return None

    figure = Figure(figsize=(8, max(2.5, len(labels) * 0.65)))
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_subplot(1, 1, 1)
    baseline_positions = [position - 0.35 for position in positions]
    comparison_positions = [position + 0.35 for position in positions]
    orientation = (
        {"orientation": "horizontal"}
        if "orientation" in signature(axis.bxp).parameters
        else {"vert": False}
    )
    for stats, box_positions, color in (
        (baseline_boxes, baseline_positions, "#4C78A8"),
        (comparison_boxes, comparison_positions, "#F58518"),
    ):
        artists = axis.bxp(
            stats,
            positions=box_positions,
            widths=0.55,
            patch_artist=True,
            manage_ticks=False,
            showfliers=False,
            **orientation,
        )
        for box in artists["boxes"]:
            box.set_facecolor(color)
            box.set_alpha(0.65)

    axis.set_yticks(positions, labels)
    axis.set_xlabel(plotted_measurement)
    axis.set_title(
        f"{plotted_measurement} distribution: expected baseline vs comparison"
    )
    axis.grid(axis="x", alpha=0.25)
    axis.legend(
        handles=(
            Patch(facecolor="#4C78A8", alpha=0.65, label="Expected baseline"),
            Patch(facecolor="#F58518", alpha=0.65, label="Comparison"),
        ),
        loc="best",
    )
    figure.tight_layout()
    output = BytesIO()
    canvas.print_png(output)
    figure.clear()
    output.seek(0)
    return output


def build_range_comparison_report_data(comparison, selection):
    summary_sections = []
    detailed_sections = []
    suffixes = {
        "Duration (s)": " s",
        "High Peak (mm)": " mm",
        "Low Peak (mm)": " mm",
        "Peak-to-Peak (mm)": " mm",
        "Amplitude (mm)": " mm",
        "Cycle Period (s)": " s",
        "Frequency (Hz)": " Hz",
        "Cycle Count": "",
        "Cycle Start (s)": " s",
        "Cycle End (s)": " s",
    }

    comparison_sections = compare_range_export(
        selection["config_path"],
        selection["treatment_profile"],
        comparison,
        selection["range_selection_method"],
    )
    try:
        clustering = estimate_level_clustering(
            selection["config_path"],
            selection["treatment_profile"],
            selection["range_selection_method"],
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"Could not estimate baseline clustering: {exc}")
        clustering = {}
    severities = []
    csv_rows = []
    output_summaries = []
    comparison_device = _unique_column_values(comparison, "Device number")
    for label, comparison_rows in comparison_sections:
        detail_display_rows = []
        by_measurement = {}
        for result in comparison_rows:
            measurement = result["comparison_measurement"]
            suffix = suffixes.get(measurement, "")
            context = [
                f"Phase {result['phase']}"
                if str(result["phase"]).isdigit()
                else str(result["phase"]),
                str(result["vibration"]),
                str(result["record_type"]),
            ]
            if result["device"] is not None:
                context.insert(0, f"Device {result['device']}")
            metric_label = " / ".join((*context, measurement))
            statistics = result.get("baseline_statistics", {})
            severity = result["severity"]
            severities.append(severity)
            mean = statistics.get("mean")
            if mean is None or pd.isna(mean):
                baseline_value = "Reference mean unavailable"
            else:
                baseline_value = f"{float(mean):.3f}{suffix}"
            if result["observed"] is None:
                comparison_value = f"Not available - {severity}"
            else:
                comparison_value = (
                    f"{result['observed']:.3f}{suffix} (n={result['count']})"
                    f" - {severity}"
                )
            detail_display_rows.append(
                (metric_label, baseline_value, comparison_value)
            )
            by_measurement.setdefault(measurement, []).append(result)
            csv_rows.append(
                _range_comparison_row(
                    label,
                    selection["treatment_profile"],
                    result,
                    comparison_device,
                )
            )

        plot = None  # the engineering report has no box-plot pages
        notes = [
            "Detailed phase, device, vibration, record-type, and measurement "
            "results are included in the companion CSV."
        ]
        detailed_sections.append(
            (
                f"{label} range output",
                detail_display_rows,
                notes,
                plot,
                plot,
                None,
            )
        )

        summary_rows = []
        for measurement, measurement_results in by_measurement.items():
            measurement_statuses = [
                result["severity"] for result in measurement_results
            ]
            counts = {
                severity: measurement_statuses.count(severity)
                for severity in (
                    "NORMAL",
                    "WARNING",
                    "REVIEW",
                    "FAIL CANDIDATE",
                    "INCONCLUSIVE",
                )
            }
            measurement_level = summarize_level(
                measurement_results,
                selection["range_selection_method"],
                clustering.get(label),
            )
            summary_rows.append(
                (
                    measurement,
                    str(len(measurement_statuses)),
                    f"{measurement_level['verdict']}; "
                    f"{_level_outside_text(measurement_level)}; "
                    + "; ".join(
                        f"{count} {severity.lower()}"
                        for severity, count in counts.items()
                    ),
                )
            )
        measurement_results = [
            result
            for values in by_measurement.values()
            for result in values
        ]
        measurement_statuses = [
            result["severity"] for result in measurement_results
        ]
        level = summarize_level(
            comparison_rows,
            selection["range_selection_method"],
            clustering.get(label),
        )
        output_status = level["verdict"]
        output_counts = {
            severity: sum(
                sum(
                    result["severity"] == severity
                    for result in values
                )
                for values in by_measurement.values()
            )
            for severity in (
                "NORMAL",
                "WARNING",
                "REVIEW",
                "FAIL CANDIDATE",
                "INCONCLUSIVE",
            )
        }
        output_summaries.append(
            {
                "analysis": label,
                "severity": output_status,
                "level": level,
                "checked": len(comparison_rows),
                "range_csvs": sorted(
                    {
                        str(result["range_csv"])
                        for result in comparison_rows
                        if result.get("range_csv")
                    }
                ),
                "comparison_settings": next(
                    (
                        result["comparison_settings"]
                        for result in comparison_rows
                        if result.get("comparison_settings")
                    ),
                    {},
                ),
                **output_counts,
                **_deviation_summary(
                    measurement_results,
                    variability=label == "Device-variability",
                ),
            }
        )
        summary_rows.append(
            (
                "Overall",
                str(len(comparison_rows)),
                f"{output_status}; {_level_outside_text(level)}; "
                + "; ".join(
                    f"{count} {severity.lower()}"
                    for severity, count in output_counts.items()
                ),
            )
        )
        summary_sections.append(
            (
                f"{label} summary",
                summary_rows,
                notes,
                plot,
                plot,
                None,
            )
        )

    return (
        summary_sections,
        detailed_sections,
        severities,
        csv_rows,
        output_summaries,
    )


def _level_outside_text(level):
    """'k/N outside P05-P95 (r% vs e% expected, p=...)' for one roll-up."""
    method = RANGE_METHOD_LABELS.get(level["method"], level["method"])
    if not level["scored"]:
        return f"0 points scored against {method}"
    return (
        f"{level['outside']}/{level['scored']} outside {method} "
        f"({level['outside_rate']:.1%} vs {level['expected_rate']:.2%} "
        f"expected, {level['test']} p={level['p_value']:.3g})"
    )


def _level_reason(summary):
    """One docx/JSON summary line for an analysis level."""
    level = summary["level"]
    text = (
        f"{summary['analysis']}: {level['verdict']}; "
        f"{_level_outside_text(level)}; "
        f"{level['inconclusive']} of {level['checked']} points inconclusive."
    )
    if level["verdict"] == "INCONCLUSIVE" and level["inconclusive_reasons"]:
        text += " Reason: " + " ".join(level["inconclusive_reasons"])
    if level["out_of_range_points"]:
        text += " Out of range: " + "; ".join(level["out_of_range_points"]) + "."
    return text


def _coverage_reason(coverage):
    membership = coverage["comparison_device_in_baseline"]
    members = ", ".join(
        f"{device} {'is' if inside else 'is not'} in the baseline"
        for device, inside in membership.items()
    ) or "comparison device unknown"
    return (
        f"Coverage: baseline has {coverage['baseline_devices']} "
        f"device{'' if coverage['baseline_devices'] == 1 else 's'} "
        f"(device-level scoring needs at least {coverage['minimum_devices']}); "
        f"{members}; FPS group {coverage['fps_group']}."
    )


def _deviation_summary(results, variability=False):
    scored = [
        result
        for result in results
        if result.get("deviation_sd") is not None
        and math.isfinite(float(result["deviation_sd"]))
    ]
    deviations = [float(result["deviation_sd"]) for result in scored]
    thresholds = (
        scored[0].get("comparison_settings", {})
        if scored
        else {}
    )
    warning_sd = thresholds.get("warning_sd")
    review_sd = thresholds.get("review_sd")
    failure_sd = thresholds.get("failure_sd")
    exceedances = {
        "Measurements > warning threshold": 0,
        "Measurements > review threshold": 0,
        "Measurements > failure threshold": 0,
    }
    if variability:
        exceedances.update(
            {
                "Variability metrics > warning threshold": 0,
                "Variability metrics > review threshold": 0,
                "Variability metrics > failure threshold": 0,
            }
        )
    for result in scored:
        deviation = float(result["deviation_sd"])
        for label, threshold in (
            ("warning", warning_sd),
            ("review", review_sd),
            ("failure", failure_sd),
        ):
            if threshold is not None and deviation > threshold:
                exceedances[f"Measurements > {label} threshold"] += 1
                if variability:
                    exceedances[f"Variability metrics > {label} threshold"] += 1
    return {
        "Maximum Deviation Score (SD)": max(deviations, default=None),
        "Mean Deviation Score (SD)": (
            float(np.mean(deviations)) if deviations else None
        ),
        "Median Deviation Score (SD)": (
            float(np.median(deviations)) if deviations else None
        ),
        **exceedances,
    }


def _highest_deviation_severity(severities):
    severity_order = ("NORMAL", "WARNING", "REVIEW", "FAIL CANDIDATE")
    scored_severities = [
        severity for severity in severities if severity in severity_order
    ]
    if not scored_severities:
        return "INCONCLUSIVE"
    return max(scored_severities, key=severity_order.index)


def _range_export_report_sections(window, selection):
    summary_sections, _details, statuses, _csv_rows, _summaries = (
        build_range_comparison_report_data(
            window._comparison_range_df, selection
        )
    )
    return summary_sections, statuses


build_range_export_report_data = build_range_comparison_report_data
_range_export_report_data = build_range_comparison_report_data


RANGE_COMPARISON_COLUMNS = (
    "Analysis level",
    "Treatment profile",
    "Device number",
    "Phase",
    "Vibration",
    "Record type",
    "Cycle #",
    "Cycle start (s)",
    "Cycle end (s)",
    "Measurement",
    "Unit",
    "Observed",
    "Observed n",
    "Reference mean",
    "Reference SD",
    "Reference n",
    "Range low",
    "Range high",
    "Range method",
    "Inside range",
    "Deviation (SD)",
    "Severity",
    "Note",
)

_UNIT_SUFFIXES = (("(mm)", "mm"), ("(s)", "s"), ("(Hz)", "Hz"))


def _measurement_unit(measurement):
    base, _separator, statistic = str(measurement).partition(" - ")
    unit = (
        "cycles"
        if base == "Cycle Count"
        else next(
            (unit for suffix, unit in _UNIT_SUFFIXES if base.endswith(suffix)),
            "",
        )
    )
    if statistic == "CV%":
        return "%"
    if statistic == "Variance":
        return f"{unit}^2" if unit else ""
    return unit


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rounded(value, significant=6):
    number = _finite_number(value)
    return None if number is None else float(f"{number:.{significant}g}")


def _range_comparison_note(result, mean, std):
    if result.get("note"):
        return str(result["note"])
    if result.get("error"):
        return str(result["error"])
    if result["severity"] != "INCONCLUSIVE":
        return ""
    if result.get("observed") is None:
        return "Observed value unavailable."
    if mean is None or std is None:
        return "Reference mean or SD unavailable."
    if std == 0:
        return "Reference SD is 0 and the observed value differs from the mean."
    return ""


def _range_comparison_row(
    label, treatment_profile, result, comparison_device=""
):
    """Flatten one scored comparison result into the tidy CSV row shape."""
    statistics = result.get("baseline_statistics") or {}
    cycle = result.get("cycle") or {}
    mean = _finite_number(statistics.get("mean"))
    std = _finite_number(statistics.get("std"))
    observed = _finite_number(result.get("observed"))
    lower = _finite_number(result.get("lower"))
    upper = _finite_number(result.get("upper"))
    inside = {True: "yes", False: "no"}.get(result.get("inside_range"), "")
    reference_n = _finite_number(statistics.get("n"))
    return {
        "Analysis level": label,
        "Treatment profile": treatment_profile,
        "Device number": (
            result.get("device")
            or cycle.get("device")
            or comparison_device
            or ""
        ),
        "Phase": result["phase"],
        "Vibration": result["vibration"],
        "Record type": result["record_type"],
        "Cycle #": cycle.get("number", ""),
        "Cycle start (s)": cycle.get("start", ""),
        "Cycle end (s)": cycle.get("end", ""),
        "Measurement": result["comparison_measurement"],
        "Unit": _measurement_unit(result["comparison_measurement"]),
        "Observed": _rounded(observed),
        "Observed n": result["count"],
        "Reference mean": _rounded(mean),
        "Reference SD": _rounded(std),
        "Reference n": None if reference_n is None else int(reference_n),
        "Range low": _rounded(lower),
        "Range high": _rounded(upper),
        "Range method": result.get("method", ""),
        "Inside range": inside,
        "Deviation (SD)": _rounded(result.get("deviation_sd"), 4),
        "Severity": result["severity"],
        "Note": _range_comparison_note(result, mean, std),
    }


def _write_range_comparison_csv(path, rows):
    """Write the tidy, Excel-filterable comparison table (one scored value per row)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=RANGE_COMPARISON_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: "" if row.get(column) is None else row.get(column)
                    for column in RANGE_COMPARISON_COLUMNS
                }
            )


def _unique_column_values(dataframe, column):
    if dataframe is None or column not in getattr(dataframe, "columns", ()):
        return ""
    values = (
        dataframe[column].dropna().astype(str).str.strip().replace("", np.nan)
        .dropna().unique().tolist()
    )
    return "; ".join(sorted(values))


def _range_comparison_run_info(
    report_metadata, selection, comparison, output_summaries, assessment,
    assessment_reasons, coverage=None,
):
    """Run-level facts shared by every comparison row (written once)."""
    run_info = {
        key: "" if value is None else str(value)
        for key, value in report_metadata.items()
    }
    run_info["Comparison device number(s)"] = _unique_column_values(
        comparison, "Device number"
    )
    run_info["Comparison FPS"] = _unique_column_values(comparison, "FPS")
    settings = next(
        (
            summary["comparison_settings"]
            for summary in output_summaries
            if summary.get("comparison_settings")
        ),
        {},
    )
    for name, field in (
        ("warning_sd", "Warning threshold (SD)"),
        ("review_sd", "Review threshold (SD)"),
        ("failure_sd", "Failure threshold (SD)"),
    ):
        if name in settings:
            run_info[field] = str(settings[name])
    for summary in output_summaries:
        if summary.get("range_csvs"):
            run_info[f"{summary['analysis']} reference CSV"] = "; ".join(
                summary["range_csvs"]
            )
    run_info.setdefault(
        "Baseline range method",
        str(selection.get("range_selection_method") or ""),
    )
    run_info["Assessment"] = assessment
    run_info["Overall rule"] = (
        "Worst level verdict (NORMAL < REVIEW < INCONCLUSIVE < FAIL CANDIDATE)"
    )
    for summary in output_summaries:
        level = summary.get("level")
        if not level:
            continue
        name = summary["analysis"]
        run_info[f"{name} verdict"] = level["verdict"]
        run_info[f"{name} points scored"] = str(level["scored"])
        run_info[f"{name} points outside range"] = str(level["outside"])
        run_info[f"{name} outside rate"] = (
            "" if level["outside_rate"] is None else f"{level['outside_rate']:.4f}"
        )
        run_info[f"{name} expected outside rate"] = f"{level['expected_rate']:.4f}"
        run_info[f"{name} p-value"] = (
            "" if level["p_value"] is None else f"{level['p_value']:.4g}"
        )
        run_info[f"{name} test"] = level["test"]
        run_info[f"{name} within-device correlation (ICC)"] = (
            f"{level['cluster_icc']:.4f}"
        )
        run_info[f"{name} inconclusive points"] = str(level["inconclusive"])
        if level["inconclusive_reasons"]:
            run_info[f"{name} inconclusive reasons"] = " ".join(
                level["inconclusive_reasons"]
            )
        if level["out_of_range_points"]:
            run_info[f"{name} out-of-range points"] = "; ".join(
                level["out_of_range_points"]
            )
    if coverage:
        run_info["Baseline devices (n)"] = str(coverage["baseline_devices"])
        run_info["Baseline device numbers"] = "; ".join(
            coverage["baseline_device_numbers"]
        )
        run_info["Comparison device in baseline"] = "; ".join(
            f"{device}: {'yes' if inside else 'no'}"
            for device, inside in coverage["comparison_device_in_baseline"].items()
        )
        run_info["FPS group"] = coverage["fps_group"]
        run_info["Minimum baseline devices"] = str(coverage["minimum_devices"])
    return run_info


def _write_run_info_csv(path, run_info):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("Field", "Value"))
        for field, value in run_info.items():
            writer.writerow((field, value))


def save_range_comparison_report(
    comparison,
    path,
    report_metadata,
    selection,
    *,
    parent=None,
    message_box=None,
):
    message_box = QMessageBox if message_box is None else message_box
    try:
        (
            report_sections,
            detailed_sections,
            severities,
            csv_rows,
            output_summaries,
        ) = build_range_comparison_report_data(comparison, selection)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        message_box.warning(
            parent,
            "Export report table",
            f"Could not score the exported ranges against the configured "
            f"reference distributions:\n{exc}",
        )
        return False
    if not any(section[1] for section in report_sections):
        message_box.information(
            parent,
            "Export report table",
            "The selected treatment profile has no numeric measurements "
            "available for its enabled range outputs.",
        )
        return False

    baseline_name = os.path.basename(
        os.path.dirname(selection["config_path"])
    ) or os.path.basename(selection["config_path"])
    compare_name = os.path.splitext(
        os.path.basename(selection["comparison_csv"])
    )[0]
    csv_path = os.path.splitext(path)[0] + ".csv"
    run_info_path = os.path.splitext(path)[0] + "_run_info.csv"
    client_path = os.path.splitext(path)[0] + "_CLIENT.docx"
    json_path = os.path.splitext(path)[0] + ".json"
    assessment = overall_verdict(
        summary["level"]["verdict"] for summary in output_summaries
    )
    comparison_df = comparison
    try:
        coverage = baseline_coverage(
            selection["config_path"],
            selection["treatment_profile"],
            _unique_column_values(comparison_df, "Device number").split("; "),
        )
    except (OSError, ValueError, KeyError) as exc:
        coverage = None
        coverage_reason = f"Coverage: unavailable ({exc})."
    else:
        coverage_reason = _coverage_reason(coverage)
    assessment_reasons = [
        _level_reason(summary) for summary in output_summaries
    ] + [coverage_reason]
    run_info = _range_comparison_run_info(
        report_metadata,
        selection,
        comparison_df,
        output_summaries,
        assessment,
        assessment_reasons,
        coverage,
    )
    client_description = (
        "Each level is judged by how many comparison values fall outside the "
        "selected acceptance range compared with the share expected for a "
        "member of the known-good population. Verdicts are statistical "
        "signals, not final pass/fail determinations."
    )
    try:
        save_range_reports(
            path,
            client_path,
            baseline_name,
            compare_name,
            report_metadata,
            assessment,
            output_summaries,
            csv_rows,
            coverage=coverage,
            run_info=run_info,
        )
        save_report_json(
            json_path,
            baseline_name,
            compare_name,
            None,
            report_metadata,
            assessment,
            assessment_reasons,
            client_description,
            detailed_sections,
            range_comparison=True,
            run_info=run_info,
        )
        _write_range_comparison_csv(csv_path, csv_rows)
        _write_run_info_csv(run_info_path, run_info)
    except (OSError, ValueError) as exc:
        message_box.warning(
            parent,
            "Export report table",
            f"Failed to save report:\n{exc}",
        )
        return False
    message_box.information(
        parent,
        "Export report table",
        f"Saved deviation assessment reports:\n{path}\n{client_path}\n"
        f"{csv_path}\n{run_info_path}\n{json_path}",
    )
    return True


def _save_range_export_report(
    window, path, report_metadata, selection, *, message_box=None
):
    return save_range_comparison_report(
        window._comparison_range_df,
        path,
        report_metadata,
        selection,
        parent=window,
        message_box=message_box,
    )


save_range_export_report = save_range_comparison_report


