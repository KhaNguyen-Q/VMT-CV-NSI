"""Statistical comparison helpers for comparator configurations.

Reporting: SD-distance severity — SONIK QA Vision Tool

Behaviour:
    Rates each measurement by its distance from the baseline: NORMAL,
    WARNING, REVIEW, FAIL CANDIDATE, or INCONCLUSIVE.
Implementation:
    compare_observed_value(config_path, treatment_profile, analysis,
    measurement, observed_value, ...) -> dict(severity, observed, lower,
    upper, deviation_sd, ...); _validated_comparison_settings (warning <
    review < failure); compare_range_export over enabled analyses;
    _variability_value (std ddof=1, variance, IQR, CV%).
Math:
    z = |x - mean| / sd
    z < 1 NORMAL ; z < 2 WARNING ; z <= 3 REVIEW ; z > 3 FAIL CANDIDATE
References:
    - Standard score: https://en.wikipedia.org/wiki/Standard_score
Notes:
    Scored values: Phase Summary rows (per vibration plus the All Vibrations
    aggregate) and per-cycle physical measurements. Cycle Start/End and the
    repeated phase Cycle Count are not scored per cycle; synthetic All
    Vibrations copies of cycle rows are not scored; variability groups with
    fewer than two values are skipped.
    Severity uses z only; p05/p95 (lower/upper) are returned for context.
    These are statistical-distance flags, not validated tolerances.
See: docs/SONIK QA Vision tool -codebase.md §12
"""

import csv
import math
import os

import pandas as pd

try:
    from analysis.comparator_config import get_profile_config
    from analysis.loader import NUMERIC_COLUMNS
    from analysis.loader import load_range_csvs
    from analysis.treatment_profiles import canonical_treatment_profile
except ModuleNotFoundError:
    from app.analysis.comparator_config import get_profile_config
    from app.analysis.loader import NUMERIC_COLUMNS
    from app.analysis.loader import load_range_csvs
    from app.analysis.treatment_profiles import canonical_treatment_profile


# Cycle Detail rows carry the phase total in "Cycle Count" and positional
# timestamps in "Cycle Start/End (s)". Those are reported as columns on each
# cycle row; only per-cycle physical measurements are scored. Cycle Count is
# scored once per phase from the Phase Summary rows.
CYCLE_DETAIL_SCORED_COLUMNS = tuple(
    column for column in NUMERIC_COLUMNS if column != "Cycle Count"
)
_SYNTHETIC_ALL_VIBRATIONS = "_synthetic_all_vibrations"
_MIN_VARIABILITY_VALUES = 2

RANGE_COLUMNS = {
    "p5_p95": ("range_p05_lower", "range_p95_upper"),
    "2sd": ("range_2sd_lower", "range_2sd_upper"),
    "3sd": ("range_3sd_lower", "range_3sd_upper"),
    "iqr": ("range_iqr_lower", "range_iqr_upper"),
}


def _variability_value(values, statistic):
    values = pd.to_numeric(values, errors="coerce").dropna()
    if statistic == "std":
        return float(values.std(ddof=1)) if len(values) > 1 else math.nan
    if statistic == "variance":
        return float(values.var(ddof=1)) if len(values) > 1 else math.nan
    if statistic == "iqr":
        return float(values.quantile(0.75) - values.quantile(0.25))
    if statistic == "cv_pct":
        std = float(values.std(ddof=1)) if len(values) > 1 else math.nan
        mean = float(values.mean()) if len(values) else math.nan
        return std / abs(mean) * 100 if math.isfinite(std) and mean != 0 else math.nan
    raise ValueError(f'Unsupported variability statistic "{statistic}".')


def detect_comparison_csv_format(path):
    """Return ``range_export`` for labeled exports, otherwise ``tracking``."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        fieldnames = csv.DictReader(handle).fieldnames or []
    range_signature = {
        "Treatment profile",
        "Phase",
        "Record Type",
    }
    return (
        "range_export"
        if range_signature.issubset(fieldnames)
        else "tracking"
    )


def available_comparison_profiles(path):
    """Read treatment profiles from a validated exported-range CSV."""
    if detect_comparison_csv_format(path) != "range_export":
        return []
    dataframe, _file_report = load_range_csvs([path])
    summary = dataframe[
        dataframe["Record Type"].astype(str).str.casefold() == "phase summary"
    ]
    return sorted(summary["Treatment profile"].dropna().unique().tolist())


def load_range_comparison_csv(path, treatment_profile):
    """Load exported range rows for one selected treatment profile."""
    if detect_comparison_csv_format(path) != "range_export":
        raise ValueError("Selected CSV is not an exported range CSV.")
    dataframe, _file_report = load_range_csvs([path])
    profile = canonical_treatment_profile(treatment_profile)
    selected = dataframe[
        dataframe["Treatment profile"].map(canonical_treatment_profile)
        == profile
    ].copy()
    if not selected["Record Type"].astype(str).str.casefold().eq(
        "phase summary"
    ).any():
        raise ValueError(
            f'The comparison CSV has no Phase Summary rows for treatment '
            f'profile "{profile}".'
        )
    return selected


def resolve_range_paths(config_path, profile_config):
    loaded = profile_config[0]
    profile = profile_config[1]
    baseline_ranges = profile.get("baseline_ranges", {})
    resolved = {}
    for analysis, relative_path in baseline_ranges.items():
        if not relative_path:
            continue
        path = os.path.normpath(
            os.path.join(loaded["directory"], str(relative_path).replace("/", os.sep))
        )
        if not os.path.isfile(path):
            raise ValueError(
                f'Baseline range file is missing for analysis "{analysis}":\n{path}'
            )
        resolved[analysis] = path
    return resolved


def get_range_row(config_path, treatment_profile, analysis, measurement, phase=None,
                  record_type="Phase Summary", vibration="All Vibrations",
                  range_selection_method=None, device_number=None, fps_group=None):
    """Return one baseline range row and its selected lower/upper bounds."""
    loaded, profile = get_profile_config(config_path, treatment_profile)
    if not profile.get("enabled_analyses", {}).get(analysis, False):
        raise ValueError(
            f'Analysis "{analysis}" is not enabled for treatment profile '
            f'"{treatment_profile}".'
        )

    ranges = resolve_range_paths(config_path, (loaded, profile))
    range_path = ranges.get(analysis)
    if range_path is None:
        raise ValueError(f'No range file is configured for analysis "{analysis}".')

    dataframe = pd.read_csv(range_path)
    required = {
        "Treatment profile",
        "Measurement",
        "Record Type",
        "Vibration",
    }
    missing = sorted(required.difference(dataframe.columns))
    if missing:
        raise ValueError(
            f"Range CSV is missing required columns: {', '.join(missing)}"
        )
    if analysis == "device_level" and "Device number" not in dataframe.columns:
        raise ValueError(
            'Device-level range CSV is missing required column "Device number".'
        )

    profile_key = treatment_profile.strip().casefold()
    matching = dataframe[
        dataframe["Treatment profile"].astype(str).str.strip().str.casefold()
        == profile_key
    ]
    matching = matching[
        matching["Measurement"].astype(str).str.strip() == measurement.strip()
    ]
    if phase is not None and "Phase" in matching.columns:
        matching = matching[
            matching["Phase"].astype(str).str.strip().str.casefold()
            == str(phase).strip().casefold()
        ]
    if device_number is not None and "Device number" in matching.columns:
        matching = matching[
            matching["Device number"].astype(str).str.strip().str.casefold()
            == str(device_number).strip().casefold()
        ]
    matching = matching[
        matching["Record Type"].astype(str).str.strip().str.casefold()
        == record_type.strip().casefold()
    ]
    matching = matching[
        matching["Vibration"].astype(str).str.strip().str.casefold()
        == vibration.strip().casefold()
    ]
    if "FPS Group" in matching.columns:
        selected_fps_group = fps_group or "All FPS"
        matching = matching[
            matching["FPS Group"].astype(str).str.strip().str.casefold()
            == selected_fps_group.strip().casefold()
        ]
    if matching.empty:
        raise ValueError(
            f"No baseline range found for {measurement}, {phase or 'all phases'}, "
            f"{record_type}, {vibration}."
        )
    if len(matching) > 1:
        raise ValueError(
            f"Multiple baseline range rows match {measurement} "
            f"for {phase or 'all phases'}."
        )

    row = matching.iloc[0]
    method = (
        range_selection_method
        or profile.get("range_selection_method")
        or "p5_p95"
    )
    method = method.strip().lower()
    if method not in RANGE_COLUMNS:
        raise ValueError(f'Unknown range-selection method "{method}".')
    lower_column, upper_column = RANGE_COLUMNS[method]
    for column in (lower_column, upper_column):
        if column not in dataframe.columns:
            raise ValueError(f'Range CSV is missing column "{column}".')
    lower = pd.to_numeric(pd.Series([row[lower_column]]), errors="coerce").iloc[0]
    upper = pd.to_numeric(pd.Series([row[upper_column]]), errors="coerce").iloc[0]
    lower = float(lower) if math.isfinite(float(lower)) else None
    upper = float(upper) if math.isfinite(float(upper)) else None

    return {
        "method": method,
        "lower": lower,
        "upper": upper,
        "range_csv": range_path,
        "row": row.to_dict(),
    }


def _validated_comparison_settings(config):
    settings = config.get("comparison_settings")
    if not isinstance(settings, dict):
        raise ValueError(
            "Comparator configuration is missing comparison_settings. "
            "Regenerate the baseline analysis with this application version."
        )
    if settings.get("decision_method") != "normalized_deviation":
        raise ValueError(
            "Unsupported comparator decision method; expected "
            '"normalized_deviation".'
        )
    normalized = {"decision_method": "normalized_deviation"}
    for name in ("warning_sd", "review_sd", "failure_sd"):
        try:
            threshold = float(settings[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f'Comparator setting "{name}" must be a positive number.'
            ) from exc
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError(
                f'Comparator setting "{name}" must be a positive number.'
            )
        normalized[name] = threshold
    if not (
        normalized["warning_sd"]
        < normalized["review_sd"]
        < normalized["failure_sd"]
    ):
        raise ValueError(
            "Comparator SD thresholds must be strictly increasing."
        )
    return normalized


def compare_observed_value(config_path, treatment_profile, analysis, measurement,
                           observed_value, phase=None, record_type="Phase Summary",
                           vibration="All Vibrations", range_selection_method=None,
                           device_number=None, fps_group=None):
    """Score one observed numeric value against its baseline distribution."""
    observed = pd.to_numeric(pd.Series([observed_value]), errors="coerce").iloc[0]
    loaded, _profile = get_profile_config(config_path, treatment_profile)
    settings = _validated_comparison_settings(loaded["config"])
    warning_sd = settings["warning_sd"]
    review_sd = settings["review_sd"]
    failure_sd = settings["failure_sd"]
    baseline = get_range_row(
        config_path,
        treatment_profile,
        analysis,
        measurement,
        phase=phase,
        record_type=record_type,
        vibration=vibration,
        range_selection_method=range_selection_method,
        device_number=device_number,
        fps_group=fps_group,
    )
    row = baseline["row"]
    if not math.isfinite(float(observed)):
        return {
            "severity": "INCONCLUSIVE",
            "observed": None,
            "lower": baseline["lower"],
            "upper": baseline["upper"],
            "deviation_sd": None,
            "method": baseline["method"],
            "range_csv": baseline["range_csv"],
            "baseline_statistics": row,
            "comparison_settings": settings,
        }
    observed = float(observed)
    mean = pd.to_numeric(
        pd.Series([row.get("mean")]), errors="coerce"
    ).iloc[0]
    std = pd.to_numeric(pd.Series([row.get("std")]), errors="coerce").iloc[0]
    if not math.isfinite(float(mean)) or not math.isfinite(float(std)):
        severity = "INCONCLUSIVE"
        deviation_sd = None
    elif std < 0:
        raise ValueError("Baseline standard deviation cannot be negative.")
    elif std == 0:
        severity = "NORMAL" if observed == float(mean) else "INCONCLUSIVE"
        deviation_sd = 0.0 if observed == float(mean) else None
    else:
        deviation_sd = abs(observed - float(mean)) / float(std)
        if deviation_sd < warning_sd:
            severity = "NORMAL"
        elif deviation_sd < review_sd:
            severity = "WARNING"
        elif deviation_sd <= failure_sd:
            severity = "REVIEW"
        else:
            severity = "FAIL CANDIDATE"
    return {
        "severity": severity,
        "observed": observed,
        "lower": baseline["lower"],
        "upper": baseline["upper"],
        "deviation_sd": deviation_sd,
        "method": baseline["method"],
        "range_csv": baseline["range_csv"],
        "baseline_statistics": row,
        "comparison_settings": settings,
    }


_ANALYSIS_LABELS = {
    "phase_population": "Phase-level",
    "device_level": "Device-level",
    "device_variability": "Device-variability",
}


def compare_range_export(
    config_path, treatment_profile, comparison, range_selection_method=None
):
    """Compare exported-range measurements against each enabled range output."""
    loaded, profile = get_profile_config(config_path, treatment_profile)
    _validated_comparison_settings(loaded["config"])
    profile_name = canonical_treatment_profile(treatment_profile)
    comparison = comparison[
        comparison["Treatment profile"].map(canonical_treatment_profile)
        == profile_name
    ].copy()
    if comparison.empty:
        raise ValueError(
            f'No comparison rows found for treatment profile "{profile_name}".'
        )

    comparison["Record Type"] = comparison["Record Type"].astype(str).str.strip()
    comparison["Phase"] = comparison["Phase"].astype(str).str.strip()
    comparison["Vibration"] = comparison["Vibration"].astype(str).str.strip()
    comparison["Device number"] = comparison["Device number"].astype(str).str.strip()
    existing_all_vibrations = comparison[
        comparison["Vibration"].str.casefold() == "all vibrations"
    ]
    vibration_rows = comparison[
        comparison["Vibration"].str.casefold() != "all vibrations"
    ]
    if vibration_rows.empty:
        comparison = existing_all_vibrations.copy()
        comparison[_SYNTHETIC_ALL_VIBRATIONS] = False
    else:
        # The "All Vibrations" copy feeds the aggregate groups (phase/device
        # means and variability across vibrations). For per-cycle scoring it
        # would only duplicate each cycle under another label, so those
        # copies are marked and skipped below.
        vibration_rows = vibration_rows.copy()
        vibration_rows[_SYNTHETIC_ALL_VIBRATIONS] = False
        all_vibrations = vibration_rows.copy()
        all_vibrations["Vibration"] = "All Vibrations"
        all_vibrations[_SYNTHETIC_ALL_VIBRATIONS] = True
        comparison = pd.concat(
            [vibration_rows, all_vibrations], ignore_index=True
        )

    report_sections = []
    for analysis, label in _ANALYSIS_LABELS.items():
        if not profile.get("enabled_analyses", {}).get(analysis, False):
            continue

        rows = []
        record_types = (
            comparison["Record Type"].dropna().drop_duplicates().tolist()
        )
        for record_type in record_types:
            record_rows = comparison[
                comparison["Record Type"].str.casefold()
                == record_type.casefold()
            ]
            measurements = (
                NUMERIC_COLUMNS
                if record_type.casefold() == "phase summary"
                else CYCLE_DETAIL_SCORED_COLUMNS
                if record_type.casefold() == "cycle detail"
                else ()
            )
            for measurement in measurements:
                if measurement not in record_rows:
                    continue
                values = pd.to_numeric(record_rows[measurement], errors="coerce")
                valid = record_rows.loc[values.notna()].copy()
                valid[measurement] = values[values.notna()].astype(float)
                if valid.empty:
                    continue

                if analysis == "device_variability":
                    grouped = valid.groupby(
                        ["Device number", "Phase", "Vibration"],
                        dropna=False,
                        sort=False,
                    )
                    aggregates = (
                        (
                            (keys[1], keys[2]),
                            _variability_value(group[measurement], statistic),
                            len(group),
                            keys[0],
                            [
                                _variability_value(
                                    group[measurement], statistic
                                )
                            ],
                            None,
                            f"{measurement} - {statistic_label}",
                        )
                        for keys, group in grouped
                        # SD, variance, IQR and CV% of a single value are
                        # undefined by construction; skip those groups.
                        if len(group) >= _MIN_VARIABILITY_VALUES
                        for statistic, statistic_label in (
                            ("std", "SD"),
                            ("variance", "Variance"),
                            ("iqr", "IQR"),
                            ("cv_pct", "CV%"),
                        )
                    )
                elif record_type.casefold() == "cycle detail" and analysis in (
                    "phase_population",
                    "device_level",
                ):
                    aggregates = (
                        (
                            (row["Phase"], row["Vibration"]),
                            float(row[measurement]),
                            1,
                            row["Device number"] if analysis == "device_level" else None,
                            [float(row[measurement])],
                            {
                                "number": row.get("Cycle #"),
                                "start": row.get("Cycle Start (s)"),
                                "end": row.get("Cycle End (s)"),
                                "device": row.get("Device number"),
                            },
                            measurement,
                        )
                        for _, row in valid[
                            ~valid[_SYNTHETIC_ALL_VIBRATIONS].astype(bool)
                        ].iterrows()
                    )
                elif analysis == "phase_population":
                    dimensions = ["Phase", "Vibration"]
                    grouped = valid.groupby(dimensions, dropna=False, sort=False)
                    aggregates = (
                        (
                            keys,
                            float(group[measurement].mean()),
                            len(group),
                            None,
                            group[measurement].to_numpy(dtype=float),
                            None,
                            measurement,
                        )
                        for keys, group in grouped
                    )
                elif analysis == "device_level":
                    dimensions = ["Device number", "Phase", "Vibration"]
                    grouped = valid.groupby(dimensions, dropna=False, sort=False)
                    aggregates = (
                        (
                            keys[1:],
                            float(group[measurement].mean()),
                            len(group),
                            keys[0],
                            group[measurement].to_numpy(dtype=float),
                            None,
                            measurement,
                        )
                        for keys, group in grouped
                    )
                for (
                    keys,
                    observed,
                    count,
                    device,
                    comparison_values,
                    cycle,
                    comparison_measurement,
                ) in aggregates:
                    phase, vibration = keys
                    try:
                        result = compare_observed_value(
                            loaded["path"],
                            profile_name,
                            analysis,
                            comparison_measurement,
                            observed,
                            phase=phase,
                            record_type=record_type,
                            vibration=vibration,
                            range_selection_method=range_selection_method,
                            device_number=device,
                        )
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        result = {
                            "severity": "INCONCLUSIVE",
                            "observed": observed,
                            "lower": None,
                            "upper": None,
                            "deviation_sd": None,
                            "error": str(exc),
                        }
                    rows.append(
                        {
                            "analysis": analysis,
                            "analysis_label": label,
                            "device": device,
                            "phase": phase,
                            "vibration": vibration,
                            "record_type": record_type,
                            "measurement": comparison_measurement,
                            "comparison_measurement": comparison_measurement,
                            "count": count,
                            "comparison_values": comparison_values,
                            "cycle": cycle,
                            **result,
                        }
                    )

        if rows:
            report_sections.append((label, rows))

    if not report_sections:
        raise ValueError(
            "The selected profile has no enabled range outputs with "
            "comparable numeric measurements."
        )
    return report_sections
