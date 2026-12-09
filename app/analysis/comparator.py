"""Statistical comparison helpers for comparator configurations.

Reporting: SD-distance severity — SONIK QA Vision Tool

Behaviour:
    Scores each comparison value against the baseline population of the same
    level (pooled cycles / vibration summaries, device means, within-device
    spreads), marks it inside/outside the selected acceptance range and gives
    it a z severity: NORMAL, WARNING, REVIEW, FAIL CANDIDATE, INCONCLUSIVE.
    Each level is then rolled up by its outside-range rate.
Implementation:
    compare_observed_value (single value, tracking report);
    compare_range_export -> [(level label, rows)]; summarize_level (outside
    rate vs EXPECTED_OUTSIDE_RATE, one-sided (beta-)binomial test);
    estimate_level_clustering (ICC of the outside indicator over baseline
    devices from Input_files/master_dataset.csv); overall_verdict;
    baseline_coverage.
Math:
    z = |x - mean| / s   (s = sample SD, ddof=1)
    z < 1 NORMAL ; z < 2 WARNING ; z <= 3 REVIEW ; z > 3 FAIL CANDIDATE
    level: p = P(X >= k), X ~ BetaBinomial(N, p0, ICC) (Binomial if ICC=0)
    p < 0.05 REVIEW ; p < 0.001 FAIL CANDIDATE
References:
    - Standard score: https://en.wikipedia.org/wiki/Standard_score
    - Beta-binomial: https://en.wikipedia.org/wiki/Beta-binomial_distribution
Notes:
    Cycle Start/End are not scored; Cycle Count is scored once per vibration
    (Phase Summary). Device-level and device-variability need at least
    MIN_POPULATION_DEVICES baseline devices. Verdicts are statistical
    signals, not validated tolerances.
See: docs/SONIK QA Vision tool -codebase.md §12
"""

import csv
import math
import os

import pandas as pd
from scipy.stats import betabinom, binom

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
    if method == "1sd":
        lower, upper = acceptance_bounds(row.to_dict(), method)
        return {
            "method": method,
            "lower": lower,
            "upper": upper,
            "range_csv": range_path,
            "row": row.to_dict(),
        }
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

# --- Level-matched scoring -------------------------------------------------
# Each comparison value is compared with the baseline population of the same
# kind of value (per treatment profile and phase, "All FPS" cohort):
#   Phase-level        each cycle value      vs pooled cycle values;
#                      each vibration summary vs pooled vibration summaries
#                      (all vibrations from all devices).
#   Device-level       the device mean over its vibrations vs the population
#                      of device means.
#   Device-variability the device's spread over its vibrations (SD, CV%, IQR,
#                      range) vs the population of those spreads.
# Population SDs are sample SDs (ddof=1). Device-variability range rows are
# written by the runner with population SD (ddof=0); they are converted here.

MIN_POPULATION_DEVICES = 5
"""Minimum number of baseline devices for device-level/variability scoring."""
MIN_POPULATION_VALUES = 5
"""Minimum number of pooled baseline values for phase-level scoring."""

EXPECTED_OUTSIDE_RATE = {
    "p5_p95": 0.10,
    "1sd": 0.3173,
    "2sd": 0.0455,
    "3sd": 0.0027,
    "iqr": 0.0070,
}
"""Share of a population expected outside each acceptance range.

p5_p95 is exact by construction; the SD and IQR-fence rates assume a normal
distribution (two-sided tails of 1, 2 and 3 SD; Tukey fences ~0.70%).
"""
RANGE_METHOD_LABELS = {
    "p5_p95": "P05-P95",
    "1sd": "mean +/- 1 SD",
    "2sd": "mean +/- 2 SD",
    "3sd": "mean +/- 3 SD",
    "iqr": "IQR fences",
}
REVIEW_P_VALUE = 0.05
"""One-sided binomial p-value below which a level is REVIEW."""
FAIL_P_VALUE = 0.001
"""One-sided binomial p-value below which a level is FAIL CANDIDATE."""
MAX_INCONCLUSIVE_SHARE = 0.5
"""A level with more than this share of INCONCLUSIVE points is INCONCLUSIVE."""
LIST_OUT_OF_RANGE_MAX_POINTS = 60
"""Levels with at most this many scored points list each out-of-range point."""

MAX_CLUSTER_ICC = 0.95
"""Cap on the estimated within-device correlation (keeps beta-binomial finite)."""

LEVEL_VERDICT_ORDER = ("NORMAL", "REVIEW", "INCONCLUSIVE", "FAIL CANDIDATE")
"""Overall result = worst level verdict in this order (INCONCLUSIVE outranks
REVIEW, matching the tracking-report convention)."""

DEVICE_VARIABILITY_STATISTICS = (
    ("std", "SD"),
    ("cv_pct", "CV%"),
    ("iqr", "IQR"),
    ("range", "Range"),
)
_DEVICE_VARIABILITY_BASELINE_DDOF = 0
_ALL = "all vibrations"
_ALL_FPS = "all fps"


def _key(*parts):
    return tuple(str(part).strip().casefold() for part in parts)


def _plural(count, noun):
    return f"{count} {noun[:-1] if count == 1 and noun.endswith('s') else noun}"


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _spread_value(values, statistic):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if len(values) < _MIN_VARIABILITY_VALUES:
        return math.nan
    if statistic == "range":
        return float(values.max() - values.min())
    return _variability_value(values, statistic)


def _range_method(method):
    method = (method or "p5_p95").strip().lower()
    if method not in EXPECTED_OUTSIDE_RATE:
        raise ValueError(f'Unknown range-selection method "{method}".')
    return method


def acceptance_bounds(statistics, method):
    """Lower/upper acceptance bounds for one reference population."""
    method = _range_method(method)
    if method == "p5_p95":
        return _number(statistics.get("p05")), _number(statistics.get("p95"))
    if method == "iqr":
        q25 = _number(statistics.get("q25"))
        q75 = _number(statistics.get("q75"))
        if q25 is None or q75 is None:
            return None, None
        iqr = q75 - q25
        return q25 - 1.5 * iqr, q75 + 1.5 * iqr
    mean = _number(statistics.get("mean"))
    std = _number(statistics.get("std"))
    if mean is None or std is None:
        return None, None
    factor = {"1sd": 1.0, "2sd": 2.0, "3sd": 3.0}[method]
    return mean - factor * std, mean + factor * std


class _ReferenceTables:
    """The three baseline range tables, read once per comparison."""

    def __init__(self, config_path, treatment_profile):
        loaded, profile = get_profile_config(config_path, treatment_profile)
        self.loaded = loaded
        self.profile = profile
        self.paths = resolve_range_paths(config_path, (loaded, profile))
        canonical = canonical_treatment_profile(treatment_profile)
        self.rows = {}
        self.devices = set()
        for analysis, path in self.paths.items():
            dataframe = pd.read_csv(path, dtype={"Device number": str})
            dataframe = dataframe[
                dataframe["Treatment profile"].astype(str).map(
                    canonical_treatment_profile
                )
                == canonical
            ]
            if "FPS Group" in dataframe.columns:
                dataframe = dataframe[
                    dataframe["FPS Group"].astype(str).str.strip().str.casefold()
                    == _ALL_FPS
                ]
            table = {}
            for row in dataframe.to_dict("records"):
                table[
                    _key(
                        row.get("Record Type"),
                        row.get("Phase"),
                        row.get("Vibration"),
                        row.get("Measurement"),
                    )
                ] = row
            self.rows[analysis] = table
            if analysis == "device_level" and "Device number" in dataframe:
                self.devices.update(
                    dataframe["Device number"].dropna().astype(str).str.strip()
                )

    def get(self, analysis, record_type, phase, vibration, measurement):
        return self.rows.get(analysis, {}).get(
            _key(record_type, phase, vibration, measurement)
        )


def _sample_statistics(row, population_ddof=1):
    """Copy a range row with its SD expressed as a sample SD (ddof=1)."""
    statistics = dict(row)
    n = _number(row.get("n"))
    std = _number(row.get("std"))
    if population_ddof == 0 and std is not None and n is not None:
        statistics["std"] = std * math.sqrt(n / (n - 1)) if n > 1 else math.nan
    return statistics


def _phase_measurement_enabled(profile, analysis, phase, measurement):
    """Return whether a phase/measurement pair participates in comparison."""
    inclusions = profile.get("enabled_phase_measurements")
    if not isinstance(inclusions, dict):
        return True
    by_analysis = inclusions.get(analysis)
    if not isinstance(by_analysis, dict):
        return True
    phase_name = str(phase).strip().casefold()
    phase_settings = next(
        (
            settings
            for name, settings in by_analysis.items()
            if str(name).strip().casefold() == phase_name
        ),
        None,
    )
    if not isinstance(phase_settings, dict):
        return True
    enabled = phase_settings.get(measurement, True)
    return enabled is not False and not (
        isinstance(enabled, str) and enabled.strip().casefold() == "false"
    )


def _score_point(observed, statistics, method, settings, minimum_n, unit_label):
    """Score one observed value against one reference population."""
    result = {
        "observed": _number(observed),
        "lower": None,
        "upper": None,
        "deviation_sd": None,
        "inside_range": None,
        "severity": "INCONCLUSIVE",
        "note": "",
    }
    if statistics is None:
        result["note"] = "No matching baseline population."
        return result
    n = _number(statistics.get("n")) or 0
    lower, upper = acceptance_bounds(statistics, method)
    result["lower"], result["upper"] = lower, upper
    if result["observed"] is None:
        result["note"] = "Observed value unavailable."
        return result
    if n < minimum_n:
        result["note"] = (
            f"Baseline has {_plural(int(n), unit_label)} (< {minimum_n} required)."
        )
        return result
    mean = _number(statistics.get("mean"))
    std = _number(statistics.get("std"))
    if mean is None or std is None or lower is None or upper is None:
        result["note"] = "Reference mean, SD or range unavailable."
        return result
    observed = result["observed"]
    if std == 0:
        if observed != mean:
            result["note"] = (
                "Reference SD is 0 and the observed value differs from the mean."
            )
            return result
        result.update(deviation_sd=0.0, severity="NORMAL", inside_range=True)
        return result
    deviation = abs(observed - mean) / std
    result["deviation_sd"] = deviation
    result["severity"] = (
        "NORMAL"
        if deviation < settings["warning_sd"]
        else "WARNING"
        if deviation < settings["review_sd"]
        else "REVIEW"
        if deviation <= settings["failure_sd"]
        else "FAIL CANDIDATE"
    )
    result["inside_range"] = bool(lower <= observed <= upper)
    return result


def _result_row(analysis, device, phase, vibration, record_type, measurement,
                count, values, cycle, statistics, scored, method, settings,
                range_csv):
    return {
        "analysis": analysis,
        "analysis_label": _ANALYSIS_LABELS[analysis],
        "device": device,
        "phase": phase,
        "vibration": vibration,
        "record_type": record_type,
        "measurement": measurement,
        "comparison_measurement": measurement,
        "count": count,
        "comparison_values": list(values),
        "cycle": cycle,
        "method": method,
        "range_csv": range_csv,
        "baseline_statistics": statistics or {},
        "comparison_settings": settings,
        "error": scored["note"] if scored["severity"] == "INCONCLUSIVE" else "",
        **scored,
    }


def compare_range_export(
    config_path, treatment_profile, comparison, range_selection_method=None
):
    """Score exported-range rows against level-matched baseline populations.

    Returns ``[(label, rows), ...]`` for Phase-level, Device-level and
    Device-variability. Each row carries the observed value, reference
    statistics (sample SD), the selected acceptance range, ``inside_range``,
    ``deviation_sd`` and a z-banded ``severity``.
    """
    tables = _ReferenceTables(config_path, treatment_profile)
    method = _range_method(
        range_selection_method or tables.profile.get("range_selection_method")
    )
    profile_name = canonical_treatment_profile(treatment_profile)
    comparison = comparison[
        comparison["Treatment profile"].map(canonical_treatment_profile)
        == profile_name
    ].copy()
    if comparison.empty:
        raise ValueError(
            f'No comparison rows found for treatment profile "{profile_name}".'
        )
    sections = _score_comparison(tables, comparison, method)
    if not sections:
        raise ValueError(
            "The selected profile has no enabled range outputs with "
            "comparable numeric measurements."
        )
    return sections


def _score_comparison(tables, comparison, method):
    profile = tables.profile
    settings = _validated_comparison_settings(tables.loaded["config"])
    comparison = comparison.copy()
    for column in ("Record Type", "Phase", "Vibration", "Device number"):
        comparison[column] = comparison[column].astype(str).str.strip()
    per_vibration = comparison[comparison["Vibration"].str.casefold() != _ALL]
    if per_vibration.empty:
        per_vibration = comparison
    summaries = per_vibration[
        per_vibration["Record Type"].str.casefold() == "phase summary"
    ]
    cycles = per_vibration[
        per_vibration["Record Type"].str.casefold() == "cycle detail"
    ]
    enabled = profile.get("enabled_analyses", {})
    sections = []

    if enabled.get("phase_population", False):
        rows = []
        range_csv = tables.paths.get("phase_population", "")
        for records, kind, measurements in (
            (summaries, "Phase Summary", NUMERIC_COLUMNS),
            (cycles, "Cycle Detail", CYCLE_DETAIL_SCORED_COLUMNS),
        ):
            for record in records.to_dict("records"):
                for measurement in measurements:
                    if not _phase_measurement_enabled(
                        profile, "phase_population", record["Phase"], measurement
                    ):
                        continue
                    observed = _number(record.get(measurement))
                    if observed is None:
                        continue
                    reference = tables.get(
                        "phase_population", kind, record["Phase"], _ALL,
                        measurement,
                    )
                    statistics = (
                        None if reference is None else _sample_statistics(reference)
                    )
                    scored = _score_point(
                        observed, statistics, method, settings,
                        MIN_POPULATION_VALUES, "values",
                    )
                    cycle = (
                        {
                            "number": record.get("Cycle #"),
                            "start": record.get("Cycle Start (s)"),
                            "end": record.get("Cycle End (s)"),
                            "device": record.get("Device number"),
                        }
                        if kind == "Cycle Detail"
                        else None
                    )
                    rows.append(
                        _result_row(
                            "phase_population", record.get("Device number"),
                            record["Phase"], record["Vibration"], kind,
                            measurement, 1, [observed], cycle, statistics,
                            scored, method, settings, range_csv,
                        )
                    )
        if rows:
            sections.append((_ANALYSIS_LABELS["phase_population"], rows))

    population_available = enabled.get("device_variability", False)
    range_csv = tables.paths.get("device_variability", "")
    if enabled.get("device_level", False) or population_available:
        rows = []
        for (device, phase), group in summaries.groupby(
            ["Device number", "Phase"], sort=False
        ):
            for measurement in NUMERIC_COLUMNS:
                if not _phase_measurement_enabled(
                    profile, "device_level", phase, measurement
                ):
                    continue
                values = pd.to_numeric(group[measurement], errors="coerce").dropna()
                if values.empty:
                    continue
                reference = tables.get(
                    "device_variability", "Phase Summary", phase, _ALL,
                    measurement,
                )
                statistics = (
                    None
                    if reference is None
                    else _sample_statistics(
                        reference, _DEVICE_VARIABILITY_BASELINE_DDOF
                    )
                )
                scored = _score_point(
                    float(values.mean()), statistics, method, settings,
                    MIN_POPULATION_DEVICES, "devices",
                )
                rows.append(
                    _result_row(
                        "device_level", device, phase, "All Vibrations",
                        "Phase Summary", measurement, len(values),
                        values.tolist(), None, statistics, scored, method,
                        settings, range_csv,
                    )
                )
        if rows:
            sections.append((_ANALYSIS_LABELS["device_level"], rows))

    if population_available:
        rows = []
        for (device, phase), group in summaries.groupby(
            ["Device number", "Phase"], sort=False
        ):
            for measurement in NUMERIC_COLUMNS:
                values = pd.to_numeric(group[measurement], errors="coerce").dropna()
                if len(values) < _MIN_VARIABILITY_VALUES:
                    continue
                for statistic, label in DEVICE_VARIABILITY_STATISTICS:
                    name = f"{measurement} - {label}"
                    if not _phase_measurement_enabled(
                        profile, "device_variability", phase, name
                    ):
                        continue
                    reference = tables.get(
                        "device_variability", "Phase Summary", phase, _ALL, name
                    )
                    if reference is None and statistic == "range":
                        # Baselines built before the Range statistic existed.
                        continue
                    statistics = (
                        None
                        if reference is None
                        else _sample_statistics(
                            reference, _DEVICE_VARIABILITY_BASELINE_DDOF
                        )
                    )
                    observed = _spread_value(values, statistic)
                    scored = _score_point(
                        observed, statistics, method, settings,
                        MIN_POPULATION_DEVICES, "devices",
                    )
                    rows.append(
                        _result_row(
                            "device_variability", device, phase,
                            "All Vibrations", "Phase Summary", name,
                            len(values), values.tolist(), None, statistics,
                            scored, method, settings, range_csv,
                        )
                    )
        if rows:
            sections.append((_ANALYSIS_LABELS["device_variability"], rows))

    return sections


def _master_dataset_path(config_path):
    base = os.path.dirname(os.path.abspath(config_path))
    for candidate in (
        os.path.join(base, "Input_files", "master_dataset.csv"),
        os.path.join(base, "master_dataset.csv"),
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def _cluster_icc(counts):
    """ANOVA intraclass correlation of a binary outcome over clusters.

    ``counts`` is a list of (outside, scored) per baseline device. Returns a
    value in [0, 1); 0 when the outcome never/always occurs.
    """
    counts = [(k, m) for k, m in counts if m > 0]
    clusters = len(counts)
    total = sum(m for _k, m in counts)
    if clusters < 2 or total <= clusters:
        return 0.0
    pooled = sum(k for k, _m in counts) / total
    if pooled in (0.0, 1.0):
        return 0.0
    between = sum(m * (k / m - pooled) ** 2 for k, m in counts) / (clusters - 1)
    within = sum(k * (1 - k / m) for k, m in counts) / (total - clusters)
    m0 = (total - sum(m * m for _k, m in counts) / total) / (clusters - 1)
    denominator = between + (m0 - 1) * within
    if denominator <= 0:
        return 0.0
    return float(min(max((between - within) / denominator, 0.0), MAX_CLUSTER_ICC))


def estimate_level_clustering(config_path, treatment_profile,
                              range_selection_method):
    """How strongly out-of-range points cluster within a baseline device.

    Each baseline device in ``Input_files/master_dataset.csv`` is scored with
    the same level-matched procedure. The ANOVA intraclass correlation of the
    outside-range indicator across devices is returned per level, so the
    roll-up can treat points from one device as correlated (beta-binomial)
    rather than independent (binomial).
    """
    method = _range_method(range_selection_method)
    tables = _ReferenceTables(config_path, treatment_profile)
    path = _master_dataset_path(config_path)
    if path is None:
        return {}
    master = pd.read_csv(path, dtype={"Device number": str})
    canonical = canonical_treatment_profile(treatment_profile)
    master = master[
        master["Treatment profile"].astype(str).map(canonical_treatment_profile)
        == canonical
    ]
    counts = {}
    for _device, rows in master.groupby("Device number", sort=True):
        for label, results in _score_comparison(tables, rows, method):
            scored = [r for r in results if r.get("inside_range") is not None]
            counts.setdefault(label, []).append(
                (sum(not r["inside_range"] for r in scored), len(scored))
            )
    return {
        label: {
            "icc": _cluster_icc(level_counts),
            "devices": len(level_counts),
            "baseline_outside_rate": (
                sum(k for k, _m in level_counts)
                / max(sum(m for _k, m in level_counts), 1)
            ),
        }
        for label, level_counts in counts.items()
    }


def summarize_level(results, range_selection_method, clustering=None):
    """Roll one analysis level up by its out-of-range rate.

    Points inside/outside the selected acceptance range are counted; the
    observed outside-rate is tested against the method's expected rate with a
    one-sided binomial test. p < FAIL_P_VALUE gives FAIL CANDIDATE,
    p < REVIEW_P_VALUE gives REVIEW, otherwise NORMAL. More than
    MAX_INCONCLUSIVE_SHARE INCONCLUSIVE points (or none scored) gives
    INCONCLUSIVE.

    Points from one device are not independent (its cycles share the device
    offset, and Amplitude/Peak-to-Peak/High/Low Peak move together). When
    ``clustering`` (from estimate_level_clustering) is given, the test is a
    beta-binomial with the baseline's intraclass correlation, i.e. the
    binomial widened by the between-device spread seen in the baseline
    itself. With fewer than MIN_POPULATION_DEVICES baseline devices that
    correlation cannot be estimated and the level is INCONCLUSIVE.
    """
    method = _range_method(range_selection_method)
    expected = EXPECTED_OUTSIDE_RATE[method]
    results = list(results)
    total = len(results)
    scored = [result for result in results if result.get("inside_range") is not None]
    inconclusive = [
        result for result in results if result.get("severity") == "INCONCLUSIVE"
    ]
    outside = [result for result in scored if not result["inside_range"]]
    n_scored = len(scored)
    icc = 0.0
    reasons = sorted(
        {result.get("note") for result in inconclusive if result.get("note")}
    )
    too_few_devices = False
    if clustering is not None:
        icc = float(clustering.get("icc") or 0.0)
        devices = int(clustering.get("devices") or 0)
        if devices < MIN_POPULATION_DEVICES:
            too_few_devices = True
            reason = (
                f"Baseline has {_plural(devices, 'devices')} "
                f"(< {MIN_POPULATION_DEVICES} required)."
            )
            if reason not in reasons:
                reasons.append(
                    reason[:-2] + " to estimate between-device clustering)."
                )
    p_value = _outside_p_value(len(outside), n_scored, expected, icc)
    if (
        not total
        or not n_scored
        or too_few_devices
        or len(inconclusive) / total > MAX_INCONCLUSIVE_SHARE
    ):
        verdict = "INCONCLUSIVE"
    elif p_value < FAIL_P_VALUE:
        verdict = "FAIL CANDIDATE"
    elif p_value < REVIEW_P_VALUE:
        verdict = "REVIEW"
    else:
        verdict = "NORMAL"
    out_of_range_points = []
    if 0 < n_scored <= LIST_OUT_OF_RANGE_MAX_POINTS:
        for result in outside:
            context = " / ".join(
                str(part)
                for part in (
                    result.get("phase"),
                    result.get("vibration"),
                    result.get("comparison_measurement"),
                )
                if part
            )
            out_of_range_points.append(
                f"{context}: {result['observed']:.4g} outside "
                f"[{result['lower']:.4g}, {result['upper']:.4g}]"
            )
    return {
        "verdict": verdict,
        "method": method,
        "checked": total,
        "scored": n_scored,
        "outside": len(outside),
        "outside_rate": len(outside) / n_scored if n_scored else None,
        "expected_rate": expected,
        "p_value": p_value,
        "cluster_icc": icc,
        "test": "beta-binomial" if icc > 0 else "binomial",
        "inconclusive": len(inconclusive),
        "inconclusive_reasons": reasons,
        "out_of_range_points": out_of_range_points,
    }


def _outside_p_value(outside, scored, expected, icc=0.0):
    """One-sided P(X >= outside) for X ~ (beta-)binomial(scored, expected)."""
    if not scored:
        return None
    if icc <= 0:
        return float(binom.sf(outside - 1, scored, expected))
    concentration = 1.0 / icc - 1.0
    return float(
        betabinom.sf(
            outside - 1,
            scored,
            expected * concentration,
            (1.0 - expected) * concentration,
        )
    )


def overall_verdict(level_verdicts):
    """Worst level verdict (LEVEL_VERDICT_ORDER); INCONCLUSIVE if none."""
    verdicts = [verdict for verdict in level_verdicts if verdict in LEVEL_VERDICT_ORDER]
    if not verdicts:
        return "INCONCLUSIVE"
    return max(verdicts, key=LEVEL_VERDICT_ORDER.index)


def baseline_coverage(config_path, treatment_profile, comparison_devices=()):
    """Baseline size and whether the comparison device(s) are members."""
    tables = _ReferenceTables(config_path, treatment_profile)
    devices = sorted(tables.devices)
    comparison_devices = sorted(
        {str(device).strip() for device in comparison_devices if str(device).strip()}
    )
    return {
        "baseline_devices": len(devices),
        "baseline_device_numbers": devices,
        "comparison_devices": comparison_devices,
        "comparison_device_in_baseline": {
            device: device in tables.devices for device in comparison_devices
        },
        "fps_group": "All FPS",
        "minimum_devices": MIN_POPULATION_DEVICES,
    }
