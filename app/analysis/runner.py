"""Run statistical analyses and save their tables and visualizations.

Population statistics: analysis runner — SONIK QA Vision Tool

Behaviour:
    Runs the three analyses (phase, device, device-variability) and writes
    statistics, ranges, plots and comparator_config.json.
Implementation:
    run_all_analyses(master_df, output_dir) -> Statisticsoutput/,
    Rangesoutput/, Input_files/, visualization/.
    Phase Analysis: group (Treatment profile, Phase) [+ Vibration].
    Device-Level: group (Treatment profile, Device number, Phase).
    Device-Variability: summarize_values(device means, population=True) plus
    each device's SD/Variance/IQR/CV%/Range -> every device weighted equally.
    Cycle-detail timestamps are rebased to the first Phase 1 cycle per source
    file, device, and treatment profile.
    Ends with comparator_config.generate_comparator_config.
References:
    - pandas DataFrame.groupby: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html
See: docs/SONIK QA Vision tool -codebase.md §11
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from analysis.comparator_config import generate_comparator_config
from analysis.loader import CYCLE_DETAIL_NUMERIC_COLUMNS, NUMERIC_COLUMNS
from analysis.plots import (
    ALL_FPS,
    FPS_GROUP_COLUMN,
    save_device_level_cv_plots,
    save_device_mean_plots,
    save_device_variability_cv_plots,
    save_group_dotplots,
)
from analysis.statistics import (
    save_ranges,
    save_statistics,
    summarize_groups,
    summarize_values,
)


PHASE_ANALYSIS = "Phase Analysis"
DEVICE_ANALYSIS = "Device-Level Analysis"
VARIABILITY_ANALYSIS = "Device-Variability Analysis"
ANALYSES = (PHASE_ANALYSIS, DEVICE_ANALYSIS, VARIABILITY_ANALYSIS)
ALL_VIBRATIONS = "All Vibrations"
FPS_LOW_GROUP = "<=200 FPS"
FPS_HIGH_GROUP = ">200 FPS"
UNKNOWN_FPS = "Unknown FPS"
STATISTICS_DIRECTORY = "Statisticsoutput"
RANGES_DIRECTORY = "Rangesoutput"
INPUT_DIRECTORY = "Input_files"
VISUALIZATION_DIRECTORY = "visualization"


def _rebase_cycle_timestamps(data):
    """Make each recording's first Phase 1 cycle start time zero."""
    detail_mask = (
        data["Record Type"].astype(str).str.strip().str.casefold()
        == "cycle detail"
    )
    if not detail_mask.any():
        return data

    phase1_mask = (
        data["Phase"].astype(str).str.strip().str.casefold() == "phase 1"
    )
    group_columns = ["Treatment profile", "Device number"]
    if "Source File" in data.columns:
        group_columns.append("Source File")

    phase1_cycles = data.loc[detail_mask & phase1_mask]
    anchors = phase1_cycles.groupby(
        group_columns, dropna=False, sort=False
    )["Cycle Start (s)"].min()

    for keys, cycles in data.loc[detail_mask].groupby(
        group_columns, dropna=False, sort=False
    ):
        anchor = anchors.get(keys)
        if anchor is None or pd.isna(anchor):
            raise ValueError(
                "Cannot rebase cycle timestamps: a recording with cycle "
                "details has no valid Phase 1 cycle start."
            )
        for column in ("Cycle Start (s)", "Cycle End (s)"):
            data.loc[cycles.index, column] = (
                data.loc[cycles.index, column] - anchor
            )

    return data


def _analysis_rows(master_df):
    data = master_df.copy()
    if "Record Type" not in data:
        data["Record Type"] = "Phase Summary"
    if "Vibration" not in data:
        data["Vibration"] = ALL_VIBRATIONS
    if "FPS" not in data:
        data["FPS"] = ""
    if not data["Record Type"].astype(str).str.casefold().eq("phase summary").any():
        raise ValueError("The master dataset contains no Phase Summary rows.")
    fps_values = pd.to_numeric(
        data["FPS"]
        .astype(str)
        .str.strip()
        .str.replace(r"\s*fps\s*$", "", case=False, regex=True),
        errors="coerce",
    )
    valid_fps = fps_values.notna() & fps_values.gt(0) & np.isfinite(fps_values)
    data[FPS_GROUP_COLUMN] = ALL_FPS
    if valid_fps.any():
        data.loc[~valid_fps, FPS_GROUP_COLUMN] = UNKNOWN_FPS
        data.loc[valid_fps & fps_values.le(200), FPS_GROUP_COLUMN] = FPS_LOW_GROUP
        data.loc[valid_fps & fps_values.gt(200), FPS_GROUP_COLUMN] = FPS_HIGH_GROUP
    for column in dict.fromkeys((*NUMERIC_COLUMNS, *CYCLE_DETAIL_NUMERIC_COLUMNS)):
        if column not in data:
            data[column] = float("nan")
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return _rebase_cycle_timestamps(data)


def _summary_rows(data):
    return data[
        data["Record Type"].astype(str).str.casefold() == "phase summary"
    ].copy()


def _summarize_records_by_vibration(data, group_columns):
    outputs = []
    for record_type in ("Phase Summary", "Cycle Detail"):
        records = data[
            data["Record Type"].astype(str).str.casefold()
            == record_type.casefold()
        ]
        if records.empty:
            continue

        measurements = (
            NUMERIC_COLUMNS
            if record_type == "Phase Summary"
            else CYCLE_DETAIL_NUMERIC_COLUMNS
        )
        groupings = [
            (group_columns, ALL_VIBRATIONS),
            ((*group_columns, "Vibration"), None),
        ]
        if records[FPS_GROUP_COLUMN].ne(ALL_FPS).any():
            groupings.extend(
                [
                    ((*group_columns, FPS_GROUP_COLUMN), ALL_VIBRATIONS),
                    (
                        (*group_columns, "Vibration", FPS_GROUP_COLUMN),
                        None,
                    ),
                ]
            )
        for dimensions, vibration in groupings:
            summary = summarize_groups(
                records, dimensions, measurement_columns=measurements
            )
            if vibration is not None:
                summary["Vibration"] = vibration
            if FPS_GROUP_COLUMN not in summary:
                summary[FPS_GROUP_COLUMN] = ALL_FPS
            summary["Record Type"] = record_type
            outputs.append(summary)

    return pd.concat(outputs, ignore_index=True)


_FPS_COMPARISON_COLUMNS = (
    "Analysis",
    "Treatment profile",
    "Phase",
    "Record Type",
    "Vibration",
    "Measurement",
    "FPS group A",
    "FPS group B",
    "n A",
    "n B",
    "median A",
    "median B",
    "median difference (B - A)",
    "test",
    "test statistic",
    "p-value",
    "status",
)


def _fps_comparisons(observations, grouping_columns, analysis):
    rows = []
    comparison_columns = [
        column for column in grouping_columns if column in observations.columns
    ]
    if observations.empty or FPS_GROUP_COLUMN not in observations:
        return pd.DataFrame(columns=_FPS_COMPARISON_COLUMNS)

    for keys, group in observations.groupby(
        [*comparison_columns, "Measurement"],
        dropna=False,
        sort=True,
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)
        identity = dict(zip((*comparison_columns, "Measurement"), keys))
        low_values = pd.to_numeric(
            group.loc[group[FPS_GROUP_COLUMN] == FPS_LOW_GROUP, "Value"],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        high_values = pd.to_numeric(
            group.loc[group[FPS_GROUP_COLUMN] == FPS_HIGH_GROUP, "Value"],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        if not len(low_values) or not len(high_values):
            continue

        row = {
            "Analysis": analysis,
            **identity,
            "FPS group A": FPS_LOW_GROUP,
            "FPS group B": FPS_HIGH_GROUP,
            "n A": len(low_values),
            "n B": len(high_values),
            "median A": float(pd.Series(low_values).median()),
            "median B": float(pd.Series(high_values).median()),
            "median difference (B - A)": float(
                pd.Series(high_values).median()
                - pd.Series(low_values).median()
            ),
            "test": "Mann-Whitney U",
            "test statistic": float("nan"),
            "p-value": float("nan"),
            "status": "Insufficient sample size",
        }
        if len(low_values) >= 2 and len(high_values) >= 2:
            result = mannwhitneyu(
                low_values, high_values, alternative="two-sided", method="auto"
            )
            row["test statistic"] = float(result.statistic)
            row["p-value"] = float(result.pvalue)
            row["status"] = "Test completed"
        rows.append(row)
    return pd.DataFrame(rows, columns=_FPS_COMPARISON_COLUMNS)


def _phase_fps_observations(data):
    observation_frames = []
    for record_type, measurements in (
        ("Phase Summary", NUMERIC_COLUMNS),
        ("Cycle Detail", CYCLE_DETAIL_NUMERIC_COLUMNS),
    ):
        records = data[
            data["Record Type"].astype(str).str.casefold()
            == record_type.casefold()
        ]
        if records.empty:
            continue
        vibration_groups = [records]
        all_vibrations = records.copy()
        all_vibrations["Vibration"] = ALL_VIBRATIONS
        vibration_groups.append(all_vibrations)
        for vibration_records in vibration_groups:
            observation_frames.append(
                vibration_records.melt(
                    id_vars=[
                        "Treatment profile",
                        "Phase",
                        "Record Type",
                        "Vibration",
                        FPS_GROUP_COLUMN,
                    ],
                    value_vars=measurements,
                    var_name="Measurement",
                    value_name="Value",
                )
            )
    if not observation_frames:
        return pd.DataFrame()
    return pd.concat(observation_frames, ignore_index=True)


def _device_fps_observations(device_summary):
    observations = device_summary.copy()
    observations["Value"] = observations["mean"]
    return observations


def _device_level_cv_observations(device_summary):
    """Calculate CV across device means for each plotted group."""
    selected = device_summary[
        (device_summary["Record Type"] == "Phase Summary")
        & (device_summary["Vibration"] == ALL_VIBRATIONS)
    ]
    group_columns = (
        "Treatment profile",
        "Phase",
        FPS_GROUP_COLUMN,
        "Measurement",
    )
    rows = []
    for keys, group in selected.groupby(
        list(group_columns), dropna=False, sort=True
    ):
        summary = summarize_values(group["mean"])
        rows.append(
            {
                **dict(zip(group_columns, keys)),
                "cv_pct": summary["cv_pct"],
                "n": summary["n"],
            }
        )
    return pd.DataFrame(rows)


def _variability_fps_observations(device_summary):
    rows = []
    statistic_labels = (
        ("std", "SD"),
        ("variance", "Variance"),
        ("iqr", "IQR"),
        ("cv_pct", "CV%"),
    )
    for _, row in device_summary.iterrows():
        for statistic, label in (("mean", None), *statistic_labels):
            rows.append(
                {
                    "Treatment profile": row["Treatment profile"],
                    "Phase": row["Phase"],
                    "Record Type": row["Record Type"],
                    "Vibration": row["Vibration"],
                    FPS_GROUP_COLUMN: row[FPS_GROUP_COLUMN],
                    "Measurement": (
                        row["Measurement"]
                        if label is None
                        else f'{row["Measurement"]} - {label}'
                    ),
                    "Value": row[statistic],
                }
            )
    return pd.DataFrame(rows)


def _save_fps_comparison(
    observations, grouping_columns, analysis, statistics_dir, filename
):
    comparisons = _fps_comparisons(observations, grouping_columns, analysis)
    path = os.path.join(statistics_dir, filename)
    save_statistics(comparisons, path)
    return path


def _plots_directory(output_dir, analysis, visualization_root=None):
    analysis_name = analysis.casefold().replace(" ", "_").replace("-", "_")
    visualization_root = visualization_root or os.path.join(
        output_dir, "visualizations"
    )
    return os.path.join(visualization_root, analysis_name)


def _run_device_analysis_outputs(
    summary, output_dir, statistics_dir, ranges_dir, visualization_root
):
    outputs = {"csv_files": [], "plots": []}
    path = os.path.join(statistics_dir, "device_level_statistics.csv")
    save_statistics(summary, path)
    outputs["csv_files"].append(path)
    comparison_path = _save_fps_comparison(
        _device_fps_observations(summary),
        ("Treatment profile", "Phase", "Record Type", "Vibration"),
        DEVICE_ANALYSIS,
        statistics_dir,
        "device_level_fps_comparisons.csv",
    )
    outputs["csv_files"].append(comparison_path)
    ranges_path = os.path.join(ranges_dir, "device_level_ranges.csv")
    save_ranges(summary, ranges_path)
    outputs["csv_files"].append(ranges_path)
    plots_dir = _plots_directory(
        output_dir, DEVICE_ANALYSIS, visualization_root
    )
    outputs["plots"] = save_device_mean_plots(
        summary,
        plots_dir,
    )
    outputs["plots"].extend(
        save_device_level_cv_plots(
            _device_level_cv_observations(summary), plots_dir
        )
    )
    return outputs


def _run_variability_analysis_outputs(
    device_summary, output_dir, statistics_dir, ranges_dir, visualization_root
):
    outputs = {"csv_files": [], "plots": []}
    variability_rows = []
    for keys, group in device_summary.groupby(
        [
            "Treatment profile",
            "Vibration",
            "Record Type",
            "Phase",
            FPS_GROUP_COLUMN,
            "Measurement",
        ],
        dropna=False,
        sort=True,
    ):
        variability_rows.append(
            {
                "Treatment profile": keys[0],
                "Vibration": keys[1],
                "Record Type": keys[2],
                "Phase": keys[3],
                FPS_GROUP_COLUMN: keys[4],
                "Measurement": keys[5],
                **summarize_values(group["mean"], population=True),
            }
        )
        for statistic, statistic_label in (
            ("std", "SD"),
            ("variance", "Variance"),
            ("iqr", "IQR"),
            ("cv_pct", "CV%"),
            ("range", "Range"),
        ):
            values = (
                group["max"] - group["min"]
                if statistic == "range"
                else group[statistic]
            )
            variability_rows.append(
                {
                    "Treatment profile": keys[0],
                    "Vibration": keys[1],
                    "Record Type": keys[2],
                    "Phase": keys[3],
                    FPS_GROUP_COLUMN: keys[4],
                    "Measurement": f"{keys[5]} - {statistic_label}",
                    **summarize_values(values, population=True),
                }
            )
    variability = pd.DataFrame(variability_rows)
    variability_path = os.path.join(
        statistics_dir, "device_variability_statistics.csv"
    )
    save_statistics(variability, variability_path)
    comparison_path = _save_fps_comparison(
        _variability_fps_observations(device_summary),
        ("Treatment profile", "Phase", "Record Type", "Vibration"),
        VARIABILITY_ANALYSIS,
        statistics_dir,
        "device_variability_fps_comparisons.csv",
    )
    ranges_path = os.path.join(ranges_dir, "device_variability_ranges.csv")
    save_ranges(variability, ranges_path)
    outputs["csv_files"].extend(
        [variability_path, comparison_path, ranges_path]
    )
    plot_summary = device_summary[
        (device_summary["Record Type"] == "Phase Summary")
        & (device_summary["Vibration"] == ALL_VIBRATIONS)
    ]
    plot_data = plot_summary.pivot_table(
        index=[
            "Treatment profile",
            "Device number",
            "Phase",
            FPS_GROUP_COLUMN,
        ],
        columns="Measurement",
        values="mean",
        aggfunc="first",
    ).reset_index()
    plot_data.columns.name = None
    plots_dir = _plots_directory(
        output_dir, VARIABILITY_ANALYSIS, visualization_root
    )
    outputs["plots"] = save_group_dotplots(
        plot_data,
        ("Treatment profile", "Phase"),
        plots_dir,
        "device_variability",
    )
    outputs["plots"].extend(
        save_device_variability_cv_plots(device_summary, plots_dir)
    )
    return outputs


def _run_analysis_outputs(
    master_df,
    analysis,
    output_dir,
    device_summary=None,
    statistics_dir=None,
    ranges_dir=None,
    visualization_root=None,
):
    statistics_dir = statistics_dir or output_dir
    ranges_dir = ranges_dir or output_dir
    data = _analysis_rows(master_df)
    summaries = _summary_rows(data)
    outputs = {"csv_files": [], "plots": []}

    if analysis == PHASE_ANALYSIS:
        summary = _summarize_records_by_vibration(
            data, ("Treatment profile", "Phase")
        )
        path = os.path.join(statistics_dir, "phase_population_statistics.csv")
        save_statistics(summary, path)
        outputs["csv_files"].append(path)
        ranges_path = os.path.join(ranges_dir, "phase_population_ranges.csv")
        save_ranges(summary, ranges_path)
        outputs["csv_files"].append(ranges_path)
        plots_dir = _plots_directory(
            output_dir, PHASE_ANALYSIS, visualization_root
        )
        outputs["plots"] = save_group_dotplots(
            summaries,
            ("Treatment profile", "Phase"),
            plots_dir,
            "phase_population",
        )
        comparison_path = _save_fps_comparison(
            _phase_fps_observations(data),
            ("Treatment profile", "Phase", "Record Type", "Vibration"),
            PHASE_ANALYSIS,
            statistics_dir,
            "phase_fps_comparisons.csv",
        )
        outputs["csv_files"].append(comparison_path)
    elif analysis == DEVICE_ANALYSIS:
        if device_summary is None:
            device_summary = _summarize_records_by_vibration(
                data,
                ("Treatment profile", "Device number", "Phase"),
            )
        outputs = _run_device_analysis_outputs(
            device_summary,
            output_dir,
            statistics_dir,
            ranges_dir,
            visualization_root,
        )
    else:
        device_path = os.path.join(
            statistics_dir, "device_level_statistics.csv"
        )
        if device_summary is None:
            device_summary = _summarize_records_by_vibration(
                data, ("Treatment profile", "Device number", "Phase")
            )
            save_statistics(device_summary, device_path)
            outputs["csv_files"].append(device_path)
            device_ranges_path = os.path.join(
                ranges_dir, "device_level_ranges.csv"
            )
            save_ranges(device_summary, device_ranges_path)
            outputs["csv_files"].append(device_ranges_path)
        elif not os.path.isfile(device_path):
            save_statistics(device_summary, device_path)
            device_ranges_path = os.path.join(
                ranges_dir, "device_level_ranges.csv"
            )
            save_ranges(device_summary, device_ranges_path)
            outputs["csv_files"].extend([device_path, device_ranges_path])

        variability_outputs = _run_variability_analysis_outputs(
            device_summary,
            output_dir,
            statistics_dir,
            ranges_dir,
            visualization_root,
        )
        outputs["csv_files"].extend(variability_outputs["csv_files"])
        outputs["plots"].extend(variability_outputs["plots"])
    return outputs


def _validate_analysis(master_df):
    if master_df.empty:
        raise ValueError("The master dataset is empty.")
    _analysis_rows(master_df)


def _write_shared_inputs(master_df, file_report, input_dir):
    os.makedirs(input_dir, exist_ok=True)
    master_path = os.path.join(input_dir, "master_dataset.csv")
    master_df.to_csv(master_path, index=False, na_rep="")
    outputs = {"master_dataset": master_path, "csv_files": [], "plots": []}
    if file_report is not None:
        report_path = os.path.join(input_dir, "input_files.csv")
        file_report.to_csv(report_path, index=False)
        outputs["input_report"] = report_path
    return outputs


def run_analysis(master_df, analysis, output_dir, file_report=None):
    """Write the master dataset and one selected analysis."""
    if analysis not in ANALYSES:
        raise ValueError(f"Unknown analysis: {analysis}")
    _validate_analysis(master_df)
    outputs = _write_shared_inputs(
        master_df, file_report, input_dir=output_dir
    )
    analysis_outputs = _run_analysis_outputs(master_df, analysis, output_dir)
    outputs["csv_files"].extend(analysis_outputs["csv_files"])
    outputs["plots"].extend(analysis_outputs["plots"])
    return outputs


def run_all_analyses(master_df, output_dir, file_report=None):
    """Write one shared master dataset and run all three analyses from it."""
    _validate_analysis(master_df)
    statistics_dir = os.path.join(output_dir, STATISTICS_DIRECTORY)
    ranges_dir = os.path.join(output_dir, RANGES_DIRECTORY)
    input_dir = os.path.join(output_dir, INPUT_DIRECTORY)
    visualization_root = os.path.join(output_dir, VISUALIZATION_DIRECTORY)
    for directory in (
        statistics_dir,
        ranges_dir,
        input_dir,
        visualization_root,
    ):
        os.makedirs(directory, exist_ok=True)
    outputs = _write_shared_inputs(
        master_df, file_report, input_dir=input_dir
    )
    outputs["directories"] = {
        "statistics": statistics_dir,
        "ranges": ranges_dir,
        "inputs": input_dir,
        "visualizations": visualization_root,
    }
    outputs["analyses"] = {}
    outputs["analyses"][PHASE_ANALYSIS] = _run_analysis_outputs(
        master_df,
        PHASE_ANALYSIS,
        output_dir,
        statistics_dir=statistics_dir,
        ranges_dir=ranges_dir,
        visualization_root=visualization_root,
    )
    device_summary = _summarize_records_by_vibration(
        _analysis_rows(master_df),
        ("Treatment profile", "Device number", "Phase"),
    )
    outputs["analyses"][DEVICE_ANALYSIS] = _run_analysis_outputs(
        master_df,
        DEVICE_ANALYSIS,
        output_dir,
        device_summary,
        statistics_dir,
        ranges_dir,
        visualization_root,
    )
    outputs["analyses"][VARIABILITY_ANALYSIS] = _run_analysis_outputs(
        master_df,
        VARIABILITY_ANALYSIS,
        output_dir,
        device_summary,
        statistics_dir,
        ranges_dir,
        visualization_root,
    )
    for analysis_outputs in outputs["analyses"].values():
        outputs["csv_files"].extend(analysis_outputs["csv_files"])
        outputs["plots"].extend(analysis_outputs["plots"])
    outputs["comparator_config"] = generate_comparator_config(
        output_dir, ranges_dir=ranges_dir
    )
    return outputs
