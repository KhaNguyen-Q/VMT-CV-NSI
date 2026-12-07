"""Save dot plots for statistical analysis outputs.

Population statistics: plots — SONIK QA Vision Tool

Behaviour:
    Jittered dot plots of individual measurements, device means, and
    within-device CV values, plus grouped between-device CV plots.
Implementation:
    Plot helpers use _save_dotplot with seeded jitter, median lines, and
    matplotlib.pyplot.
See: docs/SONIK QA Vision tool -codebase.md §11
"""

import os
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.loader import NUMERIC_COLUMNS


FPS_GROUP_COLUMN = "FPS Group"
ALL_FPS = "All FPS"
CV_PLOT_EXCLUDED_MEASUREMENTS = {"High Peak (mm)", "Low Peak (mm)"}


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")


def _group_labels(dataframe, group_columns):
    return dataframe[list(group_columns)].astype(str).agg(" / ".join, axis=1)


def _save_dotplot(
    dataframe,
    value_column,
    group_columns,
    path,
    title,
    ylabel,
    hue_column=None,
):
    plot_data = dataframe.copy()
    plot_data["_plot_category"] = _group_labels(plot_data, group_columns)
    if hue_column and hue_column in plot_data:
        plot_data["_plot_hue"] = plot_data[hue_column].fillna("Unknown").astype(str)
    else:
        plot_data["_plot_hue"] = "All data"
    plot_data[value_column] = pd.to_numeric(
        plot_data[value_column], errors="coerce"
    )
    plot_data = plot_data.dropna(subset=[value_column])
    if plot_data.empty:
        return None

    hue_labels = sorted(plot_data["_plot_hue"].unique())
    if len(hue_labels) > 1:
        hue_labels = [label for label in hue_labels if label != ALL_FPS]
        plot_data = plot_data[plot_data["_plot_hue"].isin(hue_labels)]
    if plot_data.empty:
        return None

    category_labels = sorted(plot_data["_plot_category"].unique())
    hue_positions = {label: index for index, label in enumerate(hue_labels)}
    colors = plt.get_cmap("tab10")
    figure_width = max(8, min(18, len(category_labels) * 1.15))
    figure, axis = plt.subplots(figsize=(figure_width, 6))
    random = np.random.default_rng(0)
    labeled_hues = set()

    for (category, hue), group in plot_data.groupby(
        ["_plot_category", "_plot_hue"], sort=True, dropna=False
    ):
        values = group[value_column].to_numpy(dtype=float)
        if not len(values):
            continue
        category_position = category_labels.index(category)
        hue_position = hue_positions[hue]
        offset = (hue_position - (len(hue_labels) - 1) / 2) * 0.28
        x_values = (
            category_position
            + offset
            + random.uniform(-0.055, 0.055, size=len(values))
        )
        hue_label = hue if hue_column and hue not in labeled_hues else None
        axis.scatter(
            x_values,
            values,
            s=26,
            alpha=0.72,
            color=colors(hue_position % 10),
            label=hue_label,
            zorder=2,
        )
        median = float(np.median(values))
        axis.hlines(
            median,
            category_position + offset - 0.12,
            category_position + offset + 0.12,
            color="black",
            linewidth=2.2,
            zorder=1,
        )
        labeled_hues.add(hue)

    axis.set_xticks(range(len(category_labels)))
    axis.set_xticklabels(category_labels, rotation=30, ha="right")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25, zorder=0)
    if hue_column and hue_labels != [ALL_FPS]:
        axis.legend(title=hue_column)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _save_cv_summary_plot(
    dataframe, value_column, group_columns, path, title, hue_column
):
    plot_data = dataframe.copy()
    plot_data["_plot_category"] = _group_labels(plot_data, group_columns)
    plot_data["_plot_hue"] = plot_data[hue_column].fillna("Unknown").astype(str)
    plot_data[value_column] = pd.to_numeric(
        plot_data[value_column], errors="coerce"
    )
    plot_data = plot_data.dropna(subset=[value_column])
    if plot_data.empty:
        return None

    hue_labels = sorted(plot_data["_plot_hue"].unique())
    if len(hue_labels) > 1:
        hue_labels = [label for label in hue_labels if label != ALL_FPS]
        plot_data = plot_data[plot_data["_plot_hue"].isin(hue_labels)]
    if plot_data.empty:
        return None

    category_labels = sorted(plot_data["_plot_category"].unique())
    hue_positions = {label: index for index, label in enumerate(hue_labels)}
    colors = plt.get_cmap("tab10")
    figure_width = max(8, min(18, len(category_labels) * 1.15))
    figure, axis = plt.subplots(figsize=(figure_width, 6))
    labeled_hues = set()

    for (category, hue), group in plot_data.groupby(
        ["_plot_category", "_plot_hue"], sort=True, dropna=False
    ):
        value = float(group[value_column].iloc[0])
        category_position = category_labels.index(category)
        hue_position = hue_positions[hue]
        offset = (hue_position - (len(hue_labels) - 1) / 2) * 0.28
        hue_label = hue if hue not in labeled_hues else None
        axis.scatter(
            category_position + offset,
            value,
            s=36,
            alpha=0.8,
            color=colors(hue_position % 10),
            label=hue_label,
            zorder=2,
        )
        axis.annotate(
            f"n={int(group['n'].iloc[0])}",
            (category_position + offset, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
        labeled_hues.add(hue)

    axis.set_xticks(range(len(category_labels)))
    axis.set_xticklabels(category_labels, rotation=30, ha="right")
    axis.set_title(title)
    axis.set_ylabel("CV (%)")
    axis.grid(axis="y", alpha=0.25, zorder=0)
    if hue_labels != [ALL_FPS]:
        axis.legend(title=hue_column)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_group_dotplots(
    dataframe, group_columns, output_dir, prefix, hue_column=FPS_GROUP_COLUMN
):
    """Plot individual measurements with jitter and a median line per group."""
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    if dataframe.empty:
        return paths

    for measurement in NUMERIC_COLUMNS:
        if measurement not in dataframe:
            continue
        path = os.path.join(
            output_dir, f"{prefix}_{_safe_name(measurement)}.png"
        )
        saved_path = _save_dotplot(
            dataframe,
            measurement,
            group_columns,
            path,
            f"{measurement} by " + ", ".join(group_columns),
            measurement,
            hue_column=hue_column,
        )
        if saved_path:
            paths.append(saved_path)
    return paths


def save_device_mean_plots(device_summary, output_dir):
    """Plot device means as individual points with a group median line."""
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    if device_summary.empty:
        return paths
    selected_summary = device_summary[
        (device_summary["Record Type"] == "Phase Summary")
        & (device_summary["Vibration"] == "All Vibrations")
    ]
    for measurement in NUMERIC_COLUMNS:
        selected = selected_summary[
            selected_summary["Measurement"] == measurement
        ].copy()
        if selected.empty:
            continue
        path = os.path.join(
            output_dir, f"device_means_{_safe_name(measurement)}.png"
        )
        saved_path = _save_dotplot(
            selected,
            "mean",
            ("Treatment profile", "Phase"),
            path,
            f"Device means: {measurement}",
            measurement,
            hue_column=FPS_GROUP_COLUMN,
        )
        if saved_path:
            paths.append(saved_path)
    return paths


def save_device_level_cv_plots(cv_summary, output_dir):
    """Plot one between-device CV per profile/phase/measurement group."""
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    if cv_summary.empty:
        return paths

    for measurement in NUMERIC_COLUMNS:
        if measurement in CV_PLOT_EXCLUDED_MEASUREMENTS:
            continue
        selected = cv_summary[
            cv_summary["Measurement"] == measurement
        ].copy()
        if selected.empty:
            continue
        path = os.path.join(
            output_dir, f"device_level_cv_{_safe_name(measurement)}.png"
        )
        saved_path = _save_cv_summary_plot(
            selected,
            "cv_pct",
            ("Treatment profile", "Phase"),
            path,
            f"Between-device CV: {measurement}",
            FPS_GROUP_COLUMN,
        )
        if saved_path:
            paths.append(saved_path)
    return paths


def save_device_variability_cv_plots(device_summary, output_dir):
    """Plot each device's within-device CV with a group median."""
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    if device_summary.empty:
        return paths
    selected_summary = device_summary[
        (device_summary["Record Type"] == "Phase Summary")
        & (device_summary["Vibration"] == "All Vibrations")
    ]
    for measurement in NUMERIC_COLUMNS:
        if measurement in CV_PLOT_EXCLUDED_MEASUREMENTS:
            continue
        selected = selected_summary[
            selected_summary["Measurement"] == measurement
        ].copy()
        if selected.empty:
            continue
        path = os.path.join(
            output_dir, f"device_variability_cv_{_safe_name(measurement)}.png"
        )
        saved_path = _save_dotplot(
            selected,
            "cv_pct",
            ("Treatment profile", "Phase"),
            path,
            f"Within-device CV: {measurement}",
            "CV (%)",
            hue_column=FPS_GROUP_COLUMN,
        )
        if saved_path:
            paths.append(saved_path)
    return paths
