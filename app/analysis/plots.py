"""Save dot plots for statistical analysis outputs.

Population statistics: plots — SONIK QA Vision Tool

Behaviour:
    Jittered dot plots of individual measurements and device means, with a
    median line per group and points coloured by FPS group.
Implementation:
    save_group_dotplots, save_device_mean_plots (both via _save_dotplot:
    axis.scatter with seeded jitter, axis.hlines at the median);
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
            zorder=3,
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
