"""Level-matched scoring and outside-rate roll-up on a synthetic Gaussian baseline."""

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.append(str(Path(__file__).resolve().parents[1] / "app"))

from analysis.comparator import (
    FAIL_P_VALUE,
    MIN_POPULATION_DEVICES,
    REVIEW_P_VALUE,
    compare_range_export,
    estimate_level_clustering,
    load_range_comparison_csv,
    overall_verdict,
    summarize_level,
)
from analysis.loader import load_range_csvs
from analysis.runner import run_all_analyses
from windows import report_export
from windows.range_csv_export import RANGE_EXPORT_COLUMNS

PROFILE = "C2-(Left, Middle, Right)"
PHASES = ("Phase 1", "Phase 2")
VIBRATIONS = 5
CYCLES = 6
DEVICE_SD = 0.010  # spread of device mean amplitude (mm)
VIBRATION_SD = 0.004
CYCLE_SD = 0.006


def _device_rows(device, rng, amplitude_shift=0.0):
    offset = rng.normal(0, DEVICE_SD) + amplitude_shift
    period_offset = rng.normal(0, 0.0008)
    rows = []
    for phase_index, phase in enumerate(PHASES):
        start = 0.0
        for vibration in range(1, VIBRATIONS + 1):
            vibration_offset = rng.normal(0, VIBRATION_SD)
            cycles = []
            for cycle in range(1, CYCLES + 1):
                amplitude = 0.25 + 0.05 * phase_index + offset + vibration_offset + rng.normal(0, CYCLE_SD)
                period = 0.06 + period_offset + rng.normal(0, 0.0008)
                cycles.append({
                    "Vibration": f"Vibration {vibration}",
                    "Phase": phase,
                    "Record Type": "Cycle Detail",
                    "Cycle #": str(cycle),
                    "Cycle Start (s)": f"{start:.4f}",
                    "Cycle End (s)": f"{start + period:.4f}",
                    "Duration (s)": f"{period:.5f}",
                    "High Peak (mm)": f"{amplitude:.5f}",
                    "Low Peak (mm)": f"{-amplitude:.5f}",
                    "Peak-to-Peak (mm)": f"{2 * amplitude:.5f}",
                    "Amplitude (mm)": f"{amplitude:.5f}",
                    "Cycle Period (s)": f"{period:.5f}",
                    "Frequency (Hz)": f"{1 / period:.5f}",
                    "Cycle Count": str(CYCLES),
                })
                start += period
            summary = {
                "Vibration": f"Vibration {vibration}",
                "Phase": phase,
                "Record Type": "Phase Summary",
                "Cycle #": "Total cycles",
                "Cycle Start (s)": f"START ({cycles[0]['Cycle Start (s)']})",
                "Cycle End (s)": f"END ({cycles[-1]['Cycle End (s)']})",
                "Cycle Count": str(CYCLES),
            }
            for measurement in (
                "Duration (s)", "High Peak (mm)", "Low Peak (mm)", "Peak-to-Peak (mm)",
                "Amplitude (mm)", "Cycle Period (s)", "Frequency (Hz)",
            ):
                values = [float(row[measurement]) for row in cycles]
                summary[measurement] = f"{sum(values) / len(values):.5f}"
            rows.extend([summary, *cycles])
            start += 1.0
    for row in rows:
        row.update({
            "Client name": "fixture", "Device number": device, "Date": "01/12/2026",
            "Camera": "cam", "FPS": "240", "Treatment profile": PROFILE,
        })
    return rows


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RANGE_EXPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _baseline(root, paths):
    master, report = load_range_csvs(paths, treatment_profile=PROFILE)
    with mock.patch.multiple(
        "analysis.runner",
        save_group_dotplots=mock.Mock(return_value=[]),
        save_device_mean_plots=mock.Mock(return_value=[]),
        save_device_level_cv_plots=mock.Mock(return_value=[]),
        save_device_variability_cv_plots=mock.Mock(return_value=[]),
    ):
        return run_all_analyses(master, root, file_report=report)["comparator_config"]


def _levels(config_path, comparison_path, method):
    comparison = load_range_comparison_csv(comparison_path, PROFILE)
    sections = compare_range_export(config_path, PROFILE, comparison, method)
    clustering = estimate_level_clustering(config_path, PROFILE, method)
    return {
        label: summarize_level(rows, method, clustering.get(label, {}))
        for label, rows in sections
    }, sections


class GaussianBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        root = Path(cls._temp.name)
        rng = np.random.default_rng(20261207)
        cls.paths = [
            _write(root / f"D{index}.csv", _device_rows(f"D{index}", rng))
            for index in range(1, 11)
        ]
        cls.config = _baseline(root / "baseline10", cls.paths)
        cls.shifted = _write(
            root / "SHIFT.csv",
            _device_rows("SHIFT", np.random.default_rng(7), amplitude_shift=4 * DEVICE_SD),
        )
        cls.small_config = _baseline(root / "baseline3", cls.paths[:3])

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def test_baseline_member_is_not_a_fail_candidate(self):
        for method in ("p5_p95", "2sd", "1sd"):
            for path in self.paths[:4]:
                levels, _ = _levels(self.config, path, method)
                verdicts = [level["verdict"] for level in levels.values()]
                with self.subTest(method=method, device=path.stem):
                    self.assertEqual(len(levels), 3)
                    self.assertNotEqual(overall_verdict(verdicts), "FAIL CANDIDATE", levels)

    def test_device_shifted_four_sd_is_flagged(self):
        for method in ("p5_p95", "2sd"):
            levels, _ = _levels(self.config, self.shifted, method)
            verdicts = [level["verdict"] for level in levels.values()]
            device = levels["Device-level"]
            with self.subTest(method=method):
                self.assertIn(overall_verdict(verdicts), ("REVIEW", "FAIL CANDIDATE"), levels)
                self.assertTrue(
                    any("Amplitude (mm)" in point for point in device["out_of_range_points"]),
                    device,
                )
        levels, _ = _levels(self.config, self.shifted, "2sd")
        self.assertIn(levels["Device-level"]["verdict"], ("REVIEW", "FAIL CANDIDATE"))
        self.assertLess(levels["Device-level"]["p_value"], REVIEW_P_VALUE)

    def test_clustering_is_estimated_from_baseline_devices(self):
        clustering = estimate_level_clustering(self.config, PROFILE, "p5_p95")
        self.assertEqual(set(clustering), {"Phase-level", "Device-level", "Device-variability"})
        for level in clustering.values():
            self.assertEqual(level["devices"], 10)
            self.assertGreaterEqual(level["icc"], 0.0)

    def test_fewer_than_minimum_devices_is_inconclusive_with_reason(self):
        levels, sections = _levels(self.small_config, self.paths[0], "2sd")
        for label in ("Device-level", "Device-variability"):
            level = levels[label]
            self.assertEqual(level["verdict"], "INCONCLUSIVE")
            self.assertEqual(level["scored"], 0)
            self.assertIn(
                f"Baseline has 3 devices (< {MIN_POPULATION_DEVICES} required).",
                level["inconclusive_reasons"],
            )
        self.assertNotEqual(overall_verdict(l["verdict"] for l in levels.values()), "NORMAL")

    def test_selected_range_drives_inside_range(self):
        _, narrow = _levels(self.config, self.paths[0], "1sd")
        _, wide = _levels(self.config, self.paths[0], "2sd")
        narrow_outside = sum(r["inside_range"] is False for _, rows in narrow for r in rows)
        wide_outside = sum(r["inside_range"] is False for _, rows in wide for r in rows)
        self.assertGreater(narrow_outside, wide_outside)


def _point(inside, severity="NORMAL"):
    return {
        "inside_range": inside, "severity": severity, "note": "",
        "phase": "Phase 1", "vibration": "All Vibrations",
        "comparison_measurement": "Amplitude (mm)",
        "observed": 1.0, "lower": 0.0, "upper": 0.5,
    }


class RollUpTests(unittest.TestCase):
    def test_range_method_changes_the_verdict(self):
        points = [_point(False)] * 8 + [_point(True)] * 42
        self.assertEqual(summarize_level(points, "p5_p95")["verdict"], "NORMAL")
        self.assertEqual(summarize_level(points, "1sd")["verdict"], "NORMAL")
        two_sd = summarize_level(points, "2sd")
        self.assertIn(two_sd["verdict"], ("REVIEW", "FAIL CANDIDATE"))
        self.assertLess(two_sd["p_value"], REVIEW_P_VALUE)

    def test_fail_threshold(self):
        points = [_point(False)] * 20 + [_point(True)] * 30
        level = summarize_level(points, "p5_p95")
        self.assertLess(level["p_value"], FAIL_P_VALUE)
        self.assertEqual(level["verdict"], "FAIL CANDIDATE")

    def test_all_inconclusive_level_is_not_normal(self):
        points = [_point(None, "INCONCLUSIVE")] * 10
        level = summarize_level(points, "2sd")
        self.assertEqual(level["verdict"], "INCONCLUSIVE")
        self.assertEqual(overall_verdict(["NORMAL", level["verdict"]]), "INCONCLUSIVE")

    def test_mostly_inconclusive_level_is_inconclusive(self):
        points = [_point(None, "INCONCLUSIVE")] * 6 + [_point(True)] * 4
        self.assertEqual(summarize_level(points, "2sd")["verdict"], "INCONCLUSIVE")

    def test_overall_is_worst_level(self):
        self.assertEqual(overall_verdict(["NORMAL", "REVIEW"]), "REVIEW")
        self.assertEqual(overall_verdict(["REVIEW", "FAIL CANDIDATE", "INCONCLUSIVE"]), "FAIL CANDIDATE")
        self.assertEqual(overall_verdict(["NORMAL", "NORMAL"]), "NORMAL")


class TrackingPathRegressionTests(unittest.TestCase):
    def test_statistical_range_rows_reads_severity_not_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(3)
            paths = [_write(root / f"D{i}.csv", _device_rows(f"D{i}", rng)) for i in range(5)]
            config = _baseline(root / "baseline", paths)

            class Window:
                _baseline_selection = {
                    "config_path": config,
                    "treatment_profile": PROFILE,
                    "range_selection_method": "2sd",
                }

            rows = report_export._statistical_range_rows(
                Window(), "Phase 1",
                [("Amplitude", "Amplitude (mm)", 0.25, " mm", 3)],
            )
        self.assertEqual(len(rows), 1)
        label, bounds, verdict = rows[0]
        self.assertTrue(bounds.startswith("["), rows)
        self.assertRegex(verdict, r"0\.250 mm — (NORMAL|WARNING|REVIEW|FAIL CANDIDATE)$")


if __name__ == "__main__":
    unittest.main()
