"""Shape of the range-export comparison output (scored rows, CSV, run info)."""

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.append(str(Path(__file__).resolve().parents[1] / "app"))

from analysis.comparator import compare_range_export, load_range_comparison_csv
from analysis.loader import load_range_csvs
from analysis.runner import run_all_analyses
from windows import report_export
from windows.comparisonreport import range_comparison_report
from windows.range_csv_export import RANGE_EXPORT_COLUMNS

PROFILE = "C2-(Left, Middle, Right)"
CYCLES_PER_VIBRATION = 3
VIBRATIONS = (1, 2)
PHASES = ("Phase 1", "Phase 2")
CYCLE_MEASUREMENTS = (
    "Duration (s)",
    "High Peak (mm)",
    "Low Peak (mm)",
    "Peak-to-Peak (mm)",
    "Amplitude (mm)",
    "Cycle Period (s)",
    "Frequency (Hz)",
)


def _cycle_rows(device, offset):
    rows = []
    for phase_index, phase in enumerate(PHASES):
        for vibration in VIBRATIONS:
            start = 10.0 * vibration + 3.0 * phase_index
            cycles = []
            for cycle in range(1, CYCLES_PER_VIBRATION + 1):
                amplitude = 0.25 + offset + 0.01 * cycle + 0.005 * vibration
                period = 0.06 + 0.001 * cycle + offset / 10
                cycles.append(
                    {
                        "Vibration": f"Vibration {vibration}",
                        "Phase": phase,
                        "Record Type": "Cycle Detail",
                        "Cycle #": str(cycle),
                        "Cycle Start (s)": f"{start:.3f}",
                        "Cycle End (s)": f"{start + period:.3f}",
                        "Duration (s)": f"{period:.3f}",
                        "High Peak (mm)": f"{amplitude:.3f}",
                        "Low Peak (mm)": f"{-amplitude:.3f}",
                        "Peak-to-Peak (mm)": f"{2 * amplitude:.3f}",
                        "Amplitude (mm)": f"{amplitude:.3f}",
                        "Cycle Period (s)": f"{period:.3f}",
                        "Frequency (Hz)": f"{1 / period:.3f}",
                        "Cycle Count": str(CYCLES_PER_VIBRATION + vibration),
                    }
                )
                start += period
            summary = {
                "Vibration": f"Vibration {vibration}",
                "Phase": phase,
                "Record Type": "Phase Summary",
                "Cycle #": "Total cycles",
                "Cycle Start (s)": f"START ({cycles[0]['Cycle Start (s)']})",
                "Cycle End (s)": f"END ({cycles[-1]['Cycle End (s)']})",
                "Cycle Count": str(CYCLES_PER_VIBRATION + vibration),
            }
            for measurement in CYCLE_MEASUREMENTS:
                values = [float(row[measurement]) for row in cycles]
                summary[measurement] = f"{sum(values) / len(values):.3f}"
            rows.extend([summary, *cycles])
    for row in rows:
        row.update(
            {
                "Client name": "fixture",
                "Device number": device,
                "Date": "01/12/2026",
                "Camera": "cam",
                "FPS": "240",
                "Treatment profile": PROFILE,
            }
        )
    return rows


def _write_range_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RANGE_EXPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


class ComparisonOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        root = Path(cls._temp.name)
        paths = []
        for index, device in enumerate(("D1", "D2", "D3")):
            path = root / f"{device}_ranges.csv"
            _write_range_csv(path, _cycle_rows(device, 0.02 * index))
            paths.append(path)
        cls.member_path = paths[0]
        master, report = load_range_csvs(paths, treatment_profile=PROFILE)
        with mock.patch.multiple(
            "analysis.runner",
            save_group_dotplots=mock.Mock(return_value=[]),
            save_device_mean_plots=mock.Mock(return_value=[]),
            save_device_level_cv_plots=mock.Mock(return_value=[]),
            save_device_variability_cv_plots=mock.Mock(return_value=[]),
        ):
            outputs = run_all_analyses(master, root / "baseline", file_report=report)
        cls.config_path = outputs["comparator_config"]
        cls.comparison = load_range_comparison_csv(cls.member_path, PROFILE)
        cls.sections = compare_range_export(
            cls.config_path, PROFILE, cls.comparison, "2sd"
        )
        cls.scored = [
            {"level": label, **result}
            for label, results in cls.sections
            for result in results
        ]

        class Window:
            pass

        window = Window()
        window._comparison_range_df = cls.comparison
        selection = {
            "config_path": cls.config_path,
            "treatment_profile": PROFILE,
            "range_selection_method": "2sd",
            "comparison_csv": str(cls.member_path),
            "comparison_format": "range_export",
        }
        metadata = {
            "Device number": "D1",
            "Treatment profile": PROFILE,
            "Comparator baseline": cls.config_path,
            "Baseline range method": "2sd",
            "Comparison CSV": str(cls.member_path),
        }
        cls.report_path = root / "out" / "comparison_report.docx"
        with mock.patch.object(
            range_comparison_report, "QMessageBox"
        ) as message_box:
            report_export._save_range_export_report(
                window,
                str(cls.report_path),
                metadata,
                selection,
                message_box=message_box,
            )
        cls.messages = message_box.method_calls
        with open(
            cls.report_path.with_suffix(".csv"), newline="", encoding="utf-8-sig"
        ) as handle:
            reader = csv.DictReader(handle)
            cls.csv_header = reader.fieldnames
            cls.csv_rows = list(reader)
        run_info_path = cls.report_path.with_name("comparison_report_run_info.csv")
        with open(run_info_path, newline="", encoding="utf-8-sig") as handle:
            cls.run_info = {row["Field"]: row["Value"] for row in csv.DictReader(handle)}
        with open(cls.report_path.with_suffix(".json"), encoding="utf-8") as handle:
            cls.report_json = json.load(handle)

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def test_export_succeeds(self):
        self.assertEqual(
            [call[0] for call in self.messages], ["information"], self.messages
        )
        self.assertTrue(self.report_path.exists())

    def test_cycle_timestamps_are_columns_not_scored_measurements(self):
        scored_measurements = {row["comparison_measurement"] for row in self.scored}
        self.assertFalse(
            [m for m in scored_measurements if m.startswith(("Cycle Start", "Cycle End"))]
        )
        cycle_rows = [row for row in self.csv_rows if row["Record type"] == "Cycle Detail" and row["Cycle #"]]
        self.assertTrue(cycle_rows)
        self.assertTrue(all(row["Cycle start (s)"] and row["Cycle end (s)"] for row in cycle_rows))

    def test_no_duplicate_all_vibrations_copies_of_cycle_rows(self):
        per_cycle = [row for row in self.scored if row.get("cycle")]
        self.assertTrue(per_cycle)
        self.assertFalse([row for row in per_cycle if row["vibration"] == "All Vibrations"])
        keys = [
            (row["level"], row["record_type"], row["phase"], row["vibration"],
             (row.get("cycle") or {}).get("number"), row["comparison_measurement"])
            for row in self.scored
        ]
        self.assertEqual(len(keys), len(set(keys)))

    def test_device_level_scores_the_device_mean_over_its_vibrations(self):
        device_rows = [
            row for row in self.scored
            if row["level"] == "Device-level"
            and row["comparison_measurement"] == "Amplitude (mm)"
        ]
        self.assertEqual(len(device_rows), len(PHASES))
        for row in device_rows:
            self.assertEqual(row["vibration"], "All Vibrations")
            self.assertEqual(row["count"], len(VIBRATIONS))
            values = row["comparison_values"]
            self.assertAlmostEqual(row["observed"], sum(values) / len(values))
            # Population of device means, not the device's own row.
            self.assertNotIn("Device number", row["baseline_statistics"])

    def test_phase_level_summaries_use_the_pooled_vibration_population(self):
        summaries = [
            row for row in self.scored
            if row["level"] == "Phase-level" and row["record_type"] == "Phase Summary"
        ]
        self.assertTrue(summaries)
        self.assertFalse([row for row in summaries if row["vibration"] == "All Vibrations"])
        self.assertEqual(
            {row["baseline_statistics"]["Vibration"] for row in summaries},
            {"All Vibrations"},
        )

    def test_cycle_count_is_scored_once_per_vibration_not_per_cycle(self):
        cycle_count_rows = [
            row for row in self.scored if row["comparison_measurement"].startswith("Cycle Count")
        ]
        self.assertTrue(cycle_count_rows)
        self.assertTrue(all(row["record_type"] == "Phase Summary" for row in cycle_count_rows))
        phase_level = [
            (row["phase"], row["vibration"]) for row in cycle_count_rows
            if row["level"] == "Phase-level"
        ]
        expected = {
            (phase, f"Vibration {vibration}")
            for phase in PHASES
            for vibration in VIBRATIONS
        }
        self.assertEqual(sorted(phase_level), sorted(expected))

    def test_small_baseline_is_inconclusive_at_device_level(self):
        # The fixture has 3 baseline devices (< MIN_POPULATION_DEVICES).
        self.assertEqual(self.run_info["Device-level verdict"], "INCONCLUSIVE")
        self.assertIn("< 5 required", self.run_info["Device-level inconclusive reasons"])
        self.assertEqual(self.run_info["Baseline devices (n)"], "3")
        self.assertEqual(self.run_info["Comparison device in baseline"], "D1: yes")
        self.assertNotEqual(self.run_info["Assessment"], "NORMAL")

    def test_single_value_variability_groups_are_not_scored(self):
        self.assertTrue(all(
            row["count"] >= 2 for row in self.scored if row["level"] == "Device-variability"
        ))

    def test_csv_header_is_the_core_column_set(self):
        self.assertEqual(tuple(self.csv_header), report_export.RANGE_COMPARISON_COLUMNS)
        self.assertEqual(
            self.csv_header[:3],
            ["Analysis level", "Treatment profile", "Device number"],
        )

    def test_comparison_csv_identifies_the_selected_range_bounds(self):
        self.assertIn("Range method", self.csv_header)
        amplitude_row = next(
            row
            for row in self.csv_rows
            if row["Analysis level"] == "Phase-level"
            and row["Phase"] == "Phase 1"
            and row["Measurement"] == "Amplitude (mm)"
        )
        scored_row = next(
            row
            for row in self.scored
            if row["level"] == "Phase-level"
            and row["phase"] == "Phase 1"
            and row["comparison_measurement"] == "Amplitude (mm)"
        )
        self.assertEqual(amplitude_row["Range method"], "2sd")
        self.assertAlmostEqual(
            float(amplitude_row["Range low"]), scored_row["lower"], places=5
        )
        self.assertAlmostEqual(
            float(amplitude_row["Range high"]), scored_row["upper"], places=5
        )

    def test_phase_measurement_inclusion_flags_filter_comparison_rows(self):
        config_path = Path(self.config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        profile = config["treatment_profiles"][PROFILE]
        profile["enabled_phase_measurements"]["phase_population"]["Phase 1"][
            "Amplitude (mm)"
        ] = False
        profile["enabled_phase_measurements"]["device_level"]["Phase 1"][
            "Amplitude (mm)"
        ] = False
        profile["enabled_phase_measurements"]["device_variability"]["Phase 1"][
            "Amplitude (mm) - SD"
        ] = False
        excluded_config = config_path.with_name("comparison-excluded-config.json")
        excluded_config.write_text(json.dumps(config), encoding="utf-8")
        try:
            sections = compare_range_export(
                excluded_config, PROFILE, self.comparison, "2sd"
            )
        finally:
            excluded_config.unlink()

        excluded_measurements = {
            "Phase-level": "Amplitude (mm)",
            "Device-level": "Amplitude (mm)",
            "Device-variability": "Amplitude (mm) - SD",
        }
        for label, measurement in excluded_measurements.items():
            rows = next(rows for section, rows in sections if section == label)
            self.assertFalse(
                [
                    row
                    for row in rows
                    if row["phase"] == "Phase 1"
                    and row["comparison_measurement"] == measurement
                ]
            )
            self.assertTrue(
                [
                    row
                    for row in rows
                    if row["phase"] == "Phase 2"
                    and row["comparison_measurement"] == measurement
                ]
            )

    def test_device_number_is_on_every_row_and_in_run_info(self):
        self.assertTrue(self.csv_rows)
        self.assertEqual({row["Device number"] for row in self.csv_rows}, {"D1"})
        self.assertEqual(self.run_info["Comparison device number(s)"], "D1")
        self.assertEqual(len(self.csv_rows), len(self.scored))

    def test_every_cycle_observation_is_present(self):
        source = [
            row for row in self.comparison.to_dict("records")
            if row["Record Type"] == "Cycle Detail"
        ]
        exported = {
            (row["Analysis level"], row["Phase"], row["Vibration"], row["Cycle #"],
             row["Measurement"], round(float(row["Observed"]), 6))
            for row in self.csv_rows if row["Cycle #"]
        }
        for row in source:
            for measurement in CYCLE_MEASUREMENTS:
                key = ("Phase-level", row["Phase"], row["Vibration"], row["Cycle #"],
                       measurement, round(float(row[measurement]), 6))
                self.assertIn(key, exported)

    def test_run_info_is_written_once_and_mirrored_in_json(self):
        self.assertEqual(self.run_info["Comparison CSV"], str(self.member_path))
        self.assertEqual(self.run_info["Baseline range method"], "2sd")
        self.assertEqual(self.run_info["Comparison device number(s)"], "D1")
        self.assertEqual(self.run_info["Comparison FPS"], "240")
        self.assertIn("Assessment", self.run_info)
        self.assertEqual(self.report_json["run_info"], self.run_info)
        for column in ("Comparison CSV", "Comparator baseline", "Camera"):
            self.assertNotIn(column, self.csv_header)


if __name__ == "__main__":
    unittest.main()
