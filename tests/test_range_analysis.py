import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from analysis.loader import load_range_csvs
from analysis.comparator import compare_observed_value, get_range_row
from analysis.runner import (
    DEVICE_ANALYSIS,
    PHASE_ANALYSIS,
    VARIABILITY_ANALYSIS,
    run_all_analyses,
    run_analysis,
)
from analysis.statistics import generate_ranges, summarize_values
from windows.range_csv_export import RANGE_EXPORT_COLUMNS


class RangeAnalysisTests(unittest.TestCase):
    def _write_csv(self, path, rows):
        columns = (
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
        )
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def _summary(self, device, vibration, amplitude, profile="Profile A"):
        return {
            "Vibration": f"Vibration {vibration}",
            "Phase": "Phase 1",
            "Record Type": "Phase Summary",
            "Duration (s)": "2",
            "High Peak (mm)": str(amplitude),
            "Low Peak (mm)": str(-amplitude),
            "Peak-to-Peak (mm)": str(2 * amplitude),
            "Amplitude (mm)": str(amplitude),
            "Cycle Period (s)": "0.5",
            "Frequency (Hz)": "2",
            "Cycle Count": "4",
            "Device number": device,
            "Treatment profile": profile,
        }

    def test_comparator_scores_sd_distance_not_selected_range(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ranges_dir = root / "Rangesoutput"
            ranges_dir.mkdir()
            row = {
                "Treatment profile": "Profile A",
                "Phase": "Phase 1",
                "Record Type": "Phase Summary",
                "Vibration": "All Vibrations",
                "Measurement": "Amplitude (mm)",
                "mean": 1.0,
                "std": 1.0,
                "variance": 1.0,
                "range_p05_lower": 0.9,
                "range_p95_upper": 1.1,
                "range_2sd_lower": -1.0,
                "range_2sd_upper": 3.0,
                "range_3sd_lower": -2.0,
                "range_3sd_upper": 4.0,
                "range_iqr_lower": 0.8,
                "range_iqr_upper": 1.2,
            }
            files = {
                "phase_population": ("phase_population_ranges.csv", [row]),
                "device_level": (
                    "device_level_ranges.csv",
                    [{**row, "Device number": "known-good-device"}],
                ),
                "device_variability": ("device_variability_ranges.csv", [row]),
            }
            for filename, rows in files.values():
                with (ranges_dir / filename).open(
                    "w", newline="", encoding="utf-8"
                ) as handle:
                    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)

            config_path = root / "comparator_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "comparison_settings": {
                            "decision_method": "normalized_deviation",
                            "warning_sd": 1.0,
                            "review_sd": 2.0,
                            "failure_sd": 3.0,
                        },
                        "treatment_profiles": {
                            "Profile A": {
                                "baseline_ranges": {
                                    analysis: f"Rangesoutput/{filename}"
                                    for analysis, (filename, _rows)
                                    in files.items()
                                },
                                "enabled_analyses": {
                                    analysis: True for analysis in files
                                },
                                "range_selection_method": "p5_p95",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            one_sd = compare_observed_value(
                config_path,
                "Profile A",
                "phase_population",
                "Amplitude (mm)",
                2.0,
                phase="Phase 1",
            )
            beyond_failure = compare_observed_value(
                config_path,
                "Profile A",
                "phase_population",
                "Amplitude (mm)",
                4.1,
                phase="Phase 1",
            )

        self.assertEqual(one_sd["severity"], "WARNING")
        self.assertEqual(one_sd["deviation_sd"], 1.0)
        self.assertEqual(beyond_failure["severity"], "FAIL CANDIDATE")
        self.assertAlmostEqual(beyond_failure["deviation_sd"], 3.1)

    def test_range_summary_can_be_exported_as_deviation_docx(self):
        from docx import Document
        from windows.NSIReportformat import save_reports

        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "comparison_report.docx"
            client_path = Path(temp_dir) / "comparison_report_CLIENT.docx"
            sections = [
                (
                    "Phase-level summary",
                    [("Amplitude (mm)", "1.000", "2.000 - WARNING")],
                    [],
                    None,
                    None,
                    None,
                )
            ]
            save_reports(
                report_path,
                client_path,
                "known-good baseline",
                "comparison",
                None,
                "WARNING",
                ["Phase-level: WARNING; 1 warning."],
                "Deviation assessment; not a final pass/fail decision.",
                sections,
                {},
                range_comparison=True,
                range_summary=True,
            )
            document = Document(report_path)
            client_document = Document(client_path)

        paragraphs = "\n".join(
            paragraph.text for paragraph in document.paragraphs
        )
        self.assertIn("standard deviations", paragraphs)
        self.assertIn("not a final pass/fail determination", paragraphs)
        self.assertEqual(
            client_document.paragraphs[0].text,
            "NSI Client Report",
        )

    def test_loader_preserves_summary_and_cycle_detail_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "device.csv"
            self._write_csv(
                path,
                [
                    self._summary("D1", 1, 2),
                    {
                        **self._summary("D1", 1, 2),
                        "Record Type": "Cycle Detail",
                    },
                ],
            )
            master, report = load_range_csvs([path])

        self.assertEqual(len(master), 2)
        self.assertEqual(master.iloc[0]["Amplitude (mm)"], "2")
        self.assertEqual(master.iloc[1]["Record Type"], "Cycle Detail")
        self.assertEqual(report.iloc[0]["Cycle-detail rows loaded"], 1)
        self.assertEqual(report.iloc[0]["Summary rows loaded"], 1)

    def test_loader_filters_to_the_selected_treatment_profile(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mixed-profiles.csv"
            self._write_csv(
                path,
                [
                    self._summary(
                        "D1", 1, 2, "C2-(Left, Middle, Right)"
                    ),
                    self._summary("D2", 1, 4, "LUQ-RUQ"),
                ],
            )
            master, report = load_range_csvs(
                [path],
                treatment_profile="C2 (Left, Middle, Right)",
            )

        self.assertEqual(
            set(master["Treatment profile"]),
            {"C2-(Left, Middle, Right)"},
        )
        self.assertEqual(report.iloc[0]["Summary rows loaded"], 1)
        self.assertEqual(report.iloc[0]["Rows skipped"], 1)
        self.assertEqual(
            report.iloc[0]["Other treatment profiles skipped"],
            "LUQ-RUQ",
        )

    def test_loader_rejects_files_with_incompatible_headers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "wrong.csv"
            path.write_text("baseline,compare\nA,B\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No valid Phase Summary rows"):
                load_range_csvs([path])

    def test_phase_analysis_outputs_population_statistics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "events.csv"
            self._write_csv(
                path,
                [
                    self._summary("D1", 1, 2),
                    self._summary("D2", 1, 4),
                ],
            )
            master, report = load_range_csvs([path])
            output = Path(temp_dir) / "phase"
            result = run_analysis(master, PHASE_ANALYSIS, output, report)
            with (output / "phase_population_statistics.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))
            master_exists = (output / "master_dataset.csv").is_file()
            report_exists = (output / "input_files.csv").is_file()

        amplitude = next(
            row for row in rows if row["Measurement"] == "Amplitude (mm)"
        )
        self.assertEqual(amplitude["n"], "2")
        self.assertEqual(amplitude["mean"], "3.0")
        self.assertTrue(result["plots"])
        self.assertTrue(master_exists)
        self.assertTrue(report_exists)

    def test_all_analyses_compare_fps_groups_and_plot_device_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "fps-events.csv"
            rows = []
            for device, fps, amplitude in (
                ("L1", "165", 1),
                ("L2", "180 FPS", 2),
                ("L3", "200", 3),
                ("L4", "120", 4),
                ("H1", "240 FPS", 11),
                ("H2", "240", 12),
                ("H3", "300", 13),
                ("H4", "240", 14),
            ):
                rows.append(
                    {
                        **self._summary(device, 1, amplitude),
                        "FPS": fps,
                    }
                )
            self._write_csv(path, rows)
            master, report = load_range_csvs([path])
            output = Path(temp_dir) / "fps-analysis"
            results = run_all_analyses(master, output, report)

            with (
                output
                / "Statisticsoutput"
                / "phase_population_statistics.csv"
            ).open(newline="", encoding="utf-8") as handle:
                phase_rows = list(csv.DictReader(handle))
            with (
                output
                / "Statisticsoutput"
                / "phase_fps_comparisons.csv"
            ).open(newline="", encoding="utf-8") as handle:
                phase_comparisons = list(csv.DictReader(handle))
            with (
                output
                / "Statisticsoutput"
                / "device_level_fps_comparisons.csv"
            ).open(newline="", encoding="utf-8") as handle:
                device_comparisons = list(csv.DictReader(handle))
            with (
                output
                / "Statisticsoutput"
                / "device_variability_fps_comparisons.csv"
            ).open(newline="", encoding="utf-8") as handle:
                variability_comparisons = list(csv.DictReader(handle))
            plots_exist = all(Path(plot).is_file() for plot in results["plots"])
            default_baseline = get_range_row(
                results["comparator_config"],
                "Profile A",
                "phase_population",
                "Amplitude (mm)",
                phase="Phase 1",
            )
            high_fps_baseline = get_range_row(
                results["comparator_config"],
                "Profile A",
                "phase_population",
                "Amplitude (mm)",
                phase="Phase 1",
                fps_group=">200 FPS",
            )

        phase_groups = {
            row["FPS Group"]: row
            for row in phase_rows
            if row["Measurement"] == "Amplitude (mm)"
            and row["Record Type"] == "Phase Summary"
            and row["Vibration"] == "All Vibrations"
        }
        self.assertEqual(phase_groups["<=200 FPS"]["n"], "4")
        self.assertEqual(phase_groups[">200 FPS"]["n"], "4")
        self.assertEqual(phase_groups["All FPS"]["n"], "8")
        amplitude_comparisons = [
            row
            for row in phase_comparisons
            if row["Measurement"] == "Amplitude (mm)"
        ]
        self.assertEqual(len(amplitude_comparisons), 2)
        all_vibration_comparison = next(
            row
            for row in phase_comparisons
            if row["Vibration"] == "All Vibrations"
            and row["Measurement"] == "Amplitude (mm)"
        )
        self.assertEqual(all_vibration_comparison["n A"], "4")
        self.assertEqual(all_vibration_comparison["n B"], "4")
        self.assertEqual(all_vibration_comparison["status"], "Test completed")
        self.assertLess(float(all_vibration_comparison["p-value"]), 0.05)
        self.assertTrue(
            any(
                row["Vibration"] == "All Vibrations"
                and row["Measurement"] == "Amplitude (mm)"
                for row in device_comparisons
            )
        )
        self.assertTrue(
            any(
                row["Vibration"] == "All Vibrations"
                and row["Measurement"] == "Amplitude (mm)"
                for row in variability_comparisons
            )
        )
        self.assertTrue(plots_exist)
        self.assertEqual(default_baseline["row"]["FPS Group"], "All FPS")
        self.assertEqual(high_fps_baseline["row"]["FPS Group"], ">200 FPS")
        self.assertTrue(
            any("device_means_Amplitude" in Path(path).name
                for path in results["analyses"][DEVICE_ANALYSIS]["plots"])
        )
        self.assertEqual(len(results["csv_files"]), 9)

    def test_profile_punctuation_variants_are_combined_in_all_analysis_outputs(self):
        canonical_profile = "C2-(Left, Middle, Right)"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "events.csv"
            self._write_csv(
                path,
                [
                    self._summary("D1", 1, 2, canonical_profile),
                    self._summary("D2", 1, 4, "C2 (Left, Middle, Right)"),
                ],
            )
            master, report = load_range_csvs([path])
            output = Path(temp_dir) / "analysis"
            run_all_analyses(master, output, report)
            statistics_dir = output / "Statisticsoutput"
            output_rows = {}
            for name in (
                "device_variability_statistics.csv",
                "device_level_statistics.csv",
                "phase_population_statistics.csv",
            ):
                with (statistics_dir / name).open(
                    newline="", encoding="utf-8"
                ) as handle:
                    output_rows[name] = list(csv.DictReader(handle))

        for rows in output_rows.values():
            self.assertEqual(
                {row["Treatment profile"] for row in rows},
                {canonical_profile},
            )
        phase_amplitude = next(
            row
            for row in output_rows["phase_population_statistics.csv"]
            if row["Measurement"] == "Amplitude (mm)"
        )
        self.assertEqual(phase_amplitude["n"], "2")

    def test_device_analysis_groups_events_by_device_and_phase(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "events.csv"
            self._write_csv(
                path,
                [
                    self._summary("D1", 1, 2),
                    self._summary("D1", 2, 4),
                    self._summary("D2", 1, 6),
                ],
            )
            master, _ = load_range_csvs([path])
            output = Path(temp_dir) / "device"
            run_analysis(master, DEVICE_ANALYSIS, output)
            with (output / "device_level_statistics.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))

        amplitude_rows = [
            row
            for row in rows
            if row["Measurement"] == "Amplitude (mm)"
            and row["Vibration"] == "All Vibrations"
            and row["Record Type"] == "Phase Summary"
        ]
        self.assertEqual(len(amplitude_rows), 2)
        device_one = next(row for row in amplitude_rows if row["Device number"] == "D1")
        self.assertEqual(device_one["mean"], "3.0")

    def test_variability_compares_per_device_means(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "events.csv"
            self._write_csv(
                path,
                [
                    self._summary("D1", 1, 2),
                    self._summary("D1", 2, 4),
                    self._summary("D1", 3, 6),
                    self._summary("D2", 1, 10),
                ],
            )
            master, _ = load_range_csvs([path])
            output = Path(temp_dir) / "variability"
            run_analysis(master, VARIABILITY_ANALYSIS, output)
            with (output / "device_variability_statistics.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))
            with (output / "device_variability_ranges.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                ranges = list(csv.DictReader(handle))
            with (output / "device_level_statistics.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                device_rows = list(csv.DictReader(handle))

        amplitude = next(
            row
            for row in rows
            if row["Measurement"] == "Amplitude (mm)"
            and row["Vibration"] == "All Vibrations"
            and row["Record Type"] == "Phase Summary"
        )
        device_amplitudes = [
            row
            for row in device_rows
            if row["Measurement"] == "Amplitude (mm)"
            and row["Vibration"] == "All Vibrations"
            and row["Record Type"] == "Phase Summary"
        ]
        # D1 contributes its event mean (4), while D2 contributes its mean (10).
        self.assertEqual(len(device_amplitudes), 2)
        self.assertEqual(
            next(row for row in device_amplitudes if row["Device number"] == "D1")[
                "mean"
            ],
            "4.0",
        )
        self.assertEqual(
            next(row for row in device_amplitudes if row["Device number"] == "D2")[
                "mean"
            ],
            "10.0",
        )
        self.assertEqual(amplitude["n"], "2")
        self.assertEqual(amplitude["mean"], "7.0")
        self.assertEqual(amplitude["std"], "3.0")
        self.assertTrue(
            any(row["Measurement"] == "Amplitude (mm)" for row in ranges)
        )

        vibration_three = next(
            row
            for row in rows
            if row["Measurement"] == "Amplitude (mm)"
            and row["Vibration"] == "Vibration 3"
            and row["Record Type"] == "Phase Summary"
        )
        self.assertEqual(vibration_three["n"], "1")
        self.assertEqual(vibration_three["mean"], "6.0")

    def test_cycle_detail_rows_add_vibration_specific_statistics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "events.csv"
            summary = self._summary("D1", 1, 2)
            detail = {
                **summary,
                "Record Type": "Cycle Detail",
                "Cycle #": "1",
                "Cycle Start (s)": "0.000",
                "Cycle End (s)": "0.500",
                "Duration (s)": "0.500",
                "High Peak (mm)": "3.000",
                "Low Peak (mm)": "-3.000",
                "Peak-to-Peak (mm)": "6.000",
                "Amplitude (mm)": "3.000",
                "Cycle Period (s)": "0.500",
                "Frequency (Hz)": "2.000",
            }
            second_detail = {
                **detail,
                "Cycle #": "2",
                "Cycle Start (s)": "0.500",
                "Cycle End (s)": "1.000",
            }
            self._write_csv(path, [summary, detail, second_detail])
            master, _ = load_range_csvs([path])
            output = Path(temp_dir) / "cycle-statistics"
            run_all_analyses(master, output)

            with (
                output
                / "Statisticsoutput"
                / "phase_population_statistics.csv"
            ).open(
                newline="", encoding="utf-8"
            ) as handle:
                phase_rows = list(csv.DictReader(handle))
            with (
                output
                / "Statisticsoutput"
                / "device_level_statistics.csv"
            ).open(
                newline="", encoding="utf-8"
            ) as handle:
                device_rows = list(csv.DictReader(handle))

        cycle_peak = next(
            row
            for row in phase_rows
            if row["Record Type"] == "Cycle Detail"
            and row["Vibration"] == "Vibration 1"
            and row["Measurement"] == "High Peak (mm)"
        )
        self.assertEqual(cycle_peak["n"], "2")
        self.assertEqual(cycle_peak["mean"], "3.0")
        cycle_starts = [
            row
            for row in phase_rows
            if row["Record Type"] == "Cycle Detail"
            and row["Vibration"] == "Vibration 1"
            and row["Measurement"] == "Cycle Start (s)"
        ]
        cycle_ends = [
            row
            for row in phase_rows
            if row["Record Type"] == "Cycle Detail"
            and row["Vibration"] == "Vibration 1"
            and row["Measurement"] == "Cycle End (s)"
        ]
        self.assertEqual(cycle_starts[0]["n"], "2")
        self.assertEqual(cycle_starts[0]["mean"], "0.25")
        self.assertEqual(cycle_ends[0]["n"], "2")
        self.assertEqual(cycle_ends[0]["mean"], "0.75")
        self.assertTrue(
            any(
                row["Record Type"] == "Cycle Detail"
                and row["Vibration"] == "Vibration 1"
                and row["Measurement"] == "High Peak (mm)"
                for row in device_rows
            )
        )

    def test_cycle_detail_statistics_exclude_repeated_cycle_count(self):
        rows = []
        for device, fps in (
            ("D1", "100"),
            ("D2", "300"),
            ("D3", "100"),
            ("D4", "300"),
        ):
            summary = {**self._summary(device, 1, 2), "FPS": fps}
            rows.append(summary)
            for number in (1, 2, 3):
                rows.append(
                    {
                        **summary,
                        "Record Type": "Cycle Detail",
                        "Cycle #": str(number),
                        "Cycle Start (s)": f"{number - 1:.3f}",
                        "Cycle End (s)": f"{number:.3f}",
                        # the exporter repeats the phase total on each cycle
                        "Cycle Count": "3",
                    }
                )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "events.csv"
            self._write_csv(path, rows)
            master, _ = load_range_csvs([path])
            output = Path(temp_dir) / "out"
            run_all_analyses(master, output)

            def read(folder, name):
                with (output / folder / name).open(
                    newline="", encoding="utf-8"
                ) as handle:
                    return list(csv.DictReader(handle))

            outputs = {
                ("Statisticsoutput", "phase_population_statistics.csv"),
                ("Statisticsoutput", "device_level_statistics.csv"),
                ("Statisticsoutput", "device_variability_statistics.csv"),
                ("Rangesoutput", "phase_population_ranges.csv"),
                ("Rangesoutput", "device_level_ranges.csv"),
                ("Rangesoutput", "device_variability_ranges.csv"),
                ("Statisticsoutput", "phase_fps_comparisons.csv"),
                ("Statisticsoutput", "device_level_fps_comparisons.csv"),
                ("Statisticsoutput", "device_variability_fps_comparisons.csv"),
            }
            for folder, name in sorted(outputs):
                table = read(folder, name)
                cycle_rows = [
                    row for row in table if row["Record Type"] == "Cycle Detail"
                ]
                summary_rows = [
                    row for row in table if row["Record Type"] == "Phase Summary"
                ]
                with self.subTest(file=name):
                    self.assertTrue(cycle_rows)
                    self.assertFalse(
                        [
                            row
                            for row in cycle_rows
                            if row["Measurement"].startswith("Cycle Count")
                        ]
                    )
                    self.assertTrue(
                        [
                            row
                            for row in cycle_rows
                            if row["Measurement"] == "Duration (s)"
                        ]
                    )
                    self.assertTrue(
                        [
                            row
                            for row in summary_rows
                            if row["Measurement"] == "Cycle Count"
                        ]
                    )

            phase_cycle_count = next(
                row
                for row in read("Statisticsoutput", "phase_population_statistics.csv")
                if row["Record Type"] == "Phase Summary"
                and row["Vibration"] == "All Vibrations"
                and row["FPS Group"] == "All FPS"
                and row["Measurement"] == "Cycle Count"
            )
            self.assertEqual(phase_cycle_count["mean"], "4.0")
            exported = read("Input_files", "master_dataset.csv")
            self.assertEqual(
                {
                    row["Cycle Count"]
                    for row in exported
                    if row["Record Type"] == "Cycle Detail"
                },
                {"3"},
            )

    def test_loader_reads_old_and_new_files_and_flag_does_not_change_statistics(self):
        def rows_for(flagged):
            rows = []
            for device in ("D1", "D2"):
                summary = self._summary(device, 1, 2)
                rows.append(summary)
                for number, partial in ((1, "No"), (2, "No"), (3, "Yes")):
                    row = {
                        **summary,
                        "Record Type": "Cycle Detail",
                        "Cycle #": str(number),
                        "Cycle Start (s)": f"{number - 1:.3f}",
                        "Cycle End (s)": f"{number:.3f}",
                        "Duration (s)": "0.500" if partial == "No" else "0.200",
                    }
                    if flagged:
                        row["Partial cycle"] = partial
                    rows.append(row)
            return rows

        old_columns = None
        with tempfile.TemporaryDirectory() as temp_dir:
            old_path = Path(temp_dir) / "old.csv"
            new_path = Path(temp_dir) / "new.csv"
            self._write_csv(old_path, rows_for(False))
            # write the new-format file with the real exporter header
            with new_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=RANGE_EXPORT_COLUMNS)
                writer.writeheader()
                writer.writerows(rows_for(True))
            with old_path.open(newline="", encoding="utf-8") as handle:
                old_columns = csv.DictReader(handle).fieldnames
            old_master, old_report = load_range_csvs([old_path])
            new_master, new_report = load_range_csvs([new_path])
            outputs = {}
            for name, master in (("old", old_master), ("new", new_master)):
                folder = Path(temp_dir) / name
                run_all_analyses(master, folder)
                outputs[name] = {
                    table: (folder / "Statisticsoutput" / table).read_text(
                        encoding="utf-8"
                    )
                    for table in (
                        "phase_population_statistics.csv",
                        "device_level_statistics.csv",
                        "device_variability_statistics.csv",
                    )
                }

        self.assertNotIn("Partial cycle", old_columns)
        self.assertEqual(old_report.iloc[0]["Status"], "Loaded")
        self.assertEqual(new_report.iloc[0]["Status"], "Loaded")
        old_cycles = old_master[old_master["Record Type"] == "Cycle Detail"]
        new_cycles = new_master[new_master["Record Type"] == "Cycle Detail"]
        self.assertEqual(set(old_cycles["Partial cycle"]), {""})
        self.assertEqual(
            list(new_cycles["Partial cycle"]), ["No", "No", "Yes"] * 2
        )
        self.assertEqual(outputs["old"], outputs["new"])

    def test_cycle_timestamps_are_relative_to_first_phase_one_per_source_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_paths = [root / "trial-1.csv", root / "trial-2.csv"]
            rows_by_file = []
            for phase1_start, phase2_start in ((5.0, 8.0), (100.0, 110.0)):
                phase1_summary = self._summary("D1", 1, 2)
                phase2_summary = {
                    **self._summary("D1", 1, 2),
                    "Phase": "Phase 2",
                }
                phase1_cycle = {
                    **phase1_summary,
                    "Record Type": "Cycle Detail",
                    "Cycle #": "1",
                    "Cycle Start (s)": str(phase1_start),
                    "Cycle End (s)": str(phase1_start + 0.5),
                }
                phase2_cycle = {
                    **phase2_summary,
                    "Record Type": "Cycle Detail",
                    "Cycle #": "1",
                    "Cycle Start (s)": str(phase2_start),
                    "Cycle End (s)": str(phase2_start + 1.0),
                }
                rows_by_file.append(
                    [phase1_summary, phase1_cycle, phase2_summary, phase2_cycle]
                )

            for path, rows in zip(input_paths, rows_by_file):
                self._write_csv(path, rows)

            master, _ = load_range_csvs(input_paths)
            output = root / "relative-cycle-times"
            run_all_analyses(master, output)

            with (
                output / "Statisticsoutput" / "device_level_statistics.csv"
            ).open(newline="", encoding="utf-8") as handle:
                device_rows = list(csv.DictReader(handle))

        phase2_start = next(
            row
            for row in device_rows
            if row["Phase"] == "Phase 2"
            and row["Measurement"] == "Cycle Start (s)"
            and row["Record Type"] == "Cycle Detail"
        )
        phase2_end = next(
            row
            for row in device_rows
            if row["Phase"] == "Phase 2"
            and row["Measurement"] == "Cycle End (s)"
            and row["Record Type"] == "Cycle Detail"
        )
        phase1_start = next(
            row
            for row in device_rows
            if row["Phase"] == "Phase 1"
            and row["Measurement"] == "Cycle Start (s)"
            and row["Record Type"] == "Cycle Detail"
        )
        self.assertEqual(phase1_start["mean"], "0.0")
        self.assertEqual(phase2_start["mean"], "6.5")
        self.assertEqual(phase2_end["mean"], "7.5")

    def test_cycle_timestamps_require_a_phase_one_anchor(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "phase-two-only.csv"
            summary = {**self._summary("D1", 1, 2), "Phase": "Phase 2"}
            detail = {
                **summary,
                "Record Type": "Cycle Detail",
                "Cycle #": "1",
                "Cycle Start (s)": "8.0",
                "Cycle End (s)": "9.0",
            }
            self._write_csv(path, [summary, detail])
            master, _ = load_range_csvs([path])

            with self.assertRaisesRegex(ValueError, "no valid Phase 1 cycle start"):
                run_all_analyses(master, Path(temp_dir) / "no-phase-one")

    def test_generic_range_generation_calculates_all_boundaries(self):
        statistics = pd.DataFrame(
            [
                {
                    "Treatment profile": "Profile A",
                    "Phase": "Phase 1",
                    "Measurement": "Amplitude (mm)",
                    "mean": 5.0,
                    "median": 5.0,
                    "std": 3.0,
                    "p05": 1.0,
                    "p95": 9.0,
                    "q25": 2.0,
                    "q75": 8.0,
                    "iqr": 6.0,
                }
            ]
        )

        ranges = generate_ranges(statistics)
        row = ranges.iloc[0]

        self.assertEqual(row["Treatment profile"], "Profile A")
        self.assertEqual(row["Phase"], "Phase 1")
        self.assertEqual(row["Measurement"], "Amplitude (mm)")
        self.assertEqual(row["range_p05_lower"], 1.0)
        self.assertEqual(row["range_p95_upper"], 9.0)
        self.assertEqual(row["range_2sd_lower"], -1.0)
        self.assertEqual(row["range_2sd_upper"], 11.0)
        self.assertEqual(row["range_3sd_lower"], -4.0)
        self.assertEqual(row["range_3sd_upper"], 14.0)
        self.assertEqual(row["range_iqr_lower"], -7.0)
        self.assertEqual(row["range_iqr_upper"], 17.0)
        self.assertIn("mean", ranges.columns)
        self.assertNotIn("Mean", ranges.columns)

    def test_statistics_include_mode_and_preserve_tied_modes(self):
        tied_mode = summarize_values(pd.Series([1.0, 1.0, 2.0, 2.0, 3.0]))
        no_mode = summarize_values(pd.Series([1.0, 2.0, 3.0]))

        self.assertEqual(tied_mode["mode"], "1; 2")
        self.assertAlmostEqual(tied_mode["variance"], 0.7)
        self.assertTrue(pd.isna(no_mode["mode"]))

    def test_all_analyses_share_one_master_with_cycle_details(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "events.csv"
            summary = self._summary("D1", 1, 2)
            detail = {
                **summary,
                "Record Type": "Cycle Detail",
                "Cycle #": "1",
                "Cycle Start (s)": "0.000",
                "Cycle End (s)": "0.500",
                "Duration (s)": "0.500",
                "High Peak (mm)": "2.000",
                "Low Peak (mm)": "-2.000",
                "Peak-to-Peak (mm)": "4.000",
                "Amplitude (mm)": "2.000",
                "Cycle Period (s)": "0.500",
                "Frequency (Hz)": "2.000",
            }
            self._write_csv(path, [summary, detail])
            master, report = load_range_csvs([path])
            output = Path(temp_dir) / "named-analysis"
            results = run_all_analyses(master, output, report)
            with Path(results["comparator_config"]).open(
                encoding="utf-8"
            ) as handle:
                comparator_config = json.load(handle)

            with (output / "Input_files" / "master_dataset.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                master_rows = list(csv.DictReader(handle))
            with (
                output
                / "Statisticsoutput"
                / "phase_population_statistics.csv"
            ).open(
                newline="", encoding="utf-8"
            ) as handle:
                phase_rows = list(csv.DictReader(handle))
            report_exists = (output / "Input_files" / "input_files.csv").is_file()
            range_files_exist = (
                (output / "Rangesoutput" / "phase_population_ranges.csv").is_file(),
                (output / "Rangesoutput" / "device_level_ranges.csv").is_file(),
                (output / "Rangesoutput" / "device_variability_ranges.csv").is_file(),
            )
            mode_columns_exist = []
            for name in (
                "phase_population_statistics.csv",
                "phase_population_ranges.csv",
                "device_level_statistics.csv",
                "device_level_ranges.csv",
                "device_variability_statistics.csv",
                "device_variability_ranges.csv",
            ):
                output_folder = (
                    "Rangesoutput" if name.endswith("_ranges.csv")
                    else "Statisticsoutput"
                )
                with (output / output_folder / name).open(
                    newline="", encoding="utf-8"
                ) as handle:
                    mode_columns_exist.append(
                        "mode" in csv.DictReader(handle).fieldnames
                    )
            output_folders = {
                path.name for path in output.iterdir() if path.is_dir()
            }

        self.assertEqual(len(master_rows), 2)
        self.assertEqual(
            list(master_rows[0]),
            [*RANGE_EXPORT_COLUMNS, "Source File"],
        )
        self.assertEqual(master_rows[1]["Record Type"], "Cycle Detail")
        self.assertEqual(master_rows[1]["Cycle Start (s)"], "0.000")
        self.assertEqual(master_rows[1]["Source File"], "events.csv")
        self.assertEqual(
            next(
                row for row in phase_rows
                if row["Measurement"] == "Amplitude (mm)"
            )["n"],
            "1",
        )
        self.assertEqual(set(results["analyses"]), {
            PHASE_ANALYSIS,
            DEVICE_ANALYSIS,
            VARIABILITY_ANALYSIS,
        })
        self.assertEqual(len(results["csv_files"]), 9)
        self.assertTrue(report_exists)
        self.assertTrue(all(range_files_exist))
        self.assertTrue(all(mode_columns_exist))
        self.assertEqual(
            output_folders,
            {"Input_files", "Rangesoutput", "Statisticsoutput", "visualization"},
        )
        self.assertEqual(
            comparator_config["comparison_settings"],
            {
                "decision_method": "normalized_deviation",
                "warning_sd": 1.0,
                "review_sd": 2.0,
                "failure_sd": 3.0,
            },
        )
        profile_config = comparator_config["treatment_profiles"]["Profile A"]
        self.assertEqual(
            profile_config["baseline_ranges"]["phase_population"],
            "Rangesoutput/phase_population_ranges.csv",
        )
        self.assertEqual(profile_config["range_selection_method"], "p5_p95")
        self.assertIn(
            "Cycle Start (s)",
            profile_config["enabled_measurements"]["phase_population"],
        )
        self.assertTrue(
            profile_config["enabled_phase_measurements"]["phase_population"][
                "Phase 1"
            ]["Amplitude (mm)"]
        )
        expected_plot_folders = {
            PHASE_ANALYSIS: "phase_analysis",
            DEVICE_ANALYSIS: "device_level_analysis",
            VARIABILITY_ANALYSIS: "device_variability_analysis",
        }
        for analysis, folder in expected_plot_folders.items():
            plot_paths = results["analyses"][analysis]["plots"]
            self.assertTrue(plot_paths)
            self.assertTrue(
                all(Path(path).parent.name == folder for path in plot_paths)
            )
            self.assertTrue(
                all(
                    Path(path).parent.parent.name == "visualization"
                    for path in plot_paths
                )
            )
