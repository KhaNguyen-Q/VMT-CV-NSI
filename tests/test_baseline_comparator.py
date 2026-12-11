import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.analysis.baseline_registry import (
    get_profile_baselines,
    register_baseline,
)
from app.analysis.comparator import compare_observed_value
from app.analysis.comparator import (
    available_comparison_profiles,
    detect_comparison_csv_format,
    load_range_comparison_csv,
)
from app.windows.NSIReportformat import save_report_json, save_reports
from app.windows.range_csv_export import RANGE_EXPORT_COLUMNS
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from windows.report_export import _range_export_report_sections


class BaselineComparatorTests(unittest.TestCase):
    def test_save_reports_accepts_plot_bytes(self):
        from docx import Document
        from io import BytesIO
        from matplotlib.figure import Figure

        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "report.docx"
            client_path = Path(temp_dir) / "report_CLIENT.docx"
            plot = BytesIO()
            Figure().savefig(plot, format="png")
            plot_bytes = plot.getvalue()
            sections = [
                (
                    "Phase 1",
                    [("Amplitude", "1.0", "1.0")],
                    [],
                    plot_bytes,
                    plot_bytes,
                    None,
                )
            ]

            save_reports(
                report_path,
                client_path,
                "baseline",
                "comparison",
                None,
                "PASS",
                ["Assessment passed."],
                "Assessment passed.",
                sections,
                {},
            )

            self.assertEqual(len(Document(report_path).inline_shapes), 1)
            self.assertEqual(len(Document(client_path).inline_shapes), 1)

    def _create_analysis_run(self, root):
        root = Path(root)
        ranges_dir = root / "Rangesoutput"
        ranges_dir.mkdir(parents=True)
        rows = [
            {
                "Treatment profile": "C2-(Left, Middle, Right)",
                "Phase": "Phase 1",
                "Record Type": "Phase Summary",
                "Vibration": "All Vibrations",
                "Measurement": "Amplitude (mm)",
                "min": "2.0",
                "q25": "2.0",
                "median": "2.0",
                "mean": "2.0",
                "std": "0.5",
                "variance": "0.25",
                "q75": "2.0",
                "max": "2.0",
                "range_p05_lower": "1.0",
                "range_p95_upper": "3.0",
                "range_2sd_lower": "0.5",
                "range_2sd_upper": "3.5",
                "range_3sd_lower": "0.0",
                "range_3sd_upper": "4.0",
                "range_iqr_lower": "0.8",
                "range_iqr_upper": "3.2",
            }
        ]
        import csv

        range_paths = {
            "phase_population": ("phase_population_ranges.csv", rows),
            "device_level": (
                "device_level_ranges.csv",
                [
                    {
                        **rows[0],
                        "Device number": "D1",
                        "mean": "5.0",
                        "std": "1.0",
                        "variance": "1.0",
                        "range_p05_lower": "4.0",
                        "range_p95_upper": "6.0",
                    },
                    {
                        **rows[0],
                        "Device number": "D2",
                        "mean": "10.0",
                        "std": "1.0",
                        "variance": "1.0",
                        "range_p05_lower": "9.0",
                        "range_p95_upper": "11.0",
                    },
                ],
            ),
            "device_variability": (
                "device_variability_ranges.csv",
                [
                    {
                        **rows[0],
                        "mean": "7.5",
                        "std": "2.5",
                        "variance": "6.25",
                        "range_p05_lower": "4.0",
                        "range_p95_upper": "6.0",
                    },
                    *[
                        {
                            **rows[0],
                            "Measurement": f"Amplitude (mm) - {suffix}",
                            "mean": mean,
                            "std": std,
                            "variance": variance,
                            "range_p05_lower": str(float(mean) - 2 * float(std)),
                            "range_p95_upper": str(float(mean) + 2 * float(std)),
                        }
                        for suffix, mean, std, variance in (
                            ("SD", "1.41421356237", "1.0", "1.0"),
                            ("Variance", "2.0", "1.0", "1.0"),
                            ("IQR", "0.5", "0.5", "0.25"),
                            ("CV%", "28.2842712475", "1.0", "1.0"),
                        )
                    ],
                ],
            ),
        }
        for filename, range_rows in range_paths.values():
            with (ranges_dir / filename).open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=range_rows[0].keys())
                writer.writeheader()
                writer.writerows(range_rows)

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
                        "C2-(Left, Middle, Right)": {
                            "baseline_ranges": {
                                analysis: f"Rangesoutput/{filename}"
                                for analysis, (filename, _range_rows)
                                in range_paths.items()
                            },
                            "enabled_analyses": {
                                analysis: True for analysis in range_paths
                            },
                            "enabled_measurements": {
                                analysis: ["Amplitude (mm)"]
                                for analysis in range_paths
                            },
                            "range_selection_method": "p5_p95",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        return config_path

    def test_register_and_resolve_profile_baseline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = self._create_analysis_run(root / "C2Baseline")
            registry_path = root / "baseline_references.json"
            register_baseline(
                "C2 (Left, Middle, Right)",
                config_path,
                run_name="C2 baseline",
                set_default=True,
                path=registry_path,
            )
            default, available = get_profile_baselines(
                "C2-(Left, Middle, Right)",
                path=registry_path,
            )

        self.assertEqual(Path(default).resolve(), config_path.resolve())
        self.assertEqual(len(available), 1)

    def test_compare_observed_value_uses_selected_range_method(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._create_analysis_run(Path(temp_dir) / "C2Baseline")
            inside = compare_observed_value(
                config_path,
                "C2-(Left, Middle, Right)",
                "phase_population",
                "Amplitude (mm)",
                2.5,
                phase="Phase 1",
                range_selection_method="p5_p95",
            )
            outside = compare_observed_value(
                config_path,
                "C2-(Left, Middle, Right)",
                "phase_population",
                "Amplitude (mm)",
                5.0,
                phase="Phase 1",
                range_selection_method="3sd",
            )

        self.assertEqual(inside["severity"], "WARNING")
        self.assertEqual(inside["deviation_sd"], 1.0)
        self.assertEqual(outside["severity"], "FAIL CANDIDATE")
        self.assertEqual(outside["deviation_sd"], 6.0)

    def test_detects_and_loads_profile_filtered_exported_ranges(self):
        import csv

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "comparison_ranges.csv"
            rows = []
            for profile, device, amplitude in (
                ("C2-(Left, Middle, Right)", "D1", "2.0"),
                ("C2-(Left, Middle, Right)", "D2", "4.0"),
                ("T1-(Left, Middle, Right)", "D3", "6.0"),
            ):
                row = {column: "" for column in RANGE_EXPORT_COLUMNS}
                row.update(
                    {
                        "Vibration": "Vibration 1",
                        "Phase": "Phase 1",
                        "Record Type": "Phase Summary",
                        "Duration (s)": "2",
                        "High Peak (mm)": amplitude,
                        "Low Peak (mm)": "0",
                        "Peak-to-Peak (mm)": amplitude,
                        "Amplitude (mm)": amplitude,
                        "Cycle Period (s)": "0.5",
                        "Frequency (Hz)": "2",
                        "Cycle Count": "4",
                        "Device number": device,
                        "Treatment profile": profile,
                    }
                )
                rows.append(row)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=RANGE_EXPORT_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

            input_format = detect_comparison_csv_format(path)
            profiles = available_comparison_profiles(path)
            selected = load_range_comparison_csv(
                path,
                "C2 (Left, Middle, Right)",
            )

        self.assertEqual(input_format, "range_export")
        self.assertEqual(
            profiles,
            ["C2-(Left, Middle, Right)", "T1-(Left, Middle, Right)"],
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual(
            set(selected["Treatment profile"]),
            {"C2-(Left, Middle, Right)"},
        )

    def test_exported_range_report_compares_all_range_outputs(self):
        import pandas as pd
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._create_analysis_run(Path(temp_dir) / "C2Baseline")
            comparison = pd.DataFrame(
                [
                    {
                        "Treatment profile": "C2-(Left, Middle, Right)",
                        "Vibration": "All Vibrations",
                        "Phase": "Phase 1",
                        "Record Type": "Phase Summary",
                        "Device number": "D1",
                        "Duration (s)": "",
                        "High Peak (mm)": "",
                        "Low Peak (mm)": "",
                        "Peak-to-Peak (mm)": "",
                        "Amplitude (mm)": "4.0",
                        "Cycle Period (s)": "",
                        "Frequency (Hz)": "",
                        "Cycle Count": "",
                    },
                    {
                        "Treatment profile": "C2-(Left, Middle, Right)",
                        "Vibration": "All Vibrations",
                        "Phase": "Phase 1",
                        "Record Type": "Phase Summary",
                        "Device number": "D1",
                        "Duration (s)": "",
                        "High Peak (mm)": "",
                        "Low Peak (mm)": "",
                        "Peak-to-Peak (mm)": "",
                        "Amplitude (mm)": "6.0",
                        "Cycle Period (s)": "",
                        "Frequency (Hz)": "",
                        "Cycle Count": "",
                    },
                    {
                        "Treatment profile": "C2-(Left, Middle, Right)",
                        "Vibration": "All Vibrations",
                        "Phase": "Phase 1",
                        "Record Type": "Phase Summary",
                        "Device number": "D2",
                        "Duration (s)": "",
                        "High Peak (mm)": "",
                        "Low Peak (mm)": "",
                        "Peak-to-Peak (mm)": "",
                        "Amplitude (mm)": "10.0",
                        "Cycle Period (s)": "",
                        "Frequency (Hz)": "",
                        "Cycle Count": "",
                    },
                ]
            )
            window = SimpleNamespace(_comparison_range_df=comparison)
            sections, statuses = _range_export_report_sections(
                window,
                {
                    "config_path": str(config_path),
                    "treatment_profile": "C2-(Left, Middle, Right)",
                    "range_selection_method": "p5_p95",
                },
            )

        self.assertEqual(
            [section[0] for section in sections],
            [
                "Phase-level summary",
                "Device-level summary",
                "Device-variability summary",
            ],
        )
        phase_row = next(
            row
            for row in sections[0][1]
            if row[0].endswith("Amplitude (mm)")
        )
        device_row = next(
            row
            for row in sections[1][1]
            if row[0].endswith("Amplitude (mm)")
        )
        variability_row = next(
            row
            for row in sections[2][1]
            if row[0].endswith("Amplitude (mm) - SD")
        )
        self.assertEqual(phase_row[1], "3")
        self.assertIn("INCONCLUSIVE", phase_row[2])
        self.assertIn("3 inconclusive", phase_row[2])
        self.assertEqual(device_row[1], "2")
        self.assertIn("INCONCLUSIVE", device_row[2])
        self.assertIn("2 inconclusive", device_row[2])
        self.assertEqual(variability_row[1], "1")
        self.assertIn("INCONCLUSIVE", variability_row[2])
        self.assertIn("1 inconclusive", variability_row[2])
        self.assertEqual(statuses.count("INCONCLUSIVE"), 8)
        self.assertTrue(all(section[3] is None for section in sections))

    def test_range_report_uses_acceptable_range_schema_and_assessment_copy(self):
        import csv as csv_module

        from docx import Document
        from windows.report_export import (
            _range_export_boxplot_figure,
            _write_range_comparison_csv,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report_path = root / "report.docx"
            client_path = root / "report_CLIENT.docx"
            json_path = root / "report.json"
            csv_path = root / "report.csv"
            plot = _range_export_boxplot_figure(
                [
                    {
                        "measurement": "Amplitude (mm)",
                        "baseline_statistics": {
                            "min": 1.0,
                            "q25": 1.5,
                            "median": 2.0,
                            "q75": 2.5,
                            "max": 3.0,
                        },
                        "comparison_values": [1.5, 2.0, 2.5],
                        "phase": "Phase 1",
                        "vibration": "All Vibrations",
                        "device": None,
                    }
                ]
            )
            sections = [
                (
                    "Phase-level summary",
                    [("Amplitude (mm)", "1", "1 pass; 0 fail; 0 inconclusive")],
                    [],
                    plot,
                    plot,
                    None,
                )
            ]
            save_reports(
                report_path,
                client_path,
                "baseline",
                "comparison",
                None,
                "PASS",
                ["Every comparison is within range."],
                "All values are within configured acceptable ranges.",
                sections,
                {},
                range_comparison=True,
                range_summary=True,
            )
            save_report_json(
                json_path,
                "baseline",
                "comparison",
                None,
                {},
                "PASS",
                ["Every comparison is within range."],
                "All values are within configured acceptable ranges.",
                sections,
                range_comparison=True,
                range_summary=True,
            )
            _write_range_comparison_csv(
                csv_path,
                [
                    {
                        "Analysis level": "Device-level",
                        "Treatment profile": "C2",
                        "Device number": "D1",
                        "Phase": "Phase 1",
                        "Vibration": "Vibration 1",
                        "Record type": "Phase Summary",
                        "Cycle #": "",
                        "Cycle start (s)": "",
                        "Cycle end (s)": "",
                        "Measurement": "Amplitude (mm)",
                        "Unit": "mm",
                        "Observed": 2.0,
                        "Observed n": 3,
                        "Reference mean": 2.0,
                        "Reference SD": 1.0,
                        "Reference n": 3,
                        "Range low": 1.0,
                        "Range high": 3.0,
                        "Range method": "p5_p95",
                        "Inside range": "yes",
                        "Deviation (SD)": 0.0,
                        "Severity": "NORMAL",
                        "Note": "",
                    }
                ],
            )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            document = Document(report_path)
            with csv_path.open(newline="", encoding="utf-8-sig") as handle:
                csv_reader = csv_module.DictReader(handle)
                csv_rows = list(csv_reader)

        self.assertEqual(len(csv_reader.fieldnames), len(set(csv_reader.fieldnames)))
        self.assertEqual(csv_rows[0]["Device number"], "D1")
        self.assertEqual(csv_rows[0]["Analysis level"], "Device-level")
        self.assertNotIn("Report Device number", csv_reader.fieldnames)
        self.assertEqual(csv_rows[0]["Severity"], "NORMAL")
        self.assertEqual(
            payload["excel_table"]["columns"][:4],
            ["Analysis", "Measurement", "Values checked", "Outcome summary"],
        )
        self.assertIn("analysis", payload["sections"][0])
        self.assertNotIn("phase", payload["sections"][0])
        self.assertEqual(
            [cell.text for cell in document.tables[1].rows[0].cells],
            ["Measurement", "Values checked", "Outcome summary"],
        )
        paragraphs = "\n".join(paragraph.text for paragraph in document.paragraphs)
        self.assertIn("selected acceptance range", paragraphs)
        self.assertNotIn("Phase 1 and Phase 2 only", paragraphs)
        self.assertEqual(len(document.inline_shapes), 1)

    def test_comparator_keeps_cycle_context_and_scores_each_cycle(self):
        import csv
        import pandas as pd
        from types import SimpleNamespace

        from windows.report_export import _range_export_report_data

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._create_analysis_run(Path(temp_dir) / "C2Baseline")
            phase_ranges = Path(config_path).parent / "Rangesoutput" / "phase_population_ranges.csv"
            with phase_ranges.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                fieldnames = reader.fieldnames
                rows = list(reader)
            cycle_baseline = dict(rows[0])
            cycle_baseline["Record Type"] = "Cycle Detail"
            rows.append(cycle_baseline)
            with phase_ranges.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

            comparison = pd.DataFrame(
                [
                    {
                        "Treatment profile": "C2-(Left, Middle, Right)",
                        "Vibration": "Vibration 1",
                        "Phase": "Phase 1",
                        "Record Type": "Cycle Detail",
                        "Device number": "D1",
                        "Cycle #": "7",
                        "Cycle Start (s)": "1.25",
                        "Cycle End (s)": "1.75",
                        "Amplitude (mm)": "2.5",
                    }
                ]
            )
            window = SimpleNamespace(_comparison_range_df=comparison)
            _summary, details, _statuses, csv_rows, _summaries = (
                _range_export_report_data(
                    window,
                    {
                        "config_path": str(config_path),
                        "treatment_profile": "C2-(Left, Middle, Right)",
                        "range_selection_method": "p5_p95",
                    },
                )
            )
        cycle_row = next(
            row
            for row in csv_rows
            if row["Record type"] == "Cycle Detail"
            and row["Analysis level"] == "Phase-level"
            and row["Measurement"] == "Amplitude (mm)"
            and row["Vibration"] == "Vibration 1"
        )
        self.assertEqual(cycle_row["Cycle #"], "7")
        self.assertEqual(cycle_row["Cycle start (s)"], "1.25")
        self.assertEqual(cycle_row["Cycle end (s)"], "1.75")
        self.assertEqual(cycle_row["Severity"], "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
