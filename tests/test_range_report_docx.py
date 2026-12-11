"""Content of the range-export engineering report (.docx), synthetic data only."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.append(str(Path(__file__).resolve().parents[1] / "app"))
sys.path.append(str(Path(__file__).resolve().parent))

from docx import Document

from analysis.comparator import (
    FAIL_P_VALUE,
    MIN_POPULATION_DEVICES,
    REVIEW_P_VALUE,
    load_range_comparison_csv,
)
from analysis.loader import load_range_csvs
from analysis.runner import run_all_analyses
from windows import report_export
from windows.comparisonreport import range_comparison_report
from windows.range_report_docx import (
    MAX_FLAGGED_POINTS_PER_LEVEL,
    save_range_reports,
)
from test_comparison_output import PROFILE, _cycle_rows, _write_range_csv

LEVELS = ("Phase-level", "Device-level", "Device-variability")


def _level(verdict, scored=100, outside=10, expected=0.10, p_value=0.5,
           reasons=(), inconclusive=0, checked=None, method="p5_p95"):
    return {
        "verdict": verdict,
        "method": method,
        "checked": checked if checked is not None else scored + inconclusive,
        "scored": scored,
        "outside": outside,
        "outside_rate": outside / scored if scored else None,
        "expected_rate": expected,
        "p_value": p_value if scored else None,
        "cluster_icc": 0.2,
        "test": "beta-binomial",
        "inconclusive": inconclusive,
        "inconclusive_reasons": list(reasons),
        "out_of_range_points": [],
    }


def _summary(label, level):
    return {
        "analysis": label,
        "severity": level["verdict"],
        "level": level,
        "comparison_settings": {
            "warning_sd": 1.0, "review_sd": 2.0, "failure_sd": 3.0,
        },
    }


def _row(level, phase, measurement, observed, low, high, deviation,
         severity="REVIEW", inside="no", note="", vibration="Vibration 1",
         cycle=1, record_type="Cycle Detail"):
    return {
        "Analysis level": level, "Treatment profile": PROFILE,
        "Device number": "D1", "Phase": phase, "Vibration": vibration,
        "Record type": record_type, "Cycle #": cycle,
        "Cycle start (s)": 1.0, "Cycle end (s)": 1.1,
        "Measurement": measurement, "Unit": "mm", "Observed": observed,
        "Observed n": 1, "Reference mean": 0.2, "Reference SD": 0.05,
        "Reference n": 60, "Range low": low, "Range high": high,
        "Inside range": inside, "Deviation (SD)": deviation,
        "Severity": severity, "Note": note,
    }


def _texts(document):
    paragraphs = [p.text for p in document.paragraphs]
    cells = [
        cell.text for table in document.tables
        for row in table.rows for cell in row.cells
    ]
    return paragraphs, cells


def _headings(document):
    return [p.text for p in document.paragraphs if p.style.name.startswith("Heading")]


class _Reports(unittest.TestCase):
    def render(self, summaries, rows, assessment, coverage=None, **kwargs):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "r.docx"
        client = Path(temp.name) / "r_CLIENT.docx"
        save_range_reports(
            str(path), str(client), "baseline-x", "D1_ranges",
            {"Device number": "D1", "Treatment profile": PROFILE,
             "Date": "2026-12-08", "Comparator baseline": "/x/config.json",
             "Comparison CSV": "/x/D1_ranges.csv"},
            assessment, summaries, rows, coverage=coverage,
            run_info={"Comparison device number(s)": "D1",
                      "Comparison FPS": "240"},
            **kwargs,
        )
        return Document(str(path)), Document(str(client))


class SyntheticReportTests(_Reports):
    coverage = {
        "baseline_devices": 12, "baseline_device_numbers": ["D"] * 12,
        "comparison_devices": ["D1"],
        "comparison_device_in_baseline": {"D1": False},
        "fps_group": "All FPS", "minimum_devices": MIN_POPULATION_DEVICES,
    }

    def test_normal_report_has_engineering_structure_and_appendix(self):
        summaries = [_summary(label, _level("NORMAL")) for label in LEVELS]
        internal, _client = self.render(summaries, [], "NORMAL", self.coverage)
        headings = _headings(internal)
        for expected in (
            "1. Summary", "2. Test identification", "3. Results by analysis level",
            "4. Flagged points", "5. Coverage and inconclusive points",
            "6. Conclusion and limitations",
        ):
            self.assertIn(expected, headings)
        self.assertTrue(any(h.startswith("Appendix A") for h in headings))
        paragraphs, cells = _texts(internal)
        self.assertIn("NORMAL", cells)
        self.assertIn("OVERALL ASSESSMENT", cells)
        self.assertTrue(any(p.startswith("Coverage:") for p in paragraphs))
        for label in LEVELS:
            self.assertIn(label, cells)
        self.assertIn("baseline-x", cells)
        self.assertIn("D1_ranges", cells)
        self.assertIn("P05-P95", cells)
        self.assertIn("2026-12-08", cells)

    def test_phase_table_lists_phases_one_to_three(self):
        rows = [
            _row("Phase-level", f"Phase {n}", "Amplitude (mm)", 0.2, 0.1, 0.3,
                 0.1, "NORMAL", "yes")
            for n in (1, 2, 3)
        ] + [_row("Phase-level", "Phase 2", "Amplitude (mm)", 0.9, 0.1, 0.3, 4.0)]
        summaries = [_summary(label, _level("NORMAL")) for label in LEVELS]
        internal, _client = self.render(summaries, rows, "NORMAL")
        table = next(
            t for t in internal.tables
            if [c.text for c in t.rows[0].cells][1:] == ["Phase 1", "Phase 2", "Phase 3"]
        )
        phase_level = [c.text for c in table.rows[1].cells]
        self.assertEqual(phase_level[0], "Phase-level")
        self.assertEqual(phase_level[1], "0/1 (0.0%)")
        self.assertEqual(phase_level[2], "1/2 (50.0%)")

    def test_flagged_points_sorted_by_deviation_and_capped(self):
        rows = [
            _row("Phase-level", "Phase 1", f"M{index}", 1.0 + index, 0.1, 0.3,
                 1.5 + index / 10, cycle=index)
            for index in range(MAX_FLAGGED_POINTS_PER_LEVEL + 5)
        ]
        level = _level("FAIL CANDIDATE", scored=200, outside=len(rows), p_value=1e-6)
        summaries = [_summary("Phase-level", level),
                     _summary("Device-level", _level("NORMAL")),
                     _summary("Device-variability", _level("NORMAL"))]
        internal, client = self.render(summaries, rows, "FAIL CANDIDATE")
        paragraphs, _cells = _texts(internal)
        self.assertTrue(
            any(f"{len(rows)} values outside the acceptance range" in p
                and f"the {MAX_FLAGGED_POINTS_PER_LEVEL} largest" in p
                for p in paragraphs)
        )
        table = next(t for t in internal.tables if t.rows[0].cells[0].text == "Phase"
                     and t.rows[0].cells[3].text == "Measurement")
        self.assertEqual(len(table.rows) - 1, MAX_FLAGGED_POINTS_PER_LEVEL)
        measurements = [r.cells[3].text for r in table.rows[1:]]
        self.assertEqual(measurements[0], f"M{len(rows) - 1}")
        deviations = [float(r.cells[7].text) for r in table.rows[1:]]
        self.assertEqual(deviations, sorted(deviations, reverse=True))
        self.assertEqual(table.rows[1].cells[8].text, "REVIEW")
        client_paragraphs, client_cells = _texts(client)
        self.assertNotIn(f"M{len(rows) - 1}", client_cells)

    def test_reason_names_the_level_that_drives_the_verdict(self):
        review = _level("REVIEW", scored=96, outside=25, p_value=0.005)
        summaries = [_summary("Phase-level", _level("NORMAL")),
                     _summary("Device-level", _level("NORMAL")),
                     _summary("Device-variability", review)]
        internal, _client = self.render(summaries, [], "REVIEW", self.coverage)
        paragraphs, _cells = _texts(internal)
        reason = next(p for p in paragraphs if p.startswith("Device-variability is REVIEW"))
        self.assertIn("25 of 96", reason)
        self.assertIn("P05-P95", reason)
        self.assertIn("0.005", reason)

    def test_inconclusive_reason_and_counts_are_reported(self):
        reasons = ["Baseline has 1 device (< 5 required)."]
        level = _level("INCONCLUSIVE", scored=0, outside=0, reasons=reasons,
                       inconclusive=24, checked=24)
        summaries = [_summary(label, level) for label in LEVELS]
        rows = [
            _row("Device-level", "Phase 1", "Amplitude (mm)", 0.2, None, None,
                 None, "INCONCLUSIVE", "", reasons[0], "All Vibrations", "",
                 "Phase Summary")
        ]
        coverage = dict(self.coverage, baseline_devices=1)
        internal, client = self.render(summaries, rows, "INCONCLUSIVE", coverage)
        paragraphs, cells = _texts(internal)
        self.assertIn("INCONCLUSIVE", cells)
        self.assertTrue(any("< 5 required" in p for p in paragraphs))
        self.assertIn("Baseline has 1 device (< 5 required).", cells)
        self.assertTrue(any("0 of 24" in p or "24 of 24" in p for p in paragraphs))
        self.assertTrue(any("The baseline holds 1 device" in p for p in paragraphs))

    def test_client_report_is_summary_only(self):
        rows = [_row("Phase-level", "Phase 1", "Amplitude (mm)", 0.9, 0.1, 0.3, 4.0)]
        summaries = [_summary("Phase-level", _level("REVIEW", p_value=0.01)),
                     _summary("Device-level", _level("NORMAL")),
                     _summary("Device-variability", _level("NORMAL"))]
        internal, client = self.render(summaries, rows, "REVIEW", self.coverage)
        headings = _headings(client)
        self.assertIn("1. Summary", headings)
        self.assertIn("3. Results by analysis level", headings)
        self.assertFalse([h for h in headings if "Flagged" in h or "Appendix" in h])
        paragraphs, cells = _texts(client)
        self.assertIn("REVIEW", cells)
        self.assertNotIn("Amplitude (mm)", cells)
        self.assertFalse(any("beta-binomial" in p for p in paragraphs))
        self.assertEqual(len(client.inline_shapes), 0)
        self.assertEqual(len(internal.inline_shapes), 1)
        self.assertLess(len(client.tables), len(internal.tables))
        # No tall box-plot pages: one compact figure at most, internal only.
        self.assertLessEqual(internal.inline_shapes[0].height.inches, 2.5)

    def test_appendix_quotes_the_scoring_constants(self):
        summaries = [_summary(label, _level("NORMAL")) for label in LEVELS]
        internal, _client = self.render(summaries, [], "NORMAL")
        paragraphs, cells = _texts(internal)
        start = next(i for i, p in enumerate(internal.paragraphs)
                     if p.text.startswith("Appendix A"))
        appendix = "\n".join(p.text for p in internal.paragraphs[start:]) + "\n".join(cells)
        for expected in (
            "A.1", "A.2", "A.3", "A.4", "A.5", "A.6", "sample SD",
            "beta-binomial", "intraclass correlation", "P05-P95", "mean ± 1 SD",
            "mean ± 2 SD", f"p < {FAIL_P_VALUE:g}", f"p < {REVIEW_P_VALUE:g}",
            f"fewer than {MIN_POPULATION_DEVICES} baseline devices",
            "NORMAL < REVIEW < INCONCLUSIVE < FAIL CANDIDATE",
            "do not set the level verdict",
        ):
            self.assertIn(expected, appendix)

    def test_missing_optional_metadata_does_not_break_the_report(self):
        summaries = [_summary(label, _level("NORMAL")) for label in LEVELS]
        internal, client = self.render(summaries, [], "NORMAL", coverage=None)
        paragraphs, _cells = _texts(internal)
        self.assertTrue(any("Baseline coverage could not be read" in p for p in paragraphs))


class PipelineReportTests(unittest.TestCase):
    """Docx figures equal the JSON/CSV written by the same export."""

    @classmethod
    def _export(cls, root, devices):
        paths = []
        for index, device in enumerate(devices):
            path = root / f"{device}_ranges.csv"
            _write_range_csv(path, _cycle_rows(device, 0.02 * index))
            paths.append(path)
        master, report = load_range_csvs(paths, treatment_profile=PROFILE)
        with mock.patch.multiple(
            "analysis.runner",
            save_group_dotplots=mock.Mock(return_value=[]),
            save_device_mean_plots=mock.Mock(return_value=[]),
            save_device_level_cv_plots=mock.Mock(return_value=[]),
            save_device_variability_cv_plots=mock.Mock(return_value=[]),
        ):
            outputs = run_all_analyses(master, root / "baseline", file_report=report)
        comparison = load_range_comparison_csv(paths[0], PROFILE)

        class Window:
            pass

        window = Window()
        window._comparison_range_df = comparison
        selection = {
            "config_path": outputs["comparator_config"],
            "treatment_profile": PROFILE, "range_selection_method": "p5_p95",
            "comparison_csv": str(paths[0]), "comparison_format": "range_export",
        }
        metadata = {"Device number": devices[0], "Treatment profile": PROFILE}
        report_path = root / "out" / "report.docx"
        with mock.patch.object(
            range_comparison_report, "QMessageBox"
        ) as box:
            report_export._save_range_export_report(
                window,
                str(report_path),
                metadata,
                selection,
                message_box=box,
            )
        assert [c[0] for c in box.method_calls] == ["information"], box.method_calls
        with open(report_path.with_suffix(".json"), encoding="utf-8") as handle:
            data = json.load(handle)
        return Document(str(report_path)), Document(
            str(report_path.with_name("report_CLIENT.docx"))
        ), data

    def test_docx_matches_json_for_a_conclusive_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            internal, client, data = self._export(
                Path(temp), [f"D{n}" for n in range(1, 7)]
            )
        info = data["run_info"]
        paragraphs, cells = _texts(internal)
        self.assertEqual(info["Assessment"], data["assessment"]["result"])
        banner = next(t for t in internal.tables if t.rows[0].cells[0].text == "OVERALL ASSESSMENT")
        self.assertEqual(banner.rows[0].cells[1].text, info["Assessment"])
        table = next(t for t in internal.tables if t.rows[0].cells[0].text == "Analysis level"
                     and t.rows[0].cells[1].text == "Compared against")
        for row in table.rows[1:]:
            label = row.cells[0].text
            self.assertEqual(row.cells[3].text, info[f"{label} points scored"])
            self.assertEqual(row.cells[4].text, info[f"{label} points outside range"])
            self.assertEqual(row.cells[8].text, info[f"{label} verdict"])
        self.assertEqual(
            {row.cells[0].text for row in table.rows[1:]}, set(LEVELS)
        )
        client_banner = next(t for t in client.tables if t.rows[0].cells[0].text == "OVERALL ASSESSMENT")
        self.assertEqual(client_banner.rows[0].cells[1].text, info["Assessment"])
        self.assertEqual(len(client.inline_shapes), 0)

    def test_three_device_baseline_is_inconclusive_with_reason(self):
        with tempfile.TemporaryDirectory() as temp:
            internal, _client, data = self._export(Path(temp), ["D1", "D2", "D3"])
        self.assertEqual(data["run_info"]["Assessment"], "INCONCLUSIVE")
        paragraphs, cells = _texts(internal)
        self.assertIn("INCONCLUSIVE", cells)
        self.assertTrue(any("< 5 required" in p for p in paragraphs))
        self.assertTrue(any("The baseline holds 3 devices" in p for p in paragraphs))


if __name__ == "__main__":
    unittest.main()
