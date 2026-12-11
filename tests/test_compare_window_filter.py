import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from PyQt5.QtWidgets import QApplication, QMessageBox

from automation.detection_profiles import default_treatment_profiles
from windows.comparisonreport import ReportExportButton
from windows.compare_window import CompareWindow

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


class CompareWindowFilterTests(unittest.TestCase):
    def _window(self):
        with mock.patch(
            "windows.compare_window.load_treatment_profiles",
            return_value=default_treatment_profiles(),
        ):
            window = CompareWindow()
        self.addCleanup(window.close)
        return window

    def test_report_export_button_invokes_injected_callable(self):
        window = self._window()
        calls = []
        button = ReportExportButton(window, exporter=calls.append)
        self.addCleanup(button.deleteLater)

        button.export_report()

        self.assertEqual(calls, [window])

    def test_auto_detect_and_baseline_plot_are_limited_to_blue_bounds(self):
        window = self._window()
        times = np.arange(0.0, 10.5, 0.5)
        positions = np.sin(times)
        extrema = [
            {"time_s": 2.5, "label": "top"},
            {"time_s": 3.0, "label": "bottom"},
            {"time_s": 4.0, "label": "top"},
            {"time_s": 6.0, "label": "bottom"},
            {"time_s": 6.5, "label": "top"},
        ]
        window._baseline = {
            "time_s": times,
            "px": positions,
            "mm": np.full(times.size, np.nan),
            "extrema_only": False,
        }
        window._baseline_extrema = {"rows": extrema}
        window._phase_region = SimpleNamespace(
            getRegion=lambda: (3.0, 6.0)
        )
        window.limit_auto_detect_check.setChecked(True)
        detection_result = SimpleNamespace(
            phase_ranges=[
                {
                    "label": "Phase 1",
                    "start_s": 2.0,
                    "end_s": 8.0,
                    "expected_cycles": 0,
                    "smooth": False,
                }
            ],
            events=[],
            profile_metadata={},
        )

        with (
            mock.patch(
                "windows.compare_window.detect_phase_ranges_with_auto_refinement",
                return_value=detection_result,
            ) as detect,
            mock.patch.object(window, "_refresh_phase_table"),
            mock.patch.object(window, "_align_and_redraw"),
            mock.patch.object(QMessageBox, "information"),
        ):
            window._auto_detect_phases()

        detector_times, detector_positions = detect.call_args.args[:2]
        np.testing.assert_array_equal(detector_times, [3, 3.5, 4, 4.5, 5, 5.5, 6])
        np.testing.assert_array_equal(
            detector_positions, np.sin(detector_times)
        )
        self.assertEqual(
            [row["time_s"] for row in detect.call_args.kwargs["extrema"]],
            [3.0, 4.0, 6.0],
        )
        self.assertEqual(
            (
                window._phase_ranges[0]["start_s"],
                window._phase_ranges[0]["end_s"],
            ),
            (3.0, 6.0),
        )

        window._set_baseline_plot_data(times, positions, positions)
        plotted_times, _plotted_values = window.baseline_curve.getData()
        np.testing.assert_array_equal(
            plotted_times, [3, 3.5, 4, 4.5, 5, 5.5, 6]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "ranges.csv"
            metadata_dialog = SimpleNamespace(
                exec_=lambda: 1,
                metadata=lambda: {},
            )
            with (
                mock.patch(
                    "windows.compare_window.QInputDialog.getItem",
                    return_value=("Phase 1", True),
                ),
                mock.patch(
                    "windows.compare_window.QFileDialog.getSaveFileName",
                    return_value=(str(output_path), "CSV"),
                ),
                mock.patch(
                    "windows.compare_window.ReportMetadataDialog",
                    return_value=metadata_dialog,
                ),
                mock.patch.object(QMessageBox, "information"),
            ):
                window._save_phase_ranges()

            with output_path.open(newline="", encoding="utf-8") as handle:
                exported = list(csv.DictReader(handle))
        summary = next(
            row for row in exported if row["Record Type"] == "Phase Summary"
        )
        cycles = [row for row in exported if row["Record Type"] == "Cycle Detail"]
        self.assertEqual(summary["Cycle Count"], "1")
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["Partial cycle"], "Yes")
        self.assertEqual(cycles[0]["Cycle Start (s)"], "0.000")


if __name__ == "__main__":
    unittest.main()
