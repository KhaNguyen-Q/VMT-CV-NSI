import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from PyQt5.QtWidgets import QApplication, QMessageBox

from automation.detection_profiles import default_treatment_profiles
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
                    "start_s": 3.0,
                    "end_s": 6.0,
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

        window._set_baseline_plot_data(times, positions, positions)
        plotted_times, _plotted_values = window.baseline_curve.getData()
        np.testing.assert_array_equal(
            plotted_times, [3, 3.5, 4, 4.5, 5, 5.5, 6]
        )


if __name__ == "__main__":
    unittest.main()
