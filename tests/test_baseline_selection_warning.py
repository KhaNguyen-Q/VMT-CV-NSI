"""The 'Prepare comparison report' dialog warns when a raw tracking CSV is chosen."""

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.append(str(Path(__file__).resolve().parents[1] / "app"))
sys.path.append(str(Path(__file__).resolve().parent))

from PyQt5.QtWidgets import QApplication

from windows.baseline_selection_dialog import (
    RAW_TRACKING_WARNING,
    BaselineSelectionDialog,
)
from test_comparison_output import PROFILE, _cycle_rows, _write_range_csv

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


class BaselineSelectionWarningTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        root = Path(self._temp.name)
        self.range_csv = root / "D1_ranges.csv"
        _write_range_csv(self.range_csv, _cycle_rows("D1", 0.0))
        self.raw_csv = root / "D1.csv"
        with open(self.raw_csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("time_s", "y_px", "y_mm"))
            writer.writerow((0.0, 10.0, 1.0))
        self.dialog = BaselineSelectionDialog()
        self.addCleanup(self.dialog.close)
        self.dialog.show()
        _APP.processEvents()

    def tearDown(self):
        self._temp.cleanup()

    def warning_visible(self):
        return self.dialog.raw_tracking_warning.isVisibleTo(self.dialog)

    def test_warning_is_hidden_before_a_file_is_chosen(self):
        self.assertFalse(self.warning_visible())

    def test_typed_raw_tracking_path_shows_the_warning(self):
        self.dialog.comparison_path_input.setText(str(self.raw_csv))
        self.assertTrue(self.warning_visible())
        self.assertEqual(self.dialog.raw_tracking_warning.text(), RAW_TRACKING_WARNING)
        for phrase in (
            "not recognised as an Export ranges CSV",
            "old tracking-style report",
            "engineering comparison report",
            "Export ranges CSV…",
        ):
            self.assertIn(phrase, RAW_TRACKING_WARNING)

    def test_typed_range_export_path_hides_the_warning(self):
        self.dialog.comparison_path_input.setText(str(self.range_csv))
        self.assertFalse(self.warning_visible())

    def test_warning_follows_the_path_when_it_changes(self):
        field = self.dialog.comparison_path_input
        field.setText(str(self.raw_csv))
        self.assertTrue(self.warning_visible())
        field.setText(str(self.range_csv))
        self.assertFalse(self.warning_visible())
        field.setText(str(self.raw_csv))
        self.assertTrue(self.warning_visible())
        field.clear()
        self.assertFalse(self.warning_visible())
        field.setText(str(Path(self._temp.name) / "missing.csv"))
        self.assertFalse(self.warning_visible())

    def test_browsed_file_updates_the_warning(self):
        with mock.patch(
            "windows.baseline_selection_dialog.QFileDialog.getOpenFileName",
            return_value=(str(self.raw_csv), ""),
        ):
            self.dialog._browse_comparison()
        self.assertTrue(self.warning_visible())
        with mock.patch(
            "windows.baseline_selection_dialog.QFileDialog.getOpenFileName",
            return_value=(str(self.range_csv), ""),
        ):
            self.dialog._browse_comparison()
        self.assertFalse(self.warning_visible())

    def test_edited_header_on_a_ranges_file_shows_the_warning(self):
        edited = Path(self._temp.name) / "edited_ranges.csv"
        text = self.range_csv.read_text(encoding="utf-8-sig")
        edited.write_text(text.replace("Record Type", "Record type"), encoding="utf-8")
        self.dialog.comparison_path_input.setText(str(edited))
        self.assertTrue(self.warning_visible())

    def test_unreadable_file_keeps_existing_error_handling_and_no_warning(self):
        bad = Path(self._temp.name) / "bad.csv"
        bad.write_bytes(b"\xff\xfe\x00\x81,a\n")
        with mock.patch(
            "windows.baseline_selection_dialog.QFileDialog.getOpenFileName",
            return_value=(str(bad), ""),
        ):
            self.dialog._browse_comparison()
        self.assertTrue(
            self.dialog.status_label.text().startswith(
                "Could not validate comparison CSV:"
            )
        )
        self.assertFalse(self.warning_visible())


if __name__ == "__main__":
    unittest.main()
