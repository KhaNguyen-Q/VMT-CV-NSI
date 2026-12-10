import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from windows.range_csv_export import (
    RANGE_EXPORT_COLUMNS,
    available_phases,
    ranges_for_phase,
    tagged_cycle_count,
    write_range_export_csv,
)


class RangeExportTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {
            "time_s": np.asarray([0, 1, 2, 3, 4], dtype=float),
            "px": np.asarray([30, -10, 50, -30, 70], dtype=float),
            "mm": np.asarray([3, -1, 5, -3, 7], dtype=float),
        }
        self.extrema = [
            {"time_s": 0.0, "label": "top"},
            {"time_s": 1.0, "label": "bottom"},
            {"time_s": 2.0, "label": "top"},
            {"time_s": 3.0, "label": "bottom"},
            {"time_s": 4.0, "label": "top"},
        ]
        self.ranges = [
            {
                "label": "Phase 1",
                "start_s": 0.0,
                "end_s": 4.0,
            }
        ]
        self.metadata = {
            "Client Name": "Test Client",
            "Device number": "D-42",
            "Date": "2026-11-05",
            "Camera": "Camera A",
            "FPS": "60",
            "Treatment profile": "Profile X",
        }

    def test_writes_summary_means_and_cycle_details(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            cycle_count = write_range_export_csv(
                path, self.ranges, self.extrema, self.baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(cycle_count, 2)
        self.assertEqual(len(rows), 3)
        summary, first_cycle, second_cycle = rows
        self.assertEqual(summary["Record Type"], "Phase Summary")
        self.assertEqual(summary["Cycle Count"], "2")
        self.assertEqual(summary["Duration (s)"], "4.000")
        self.assertEqual(summary["High Peak (mm)"], "1.800")
        self.assertEqual(summary["Low Peak (mm)"], "-4.200")
        self.assertEqual(summary["Peak-to-Peak (mm)"], "6.000")
        self.assertEqual(summary["Amplitude (mm)"], "3.000")
        self.assertEqual(summary["Cycle Period (s)"], "2.000")
        self.assertEqual(summary["Frequency (Hz)"], "0.500")
        self.assertEqual(summary["Client name"], "Test Client")
        self.assertEqual(summary["Date"], "2026-11-05")
        self.assertEqual(first_cycle["Cycle #"], "1")
        self.assertEqual(first_cycle["High Peak (mm)"], "0.800")
        self.assertEqual(first_cycle["Low Peak (mm)"], "-3.200")
        self.assertEqual(second_cycle["Peak-to-Peak (mm)"], "8.000")
        self.assertEqual(first_cycle["Device number"], "D-42")

    def test_converts_pixel_positions_to_millimeters_when_missing(self):
        baseline = dict(self.baseline)
        baseline["mm"] = np.full(5, np.nan)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path, self.ranges, self.extrema, baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(rows[1]["High Peak (mm)"], "0.800")
        self.assertEqual(rows[1]["Low Peak (mm)"], "-3.200")

    def test_centers_each_phase_using_its_own_position_mean(self):
        baseline = {
            "time_s": np.arange(8, dtype=float),
            "px": np.full(8, np.nan),
            "mm": np.asarray(
                [102, 98, 102, 98, 202, 198, 202, 198], dtype=float
            ),
        }
        extrema = [
            {"time_s": 0.0, "label": "top"},
            {"time_s": 1.0, "label": "bottom"},
            {"time_s": 2.0, "label": "top"},
            {"time_s": 3.0, "label": "bottom"},
            {"time_s": 4.0, "label": "top"},
            {"time_s": 5.0, "label": "bottom"},
            {"time_s": 6.0, "label": "top"},
            {"time_s": 7.0, "label": "bottom"},
        ]
        phases = [
            {"label": "Phase 1", "start_s": 0.0, "end_s": 3.0},
            {"label": "Phase 2", "start_s": 4.0, "end_s": 7.0},
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path, phases, extrema, baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        summaries = [row for row in rows if row["Record Type"] == "Phase Summary"]
        details = [row for row in rows if row["Record Type"] == "Cycle Detail"]
        self.assertEqual(len(summaries), 2)
        self.assertEqual(len(details), 4)
        for row in summaries + details:
            self.assertEqual(row["High Peak (mm)"], "2.000")
            self.assertEqual(row["Low Peak (mm)"], "-2.000")
            self.assertEqual(row["Peak-to-Peak (mm)"], "4.000")

    def test_phase_one_timestamps_start_at_first_exported_cycle(self):
        phase = [{"label": "Phase 1", "start_s": 0.5, "end_s": 4.0}]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path, phase, self.extrema, self.baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(rows[0]["Cycle Start (s)"], "START (0.000)")
        self.assertEqual(rows[0]["Cycle End (s)"], "END (3.000)")
        self.assertEqual(rows[1]["Cycle Start (s)"], "0.000")
        self.assertEqual(rows[1]["Cycle End (s)"], "1.000")
        self.assertEqual(rows[2]["Cycle Start (s)"], "1.000")
        self.assertEqual(rows[2]["Cycle End (s)"], "3.000")

    def test_phase_three_summary_extends_to_next_phase_one_start(self):
        baseline = {
            "time_s": np.arange(0.0, 8.5, 0.5),
            "px": np.arange(17, dtype=float),
            "mm": np.arange(17, dtype=float),
        }
        extrema = [
            {"time_s": 0.0, "label": "top"},
            {"time_s": 1.0, "label": "bottom"},
            {"time_s": 2.0, "label": "top"},
            {"time_s": 2.5, "label": "bottom"},
            {"time_s": 3.0, "label": "top"},
            {"time_s": 3.5, "label": "bottom"},
            {"time_s": 4.0, "label": "top"},
            {"time_s": 5.0, "label": "bottom"},
            {"time_s": 6.0, "label": "top"},
            {"time_s": 7.0, "label": "top"},
            {"time_s": 7.5, "label": "bottom"},
            {"time_s": 8.0, "label": "top"},
        ]
        phases = [
            {"label": "Phase 1", "start_s": 0.0, "end_s": 2.0},
            {"label": "Phase 2", "start_s": 2.0, "end_s": 4.0},
            {"label": "Phase 3", "start_s": 4.0, "end_s": 6.0},
            {"label": "Phase 1", "start_s": 6.5, "end_s": 8.0},
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path, phases, extrema, baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        summaries = [
            row for row in rows if row["Record Type"] == "Phase Summary"
        ]
        phase3_detail = next(
            row
            for row in rows
            if row["Phase"] == "Phase 3"
            and row["Record Type"] == "Cycle Detail"
        )
        self.assertEqual(summaries[2]["Cycle End (s)"], "END (7.000)")
        self.assertEqual(summaries[3]["Cycle Start (s)"], "START (7.000)")
        self.assertEqual(phase3_detail["Cycle End (s)"], "6.000")

    def test_selected_phase_timestamps_use_phase_one_time_origin(self):
        baseline = {
            "time_s": np.arange(5.0, 12.0),
            "px": np.arange(7, dtype=float),
            "mm": np.arange(7, dtype=float),
        }
        extrema = [
            {"time_s": 5.0, "label": "top"},
            {"time_s": 6.0, "label": "bottom"},
            {"time_s": 7.0, "label": "top"},
            {"time_s": 8.0, "label": "top"},
            {"time_s": 9.0, "label": "bottom"},
            {"time_s": 10.0, "label": "top"},
            {"time_s": 11.0, "label": "bottom"},
        ]
        phases = [
            {"label": "Phase 1", "start_s": 5.0, "end_s": 7.0},
            {"label": "Phase 2", "start_s": 8.0, "end_s": 11.0},
        ]
        phase2 = ranges_for_phase(phases, "Phase 2")

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path,
                phase2,
                extrema,
                baseline,
                self.metadata,
                time_origin_ranges=phases,
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(rows[0]["Cycle Start (s)"], "START (3.000)")
        self.assertEqual(rows[0]["Cycle End (s)"], "END (6.000)")
        self.assertEqual(rows[1]["Cycle Start (s)"], "3.000")
        self.assertEqual(rows[1]["Cycle End (s)"], "5.000")

    def test_all_phases_share_a_vibration_number_for_each_phase_sequence(self):
        ranges = [
            {"label": label, "start_s": 0.0, "end_s": 1.0}
            for label in (
                "Phase 1",
                "Phase 2",
                "Phase 3",
                "Phase 1",
                "Phase 2",
                "Phase 3",
            )
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path, ranges, [], self.baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(
            [(row["Phase"], row["Vibration"]) for row in rows],
            [
                ("Phase 1", "Vibration 1"),
                ("Phase 2", "Vibration 1"),
                ("Phase 3", "Vibration 1"),
                ("Phase 1", "Vibration 2"),
                ("Phase 2", "Vibration 2"),
                ("Phase 3", "Vibration 2"),
            ],
        )

    def test_repeated_single_phase_ranges_keep_separate_vibration_numbers(self):
        ranges = [
            {"label": "Phase 2", "start_s": 0.0, "end_s": 1.0}
            for _ in range(3)
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path, ranges, [], self.baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(
            [row["Vibration"] for row in rows],
            ["Vibration 1", "Vibration 2", "Vibration 3"],
        )

    def test_exports_the_trailing_tagged_cycle_to_the_range_end(self):
        extrema = [
            {"time_s": 0.0, "label": "top"},
            {"time_s": 1.0, "label": "bottom"},
            {"time_s": 2.0, "label": "top"},
            {"time_s": 3.0, "label": "bottom"},
            {"time_s": 4.0, "label": "top"},
            {"time_s": 5.0, "label": "bottom"},
        ]
        phase = [{"label": "Phase 1", "start_s": 0.0, "end_s": 6.0}]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            cycle_count = write_range_export_csv(
                path, phase, extrema, self.baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        cycle_rows = [row for row in rows if row["Record Type"] == "Cycle Detail"]
        self.assertEqual(tagged_cycle_count(extrema, 0.0, 6.0), 3)
        self.assertEqual(cycle_count, 3)
        self.assertEqual(rows[0]["Cycle Count"], "3")
        self.assertEqual(len(cycle_rows), 3)
        self.assertEqual(cycle_rows[-1]["Cycle Start (s)"], "4.000")
        self.assertEqual(cycle_rows[-1]["Cycle End (s)"], "6.000")
        self.assertEqual(cycle_rows[-1]["Cycle Period (s)"], "")
        self.assertEqual(cycle_rows[-1]["Frequency (Hz)"], "")

    def test_exports_a_leading_partial_when_the_phase_starts_on_a_bottom(self):
        extrema = [
            {"time_s": 0.0, "label": "bottom"},
            {"time_s": 1.0, "label": "top"},
            {"time_s": 2.0, "label": "bottom"},
            {"time_s": 3.0, "label": "top"},
            {"time_s": 4.0, "label": "bottom"},
            {"time_s": 5.0, "label": "top"},
        ]
        phase = [{"label": "Phase 1", "start_s": 0.0, "end_s": 5.0}]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            cycle_count = write_range_export_csv(
                path, phase, extrema, self.baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        cycle_rows = [row for row in rows if row["Record Type"] == "Cycle Detail"]
        self.assertEqual(tagged_cycle_count(extrema, 0.0, 5.0), 3)
        self.assertEqual(cycle_count, 3)
        self.assertEqual(rows[0]["Cycle Count"], "3")
        self.assertEqual(len(cycle_rows), 3)
        self.assertEqual(cycle_rows[0]["Cycle Start (s)"], "0.000")
        self.assertEqual(cycle_rows[0]["Cycle End (s)"], "1.000")
        self.assertEqual(cycle_rows[0]["Cycle Period (s)"], "")
        self.assertEqual(cycle_rows[0]["Frequency (Hz)"], "")
        self.assertEqual(
            [row["Partial cycle"] for row in cycle_rows], ["Yes", "No", "No"]
        )

    def test_flags_only_the_trailing_partial_cycle(self):
        extrema = [
            {"time_s": 0.0, "label": "top"},
            {"time_s": 1.0, "label": "bottom"},
            {"time_s": 2.0, "label": "top"},
            {"time_s": 3.0, "label": "bottom"},
            {"time_s": 4.0, "label": "top"},
            {"time_s": 5.0, "label": "bottom"},
        ]
        phase = [{"label": "Phase 1", "start_s": 0.0, "end_s": 6.0}]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path, phase, extrema, self.baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                header = reader.fieldnames
                rows = list(reader)

        summary, *cycle_rows = rows
        self.assertEqual(summary["Partial cycle"], "")
        self.assertEqual(
            [row["Partial cycle"] for row in cycle_rows], ["No", "No", "Yes"]
        )
        # the flag is exactly the cycles with no period/frequency
        self.assertEqual(
            [row["Cycle Period (s)"] == "" for row in cycle_rows],
            [row["Partial cycle"] == "Yes" for row in cycle_rows],
        )
        # existing columns keep their names and order; the flag is appended
        self.assertEqual(header[-1], "Partial cycle")
        self.assertEqual(header[:-1], list(RANGE_EXPORT_COLUMNS[:-1]))
        self.assertEqual(len(header), 21)

    def test_complete_cycles_are_all_flagged_no(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ranges.csv"
            write_range_export_csv(
                path, self.ranges, self.extrema, self.baseline, self.metadata
            )
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(
            [row["Partial cycle"] for row in rows[1:]], ["No", "No"]
        )

    def test_phase_selection_helpers_keep_labels_ordered_and_filter_ranges(self):
        ranges = [
            {"label": "Phase 3"},
            {"label": "Phase 1"},
            {"label": "phase 1"},
            {"label": "Custom"},
        ]

        self.assertEqual(
            available_phases(ranges),
            ["Phase 1", "Phase 3", "Custom"],
        )
        self.assertEqual(ranges_for_phase(ranges, "Phase 1"), ranges[1:3])
        self.assertEqual(ranges_for_phase(ranges, "All phases"), ranges)


if __name__ == "__main__":
    unittest.main()
