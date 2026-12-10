import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_phase1_cycle_counts import find_non_11_phase1_files


class Phase1CycleCountScriptTests(unittest.TestCase):
    def _write_csv(self, path, rows):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "Vibration",
                    "Phase",
                    "Record Type",
                    "Cycle Count",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_lists_files_with_any_non_11_phase1_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            nested = folder / "nested"
            nested.mkdir()
            self._write_csv(
                folder / "valid.csv",
                [
                    {
                        "Vibration": "Vibration 1",
                        "Phase": "Phase 1",
                        "Record Type": "Phase Summary",
                        "Cycle Count": "11",
                    },
                    {
                        "Vibration": "Vibration 2",
                        "Phase": "Phase 2",
                        "Record Type": "Phase Summary",
                        "Cycle Count": "9",
                    },
                ],
            )
            self._write_csv(
                nested / "mismatch.csv",
                [
                    {
                        "Vibration": "Vibration 1",
                        "Phase": "Phase 1",
                        "Record Type": "Phase Summary",
                        "Cycle Count": "11",
                    },
                    {
                        "Vibration": "Vibration 2",
                        "Phase": "Phase 1",
                        "Record Type": "Phase Summary",
                        "Cycle Count": "10",
                    },
                ],
            )

            mismatches = find_non_11_phase1_files(folder)

        self.assertEqual(len(mismatches), 1)
        self.assertEqual(mismatches[0][0].name, "mismatch.csv")
        self.assertEqual(mismatches[0][1], ["Vibration 2=10"])

    def test_flags_a_file_without_a_phase1_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            self._write_csv(
                folder / "missing.csv",
                [
                    {
                        "Vibration": "Vibration 1",
                        "Phase": "Phase 2",
                        "Record Type": "Phase Summary",
                        "Cycle Count": "11",
                    }
                ],
            )

            mismatches = find_non_11_phase1_files(folder)

        self.assertEqual(mismatches[0][0].name, "missing.csv")
        self.assertEqual(mismatches[0][1], ["no Phase 1 summary"])


if __name__ == "__main__":
    unittest.main()
