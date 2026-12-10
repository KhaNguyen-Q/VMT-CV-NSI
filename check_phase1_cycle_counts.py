"""List CSV files whose Phase 1 summary cycle count is not exactly 11."""

import argparse
import csv
from pathlib import Path


_REQUIRED_COLUMNS = {"Phase", "Record Type", "Cycle Count"}


def find_non_11_phase1_files(folder):
    """Return (CSV path, reasons) pairs for files that fail the Phase 1 check."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    mismatches = []
    csv_paths = sorted(
        (
            path
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".csv"
        ),
        key=lambda path: str(path).casefold(),
    )
    for path in csv_paths:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing_columns = _REQUIRED_COLUMNS.difference(
                reader.fieldnames or ()
            )
            if missing_columns:
                missing = ", ".join(sorted(missing_columns))
                raise ValueError(f"{path}: missing required columns: {missing}")

            issues = []
            found_phase1_summary = False
            for row in reader:
                if (
                    (row.get("Phase") or "").strip().casefold() != "phase 1"
                    or (row.get("Record Type") or "").strip().casefold()
                    != "phase summary"
                ):
                    continue

                found_phase1_summary = True
                raw_count = (row.get("Cycle Count") or "").strip()
                try:
                    count_matches = int(raw_count) == 11
                except ValueError:
                    count_matches = False
                if not count_matches:
                    vibration = (row.get("Vibration") or "").strip()
                    label = vibration or "Phase 1"
                    issues.append(f"{label}={raw_count or '<blank>'}")

            if not found_phase1_summary:
                issues.append("no Phase 1 summary")
            if issues:
                mismatches.append((path, issues))

    return mismatches


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Print CSV filenames with a Phase 1 summary Cycle Count other "
            "than 11. Searches the folder and its subfolders."
        )
    )
    parser.add_argument("folder", type=Path, help="folder containing exported CSVs")
    args = parser.parse_args(argv)

    try:
        mismatches = find_non_11_phase1_files(args.folder)
    except (OSError, csv.Error, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")

    for path, issues in mismatches:
        print(f"{path.name}: {', '.join(issues)}")
    if not mismatches:
        print("No files found with a Phase 1 summary count other than 11.")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
