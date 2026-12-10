"""Load and validate CSV files produced by the range export.

Population statistics: range CSV loader — SONIK QA Vision Tool

Behaviour:
    Loads many range CSVs into one master dataset for a treatment profile.
Implementation:
    load_range_csvs(paths, treatment_profile=None) -> (pd.DataFrame master,
    pd.DataFrame file_report); csv.DictReader (utf-8-sig); checks
    REQUIRED_COLUMNS; keeps Phase Summary / Cycle Detail rows; profile names
    canonicalised (treatment_profiles.canonical_treatment_profile).
    NUMERIC_COLUMNS = Duration, High/Low Peak, Peak-to-Peak, Amplitude,
    Cycle Period, Frequency, Cycle Count.
References:
    - pandas DataFrame.groupby: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html
See: docs/SONIK QA Vision tool -codebase.md §11
"""

import csv
import math
import os

import pandas as pd

try:
    from analysis.treatment_profiles import canonical_treatment_profile
    from windows.range_csv_export import RANGE_EXPORT_COLUMNS
except ModuleNotFoundError:
    from app.analysis.treatment_profiles import canonical_treatment_profile
    from app.windows.range_csv_export import RANGE_EXPORT_COLUMNS


NUMERIC_COLUMNS = (
    "Duration (s)",
    "High Peak (mm)",
    "Low Peak (mm)",
    "Peak-to-Peak (mm)",
    "Amplitude (mm)",
    "Cycle Period (s)",
    "Frequency (Hz)",
    "Cycle Count",
)
# Cycle Detail rows repeat the phase's total "Cycle Count" on every row, so a
# statistic over those rows is a cycle-weighted average of the same totals, not
# a cycle count. Cycle Count is therefore analysed from Phase Summary rows only;
# the column stays in the exported CSV.
CYCLE_DETAIL_NUMERIC_COLUMNS = (
    *(column for column in NUMERIC_COLUMNS if column != "Cycle Count"),
    "Cycle Start (s)",
    "Cycle End (s)",
)
REQUIRED_COLUMNS = (
    "Vibration",
    "Phase",
    "Record Type",
    "Device number",
    "Treatment profile",
    *NUMERIC_COLUMNS,
)


def load_range_csvs(paths, treatment_profile=None):
    """Load range rows, optionally restricting them to one treatment profile."""
    selected_profile = (
        canonical_treatment_profile(treatment_profile)
        if treatment_profile is not None
        else None
    )
    records = []
    file_reports = []

    for path in paths:
        path = os.fspath(path)
        report = {
            "File": os.path.basename(path),
            "Summary rows loaded": 0,
            "Cycle-detail rows loaded": 0,
            "Rows skipped": 0,
            "Other treatment profiles skipped": "",
            "Numeric values missing or invalid": 0,
            "Status": "Loaded",
        }
        other_profiles = set()
        try:
            with open(path, newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                fieldnames = reader.fieldnames or []
                missing_columns = [
                    column for column in REQUIRED_COLUMNS if column not in fieldnames
                ]
                if missing_columns:
                    report["Status"] = (
                        "Skipped: missing columns " + ", ".join(missing_columns)
                    )
                    file_reports.append(report)
                    continue

                for row in reader:
                    record_type = (row.get("Record Type") or "").strip()
                    is_summary = record_type.casefold() == "phase summary"
                    is_detail = record_type.casefold() == "cycle detail"
                    if not is_summary and not is_detail:
                        report["Rows skipped"] += 1
                        continue

                    normalized = {
                        column: (row.get(column) or "").strip()
                        for column in RANGE_EXPORT_COLUMNS
                    }
                    normalized["Treatment profile"] = canonical_treatment_profile(
                        normalized["Treatment profile"]
                    )
                    if not all(
                        normalized[column]
                        for column in (
                            "Vibration",
                            "Phase",
                            "Device number",
                            "Treatment profile",
                        )
                    ):
                        report["Rows skipped"] += 1
                        continue
                    if (
                        selected_profile is not None
                        and normalized["Treatment profile"] != selected_profile
                    ):
                        report["Rows skipped"] += 1
                        other_profiles.add(normalized["Treatment profile"])
                        continue

                    if is_summary:
                        for column in NUMERIC_COLUMNS:
                            value = normalized[column]
                            try:
                                number = float(value) if value else math.nan
                                valid = math.isfinite(number)
                            except ValueError:
                                valid = False
                            if not valid:
                                report["Numeric values missing or invalid"] += 1
                        report["Summary rows loaded"] += 1
                    else:
                        report["Cycle-detail rows loaded"] += 1

                    normalized["Source File"] = os.path.basename(path)
                    records.append(normalized)
        except (OSError, csv.Error, UnicodeError) as exc:
            report["Status"] = f"Failed: {exc}"
        report["Other treatment profiles skipped"] = "; ".join(
            sorted(other_profiles)
        )
        file_reports.append(report)

    if not any(row["Record Type"].casefold() == "phase summary" for row in records):
        if selected_profile is not None:
            raise ValueError(
                f'No valid Phase Summary rows were found for selected '
                f'treatment profile "{selected_profile}". Check the selected '
                "files or choose another profile."
            )
        raise ValueError(
            "No valid Phase Summary rows were found. Check the selected files "
            "and their exported range CSV format."
        )

    return (
        pd.DataFrame(records, columns=(*RANGE_EXPORT_COLUMNS, "Source File")),
        pd.DataFrame(file_reports),
    )
