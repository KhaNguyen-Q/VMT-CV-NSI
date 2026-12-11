"""Comparison report UI and report-generation components."""

from .button import ReportExportButton
from .range_comparison_report import (
    build_range_comparison_report_data,
    save_range_comparison_report,
)
from .tracking import export_comparison_report

__all__ = (
    "ReportExportButton",
    "build_range_comparison_report_data",
    "export_comparison_report",
    "save_range_comparison_report",
)
