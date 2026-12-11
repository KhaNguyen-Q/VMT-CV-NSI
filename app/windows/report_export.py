"""Backward-compatible imports for the comparison report package."""

from .comparisonreport import range_comparison_report as _range_comparison_report
from .comparisonreport import tracking as _tracking
from .comparisonreport.button import ReportExportButton

__all__ = (
    "ReportExportButton",
    "build_range_comparison_report_data",
    "build_range_export_report_data",
    "export_comparison_report",
    "save_range_comparison_report",
    "save_range_export_report",
)


def __getattr__(name):
    if name == "ReportExportButton":
        return ReportExportButton
    for module in (_tracking, _range_comparison_report):
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    names = {"ReportExportButton"}
    names.update(name for name in vars(_tracking) if not name.startswith("__"))
    names.update(
        name
        for name in vars(_range_comparison_report)
        if not name.startswith("__")
    )
    return sorted(names)
