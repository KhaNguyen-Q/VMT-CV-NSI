"""Qt button for launching the comparison report workflow."""

from PyQt5.QtWidgets import QPushButton

from .tracking import export_comparison_report


class ReportExportButton(QPushButton):
    """Launch an injected report exporter for the owning comparison window."""

    def __init__(self, compare_window, exporter=None):
        super().__init__("Export report table\u2026", compare_window)
        self._compare_window = compare_window
        self._exporter = (
            exporter if exporter is not None else export_comparison_report
        )
        self.setToolTip(
            "Choose a comparison tracking CSV and aggregated statistical baseline "
            "to generate the report."
        )
        self.clicked.connect(self._handle_export)

    def _handle_export(self, _checked=False):
        return self.export_report()

    def export_report(self):
        """Invoke the configured exporter with this button's comparison window."""
        return self._exporter(self._compare_window)
