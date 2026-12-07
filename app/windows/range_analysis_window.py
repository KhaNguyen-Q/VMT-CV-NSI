"""User interface for selecting range CSVs and running statistical analysis.

Population statistics UI — SONIK QA Vision Tool

Behaviour:
    Pick range CSVs (files or folder), choose output folder, run analysis.
Implementation:
    RangeAnalysisWindow(QWidget) -> analysis.loader.load_range_csvs ->
    analysis.runner.run_all_analyses.
See: docs/SONIK QA Vision tool -codebase.md §11, 15
"""

import os

from PyQt5.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QComboBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from PyQt5.QtCore import Qt

try:
    from analysis.loader import load_range_csvs
    from analysis.runner import run_all_analyses
    from analysis.treatment_profiles import TREATMENT_PROFILES
    from analysis.baseline_registry import register_baseline
except ModuleNotFoundError:
    from app.analysis.loader import load_range_csvs
    from app.analysis.runner import run_all_analyses
    from app.analysis.treatment_profiles import TREATMENT_PROFILES
    from app.analysis.baseline_registry import register_baseline


class RangeAnalysisWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.Window, True)
        self.setWindowTitle("Range CSV Statistical Analysis")
        self.resize(850, 600)
        self._csv_paths = []
        self._output_dir = ""

        self.file_list = QListWidget(self)
        self.treatment_profile_combo = QComboBox(self)
        self.treatment_profile_combo.addItem("Select treatment profile", None)
        for treatment_profile in TREATMENT_PROFILES:
            self.treatment_profile_combo.addItem(
                treatment_profile, treatment_profile
            )
        self.output_name_input = QLineEdit("analysis_output", self)
        self.output_name_input.setPlaceholderText("Enter a name for this analysis run")
        self.output_label = QLabel("Output folder: not selected", self)
        self.status_label = QLabel(
            "Select exported range CSV files or a folder containing them.", self
        )

        add_files_button = QPushButton("Add CSV files…", self)
        add_files_button.clicked.connect(self._add_files)
        add_folder_button = QPushButton("Add folder…", self)
        add_folder_button.clicked.connect(self._add_folder)
        clear_button = QPushButton("Clear files", self)
        clear_button.clicked.connect(self._clear_files)
        select_output_button = QPushButton("Choose output folder…", self)
        select_output_button.clicked.connect(self._choose_output)
        run_button = QPushButton("Run all analyses", self)
        run_button.clicked.connect(self._run_analysis)

        input_controls = QHBoxLayout()
        input_controls.addWidget(add_files_button)
        input_controls.addWidget(add_folder_button)
        input_controls.addWidget(clear_button)

        treatment_profile_controls = QHBoxLayout()
        treatment_profile_controls.addWidget(QLabel("Treatment profile:", self))
        treatment_profile_controls.addWidget(self.treatment_profile_combo)

        baseline_controls = QHBoxLayout()
        self.register_baseline_check = QCheckBox(
            "Register this run as an available baseline", self
        )
        self.register_baseline_check.setChecked(True)
        baseline_controls.addWidget(self.register_baseline_check)
        self.set_default_baseline_check = QCheckBox(
            "Set as default baseline for this profile", self
        )
        baseline_controls.addWidget(self.set_default_baseline_check)

        output_name_controls = QHBoxLayout()
        output_name_controls.addWidget(QLabel("Analysis folder name:", self))
        output_name_controls.addWidget(self.output_name_input)

        layout = QVBoxLayout(self)
        layout.addLayout(treatment_profile_controls)
        layout.addLayout(baseline_controls)
        layout.addWidget(QLabel("Input CSV files:", self))
        layout.addLayout(input_controls)
        layout.addWidget(self.file_list)
        layout.addWidget(select_output_button)
        layout.addWidget(self.output_label)
        layout.addLayout(output_name_controls)
        layout.addWidget(run_button)
        layout.addWidget(self.status_label)

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select exported range CSV files",
            "",
            "CSV files (*.csv)",
        )
        self._append_paths(paths)

    def _add_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select folder containing exported range CSV files"
        )
        if folder:
            try:
                paths = [
                    os.path.join(folder, name)
                    for name in sorted(os.listdir(folder))
                    if name.lower().endswith(".csv")
                    and os.path.isfile(os.path.join(folder, name))
                ]
            except OSError as exc:
                QMessageBox.warning(self, "Select folder", str(exc))
                return
            self._append_paths(paths)

    def _append_paths(self, paths):
        for path in paths:
            normalized = os.path.normcase(os.path.abspath(path))
            if normalized not in {
                os.path.normcase(os.path.abspath(existing))
                for existing in self._csv_paths
            }:
                self._csv_paths.append(path)
                self.file_list.addItem(path)

    def _clear_files(self):
        self._csv_paths.clear()
        self.file_list.clear()
        self.status_label.setText("Input file list cleared.")

    def _choose_output(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choose analysis output folder", self._output_dir
        )
        if folder:
            self._output_dir = folder
            self.output_label.setText(f"Output folder: {folder}")

    def _run_analysis(self):
        if not self._csv_paths:
            QMessageBox.information(self, "Analysis", "Add at least one CSV file.")
            return
        treatment_profile = self.treatment_profile_combo.currentData()
        if treatment_profile is None:
            QMessageBox.information(
                self, "Analysis", "Select a treatment profile before running analysis."
            )
            return
        if not self._output_dir:
            QMessageBox.information(
                self, "Analysis", "Choose an output folder before running analysis."
            )
            return

        folder_name = self.output_name_input.text().strip()
        if (
            not folder_name
            or folder_name in (".", "..")
            or os.path.basename(folder_name) != folder_name
            or any(character in folder_name for character in '<>:"/\\|?*')
            or folder_name.endswith((".", " "))
        ):
            QMessageBox.information(
                self,
                "Analysis",
                "Enter a valid folder name without a path or reserved characters.",
            )
            self.output_name_input.setFocus()
            return

        run_dir = os.path.join(self._output_dir, folder_name)
        if os.path.exists(run_dir):
            QMessageBox.information(
                self,
                "Analysis folder exists",
                "Choose a different folder name so existing analysis results are not overwritten.",
            )
            self.output_name_input.setFocus()
            self.output_name_input.selectAll()
            return

        try:
            master_df, file_report = load_range_csvs(
                self._csv_paths,
                treatment_profile=treatment_profile,
            )
            outputs = run_all_analyses(
                master_df, run_dir, file_report=file_report
            )
        except (OSError, ValueError, UnicodeError) as exc:
            QMessageBox.warning(self, "Analysis failed", str(exc))
            self.status_label.setText("Analysis failed.")
            return

        if self.register_baseline_check.isChecked():
            profile_present = (
                "Treatment profile" in master_df.columns
                and (master_df["Treatment profile"].astype(str).str.strip() == treatment_profile).any()
            )
            if not profile_present:
                QMessageBox.warning(
                    self,
                    "Baseline not registered",
                    f'The analyzed data does not contain treatment profile '
                    f'"{treatment_profile}", so it was not registered as a baseline.',
                )
            else:
                try:
                    register_baseline(
                        treatment_profile,
                        outputs["comparator_config"],
                        run_name=folder_name,
                        set_default=self.set_default_baseline_check.isChecked(),
                    )
                except (OSError, ValueError, KeyError) as exc:
                    QMessageBox.warning(
                        self,
                        "Baseline registration failed",
                        str(exc),
                    )

        loaded_files = int(
            (file_report["Summary rows loaded"] > 0).sum()
        )
        other_profiles = sorted(
            {
                profile
                for value in file_report["Other treatment profiles skipped"]
                if value
                for profile in value.split("; ")
            }
        )
        profile_note = (
            f" Ignored other treatment profiles: {', '.join(other_profiles)}."
            if other_profiles
            else ""
        )
        self.status_label.setText(
            f"Analyzed {int(file_report['Summary rows loaded'].sum())} event "
            f"summaries and "
            f"{int(file_report['Cycle-detail rows loaded'].sum())} cycle details "
            f"for {treatment_profile} from {loaded_files} files."
            f"{profile_note} Saved results to {run_dir}"
        )
        QMessageBox.information(
            self,
            "Analysis complete",
            f"Saved all three analyses:\n{run_dir}\n\n"
            f"Comparator configuration:\n{outputs['comparator_config']}\n\n"
            f"CSV tables: {len(outputs['csv_files'])}\n"
            f"Visualizations: {len(outputs['plots'])}",
        )
