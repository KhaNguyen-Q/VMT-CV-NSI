"""
Analysis panel: fit results and mm/pixel — SONIK QA Vision Tool

Behaviour:
    Shows fit parameters, FFT frequency, peak-to-peak and Tip L, and holds
    the user-entered mm/pixel factor used for mm exports.
Implementation:
    AnalyzeWidget(QWidget): mm_per_pixel_spin (QDoubleSpinBox, 0..100,
    6 decimals, default 0.0) -> mm_per_pixel_changed = pyqtSignal(float);
    fit model selector (damped/simple); save_params -> data/json/parameters.json.
Math:
    x_mm = k * x_px ; tooltip suggests k ~ tip_mm / Tip L (px)
    pinhole: k = Z / f_px , dk/k = dZ/Z
References:
    - Pinhole camera model: https://en.wikipedia.org/wiki/Pinhole_camera_model
    - OpenCV camera calibration: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
Notes:
    Default 0.0 means x_mm is left blank. The fixed 0.1 mm/px is only applied
    in windows/range_csv_export.py (_PX_TO_MM) when no mm column exists.
See: docs/SONIK QA Vision tool -codebase.md §4, 5, 15
"""

import os
import math
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QLabel,
    QGridLayout,
    QWidget,
    QPushButton,
    QMessageBox,
    QCheckBox,
    QDoubleSpinBox,
    QSpinBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QVBoxLayout,
    QSizePolicy,
)
from utils.utils import save_json, get_project_root

project_root = get_project_root(os.path.dirname(os.path.abspath(__file__)))
data_folder = os.path.join(project_root, "data")


class AnalyzeWidget(QWidget):
    analyze_signal = pyqtSignal()
    export_csv_signal = pyqtSignal()
    export_graph_signal = pyqtSignal()
    peak_to_peak_signal = pyqtSignal()
    zero_y_signal = pyqtSignal()
    mm_per_pixel_changed = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Always stored as [A, gamma, w, phi, C]; gamma=0 for simple fit
        self.params = [1.0, 0.0, 1.0, 0.0, 0.0]
        self.fit_model_name = "damped"
        self.visual_params = {}

        self.init_ui()

    def init_ui(self):
        self.create_param_labels()
        self.create_value_labels()
        self.create_buttons()
        self.create_layout()
        self.connect_buttons()

    def create_param_labels(self):
        self.param_labels = [
            QLabel("A (amplitude px): "),
            QLabel("γ (damping): "),
            QLabel("ω (rad/s): "),
            QLabel("ϕ (phase): "),
            QLabel("C (equilibrium px): "),
        ]

    def create_value_labels(self):
        self.param_value_labels = [
            QLabel("0"),
            QLabel("0"),
            QLabel("0"),
            QLabel("0"),
            QLabel("0"),
        ]

        self.period_value_label = QLabel("0 s")
        self.frequency_value_label = QLabel("0 Hz")
        self.omega_nought_value_label = QLabel("0")
        self.k_over_m_value_label = QLabel("0")
        self.axis_value_label = QLabel("-")
        self.fps_value_label = QLabel("-")
        self.timestamp_source_value_label = QLabel("Not decoded")
        self.timing_correction_value_label = QLabel("No correction (scale 1.0)")
        self.timing_stream_details_label = QLabel("No video selected")
        self.timing_stream_details_label.setWordWrap(True)
        self.timing_metadata_label = QLabel("No video selected")
        self.timing_metadata_label.setWordWrap(True)
        self.equilibrium_value_label = QLabel("0 px")
        self.p2p_px_label = QLabel("0 px")
        self.p2p_mm_label = QLabel("0 mm")
        self.fft_freq_label = QLabel("0 Hz")
        self.amp_mm_label = QLabel("0 mm")
        self.tip_length_px_label = QLabel("-")
        self.tip_length_px_label.setToolTip(
            "Tip L = median full-frame bbox major length from the HSV mask "
            "(same space as displacement x_px/y_px). "
            "Mask may show a smaller detect L for display only. "
            "mm/pixel ≈ tip_mm / Tip_L. Empty mask clears Tip L."
        )
        self.tip_length_detect_px_label = QLabel("-")
        self.tip_length_detect_px_label.setToolTip(
            "Detect L = major bbox length in the detection image "
            "(ROI crop and/or downscaled frame). Useful when the on-video "
            "overlay is clipped. Same as Tip L when scale is 1.0."
        )

        self.mm_per_pixel_spin = QDoubleSpinBox()
        self.mm_per_pixel_spin.setDecimals(6)
        self.mm_per_pixel_spin.setRange(0.0, 100.0)
        self.mm_per_pixel_spin.setSingleStep(0.01)
        self.mm_per_pixel_spin.setValue(0.0)
        self.mm_per_pixel_spin.setToolTip(
            "mm per pixel from a known scale in the tip plane. 0 = pixels only."
        )

        self.visual_gain_spin = QSpinBox()
        self.visual_gain_spin.setRange(1, 100)
        self.visual_gain_spin.setValue(1)
        self.visual_gain_spin.setToolTip(
            "Plot/overlay visual gain only. Does not change stored measurements."
        )

        self.time_scale_spin = QDoubleSpinBox()
        self.time_scale_spin.setDecimals(4)
        self.time_scale_spin.setRange(0.01, 100.0)
        self.time_scale_spin.setSingleStep(0.01)
        self.time_scale_spin.setValue(1.0)
        self.time_scale_spin.setToolTip(
            "Multiply per-frame presentation timestamps by this scale. "
            "Non-unit scales require explicit verification for each selected video."
        )
        self.time_scale_verified_check = QCheckBox(
            "I verified the timing correction for this recording"
        )
        self.time_scale_verified_check.setToolTip(
            "Required before processing with a non-unit time scale. "
            "FPS alone is not evidence of a slow-motion multiplier."
        )
        self.time_scale_spin.valueChanged.connect(self._time_scale_changed)
        self.time_scale_verified_check.toggled.connect(
            self._update_timing_correction_display
        )

        self.graph_time_start_spin = QDoubleSpinBox()
        self.graph_time_start_spin.setDecimals(6)
        self.graph_time_start_spin.setRange(-1e9, 1e9)
        self.graph_time_start_spin.setSingleStep(0.1)
        self.graph_time_start_spin.setSuffix(" s")
        self.graph_time_start_spin.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Fixed
        )
        self.graph_time_start_spin.setMinimumWidth(110)
        self.graph_time_start_spin.setToolTip(
            "First time included in the exported graph."
        )

        self.graph_time_end_spin = QDoubleSpinBox()
        self.graph_time_end_spin.setDecimals(6)
        self.graph_time_end_spin.setRange(-1e9, 1e9)
        self.graph_time_end_spin.setSingleStep(0.1)
        self.graph_time_end_spin.setSuffix(" s")
        self.graph_time_end_spin.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Fixed
        )
        self.graph_time_end_spin.setMinimumWidth(110)
        self.graph_time_end_spin.setToolTip(
            "Last time included in the exported graph."
        )

        self.fit_model_combo = QComboBox()
        self.fit_model_combo.addItem("Damped (underdamped)", "damped")
        self.fit_model_combo.addItem("Simple (undamped)", "simple")
        self.fit_model_combo.setToolTip(
            "Damped: A·e^(-γt)·cos(ωt+φ)+C\n"
            "Simple: A·cos(ωt+φ)+C (γ fixed at 0)"
        )

    def create_buttons(self):
        self.curve_fit_button = QPushButton("Estimate")
        self.save_button = QPushButton("Save Params")
        self.export_csv_button = QPushButton("Export CSV")
        self.export_graph_button = QPushButton("Export Graph")
        self.export_graph_button.setEnabled(False)
        self.export_graph_button.setToolTip(
            "Save Displacement vs Time (mm) as PNG. "
            "Requires mm/pixel > 0 and a successful Estimate."
        )
        self.zero_y_button = QPushButton("Zero Y (mean)")
        self.zero_y_button.setToolTip(
            "Subtract mean position so the plot / series is centered at 0. "
            "Does not change time or wavelength. Apply after tracking stops."
        )
        self.peak_to_peak_button = QPushButton("Peak to Peak")
        self.peak_to_peak_button.setEnabled(False)
        self.peak_to_peak_button.setToolTip(
            "Find local extrema, overlay markers, then choose where to save "
            "the CSV and PNG."
        )

    def create_layout(self):
        root_layout = QVBoxLayout()
        root_layout.setContentsMargins(6, 4, 6, 4)
        root_layout.setSpacing(5)

        timing_group = QGroupBox("Video timing")
        timing_layout = QGridLayout(timing_group)
        timing_layout.setContentsMargins(6, 4, 6, 4)
        timing_layout.setVerticalSpacing(2)
        timing_rows = [
            (QLabel("Reported stream rate:"), self.fps_value_label),
            (QLabel("Stream details:"), self.timing_stream_details_label),
            (QLabel("Frame timestamps:"), self.timestamp_source_value_label),
            (QLabel("Applied correction:"), self.timing_correction_value_label),
            (QLabel("Available metadata:"), self.timing_metadata_label),
        ]
        for row, (label, value_widget) in enumerate(timing_rows):
            timing_layout.addWidget(label, row, 0, Qt.AlignTop)
            timing_layout.addWidget(value_widget, row, 1)
        timing_layout.setColumnStretch(1, 1)
        root_layout.addWidget(timing_group)

        # Signal & tracking readouts
        signal_group = QGroupBox("Signal & Tracking")
        signal_layout = QGridLayout(signal_group)
        signal_layout.setContentsMargins(6, 4, 6, 4)
        signal_layout.setVerticalSpacing(2)
        tip_l_label = QLabel("Tip L (px):")
        tip_l_label.setToolTip(self.tip_length_px_label.toolTip())
        detect_l_label = QLabel("Detect L (px):")
        detect_l_label.setToolTip(self.tip_length_detect_px_label.toolTip())
        signal_rows = [
            (QLabel("Axis:"), self.axis_value_label),
            (QLabel("Equilibrium:"), self.equilibrium_value_label),
            (tip_l_label, self.tip_length_px_label),
            (detect_l_label, self.tip_length_detect_px_label),
            (QLabel("P2P (px):"), self.p2p_px_label),
            (QLabel("P2P (mm):"), self.p2p_mm_label),
            (QLabel("FFT f:"), self.fft_freq_label),
            (QLabel("A (mm):"), self.amp_mm_label),
        ]
        for row, (label, value_widget) in enumerate(signal_rows):
            signal_layout.addWidget(label, row, 0)
            signal_layout.addWidget(value_widget, row, 1)
        signal_layout.setColumnStretch(1, 1)
        root_layout.addWidget(signal_group)

        # Curve-fit parameters
        fit_group = QGroupBox("Curve Fit")
        fit_layout = QGridLayout(fit_group)
        fit_layout.setContentsMargins(6, 4, 6, 4)
        fit_layout.setVerticalSpacing(2)
        fit_layout.addWidget(QLabel("Fit model:"), 0, 0)
        fit_layout.addWidget(self.fit_model_combo, 0, 1)
        fit_rows = list(zip(self.param_labels, self.param_value_labels)) + [
            (QLabel("Period T:"), self.period_value_label),
            (QLabel("Fit f:"), self.frequency_value_label),
            (QLabel("ω₀:"), self.omega_nought_value_label),
            (QLabel("k/m (= ω₀²):"), self.k_over_m_value_label),
        ]
        for row, (label, value_widget) in enumerate(fit_rows, start=1):
            fit_layout.addWidget(label, row, 0)
            fit_layout.addWidget(value_widget, row, 1)
        fit_layout.setColumnStretch(1, 1)
        root_layout.addWidget(fit_group)

        # Calibration & display controls
        calibration_group = QGroupBox("Calibration & Display")
        calibration_layout = QGridLayout(calibration_group)
        calibration_layout.setContentsMargins(6, 4, 6, 4)
        calibration_layout.setVerticalSpacing(2)
        calibration_rows = [
            (QLabel("mm/pixel:"), self.mm_per_pixel_spin),
            (QLabel("Visual gain:"), self.visual_gain_spin),
            (QLabel("Time scale:"), self.time_scale_spin),
        ]
        for row, (label, control) in enumerate(calibration_rows):
            calibration_layout.addWidget(label, row, 0)
            calibration_layout.addWidget(control, row, 1)
        calibration_layout.addWidget(self.time_scale_verified_check, len(calibration_rows), 0, 1, 2)
        calibration_layout.setColumnStretch(1, 1)
        root_layout.addWidget(calibration_group)

        # Graph export time range
        graph_range_group = QGroupBox("Graph time range")
        graph_range_layout = QGridLayout(graph_range_group)
        graph_range_layout.setContentsMargins(6, 4, 6, 4)
        graph_range_layout.setVerticalSpacing(2)
        graph_range_layout.addWidget(QLabel("Start:"), 0, 0)
        graph_range_layout.addWidget(self.graph_time_start_spin, 0, 1)
        graph_range_layout.addWidget(QLabel("End:"), 1, 0)
        graph_range_layout.addWidget(self.graph_time_end_spin, 1, 1)
        graph_range_layout.setColumnStretch(1, 1)
        root_layout.addWidget(graph_range_group)

        root_layout.addStretch(1)
        self.setLayout(root_layout)

        # Separate compact action bar so AppWindow can dock it beneath the graph
        # while this widget lives inside the toggleable metadata side tab.
        self.action_bar = QWidget()
        action_layout = QHBoxLayout(self.action_bar)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.setSpacing(6)
        action_layout.addWidget(self.curve_fit_button)
        action_layout.addWidget(self.save_button)
        action_layout.addWidget(self.export_csv_button)
        action_layout.addWidget(self.export_graph_button)
        action_layout.addWidget(self.zero_y_button)
        action_layout.addWidget(self.peak_to_peak_button)

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        if hasattr(self, "action_bar") and self.action_bar is not None:
            self.action_bar.setEnabled(enabled)

    def connect_buttons(self):
        self.curve_fit_button.clicked.connect(self.trigger_analysis)
        self.save_button.clicked.connect(self.save_params)
        self.export_csv_button.clicked.connect(self.export_csv_signal.emit)
        self.export_graph_button.clicked.connect(self.export_graph_signal.emit)
        self.peak_to_peak_button.clicked.connect(self.peak_to_peak_signal.emit)
        self.zero_y_button.clicked.connect(self.zero_y_signal.emit)
        self.mm_per_pixel_spin.valueChanged.connect(
            lambda v: self.mm_per_pixel_changed.emit(float(v))
        )

    def set_export_graph_enabled(self, enabled: bool):
        self.export_graph_button.setEnabled(bool(enabled))

    def set_peak_to_peak_enabled(self, enabled: bool):
        self.peak_to_peak_button.setEnabled(bool(enabled))

    def trigger_analysis(self):
        self.analyze_signal.emit()

    def fit_model(self):
        return self.fit_model_combo.currentData()

    def mm_per_pixel(self):
        return float(self.mm_per_pixel_spin.value())

    def visual_gain(self):
        return int(self.visual_gain_spin.value())

    def time_scale(self):
        return float(self.time_scale_spin.value())

    def time_scale_verified(self):
        return self.time_scale_verified_check.isChecked()

    def reset_time_scale_verification(self):
        self.time_scale_verified_check.setChecked(False)

    def set_video_timing_info(self, info):
        if info is None:
            self.fps_value_label.setText("-")
            self.timing_stream_details_label.setText("No video selected")
            self.timestamp_source_value_label.setText("Not decoded")
            self.timing_metadata_label.setText("No video selected")
            self._update_timing_correction_display()
            return

        rate = info.reported_rate
        if rate is None:
            self.fps_value_label.setText("Not reported")
        else:
            self.fps_value_label.setText(
                f"{info.rate_field or 'stream rate'} "
                f"{rate.numerator}/{rate.denominator} "
                f"({float(rate):.6f} fps)"
            )
        frame_count = (
            str(info.frame_count) if info.frame_count is not None else "unknown"
        )
        duration = (
            f"{float(info.duration):.6f} s"
            if info.duration is not None
            else "unknown"
        )
        self.timing_stream_details_label.setText(
            f"{info.format_name}; {frame_count} frames; {duration}"
        )
        self.timestamp_source_value_label.setText(
            "PyAV frame PTS when available; confirmed during decoding"
        )
        if info.metadata:
            metadata = "\n".join(
                f"{key}: {value}"
                for key, value in list(info.metadata.items())[:12]
            )
            if len(info.metadata) > 12:
                metadata += f"\n… and {len(info.metadata) - 12} more tags"
            self.timing_metadata_label.setText(metadata)
        else:
            self.timing_metadata_label.setText("No container or stream tags reported")
        self._update_timing_correction_display()

    def _update_timing_correction_display(self, *_args):
        scale = self.time_scale()
        uses_cfr_fallback = "assumed CFR" in self.timestamp_source_value_label.text()
        if uses_cfr_fallback and self.time_scale_verified():
            text = f"Assumed CFR verified by user; scale × {scale:.4f}"
        elif uses_cfr_fallback:
            text = "CFR fallback unverified — processing is blocked"
        elif abs(scale - 1.0) < 0.00005:
            text = "None; source timestamps preserved (scale 1.0)"
        elif self.time_scale_verified():
            text = f"× {scale:.4f}; user verified for this recording"
        else:
            text = f"× {scale:.4f}; NOT verified — processing is blocked"
        self.timing_correction_value_label.setText(text)

    def _time_scale_changed(self, *_args):
        self.time_scale_verified_check.setChecked(False)
        self._update_timing_correction_display()

    def export_time_range(self):
        return (
            float(self.graph_time_start_spin.value()),
            float(self.graph_time_end_spin.value()),
        )

    def set_export_time_range(self, start, end):
        start = float(start)
        end = float(end)
        self.graph_time_start_spin.setRange(start, end)
        self.graph_time_end_spin.setRange(start, end)
        self.graph_time_start_spin.setValue(start)
        self.graph_time_end_spin.setValue(end)

    def update_params(self, params, analytics=None, fit_model="damped"):
        """
        params: sequence [A, gamma, w, phi, C]
        For simple fits, gamma should be 0.
        """
        self.params = list(params)
        self.fit_model_name = fit_model
        for i, value_label in enumerate(self.param_value_labels):
            value_label.setText(f"{params[i]:.3f}")

        omega, damp_coff = params[2], params[1]
        amp_px = abs(params[0])
        if fit_model == "simple":
            omega_0 = abs(omega)
        else:
            omega_0 = math.sqrt(omega**2 + damp_coff**2)
        period = (2 * math.pi / omega) if omega != 0 else float("inf")
        frequency = omega / (2 * math.pi) if omega != 0 else 0.0
        k_over_m = omega_0**2
        mpp = self.mm_per_pixel()

        self.period_value_label.setText(f"{period:.4f} s")
        self.frequency_value_label.setText(f"{frequency:.4f} Hz")
        self.omega_nought_value_label.setText(f"{omega_0:.4f}")
        self.k_over_m_value_label.setText(f"{k_over_m:.4f}")
        self.amp_mm_label.setText(f"{amp_px * mpp:.4f} mm" if mpp else "-")

        if analytics:
            p2p_px = analytics.get("p2p_px", 0.0)
            fft_f = analytics.get("fft_hz", 0.0)
            self.p2p_px_label.setText(f"{p2p_px:.3f} px")
            self.p2p_mm_label.setText(f"{p2p_px * mpp:.4f} mm" if mpp else "-")
            self.fft_freq_label.setText(f"{fft_f:.4f} Hz")
            tip_l = analytics.get("tip_length_px")
            if tip_l is not None:
                self.tip_length_px_label.setText(f"{float(tip_l):.2f} px")
            else:
                self.tip_length_px_label.setText("-")
            if "tip_length_detect_px" in analytics:
                detect_l = analytics.get("tip_length_detect_px")
                if detect_l is not None:
                    self.tip_length_detect_px_label.setText(f"{float(detect_l):.2f} px")
                else:
                    self.tip_length_detect_px_label.setText("-")

    def save_params(self):
        A, gamma, w, phi, C = self.params
        tip_l = self.visual_params.get("tip_length_px_med")
        param_json = {
            "model": self.fit_model_name,
            "A": A,
            "gamma": gamma,
            "w": w,
            "phi": phi,
            "C": C,
            "mm_per_pixel": self.mm_per_pixel(),
            "tip_length_px": tip_l,
        }
        save_json(os.path.join(data_folder, "json", "parameters.json"), param_json)
        self.show_message_box("Parameters", "Saved parameters successfully")

    @pyqtSlot(dict)
    def show_params(self, params):
        self.visual_params = params
        axis = params.get("axis", "-")
        self.axis_value_label.setText(str(axis))
        fps = params.get("fps")
        if fps is not None:
            fps_fraction = params.get("fps_fraction")
            if fps_fraction:
                self.fps_value_label.setText(
                    f"{params.get('fps_rate_field') or 'stream rate'} "
                    f"{fps_fraction} ({float(fps):.6f} fps)"
                )
            else:
                self.fps_value_label.setText(f"{float(fps):.6f}")
        else:
            self.fps_value_label.setText("Not reported")
        self.timestamp_source_value_label.setText(
            str(params.get("timestamp_source", "Not decoded"))
        )
        if params.get("timing_frame_count") is not None:
            duration = params.get("timing_duration_s")
            duration_text = (
                f"{float(duration):.6f} s" if duration is not None else "unknown"
            )
            self.timing_stream_details_label.setText(
                f"{params.get('timing_format', 'unknown')}; "
                f"{params['timing_frame_count']} frames; {duration_text}; "
                f"display rotation {params.get('display_rotation_cw', 0)}° CW"
            )
        metadata = params.get("timing_metadata")
        if metadata:
            self.timing_metadata_label.setText(
                "\n".join(
                    f"{key}: {value}" for key, value in list(metadata.items())[:12]
                )
            )
        self._update_timing_correction_display()
        equilibrium = params.get("equilibrium")
        if equilibrium is not None:
            self.equilibrium_value_label.setText(f"{equilibrium:.2f} px")
        else:
            self.equilibrium_value_label.setText("-")
        tip_l = params.get("tip_length_px_med")
        if tip_l is not None:
            self.tip_length_px_label.setText(f"{float(tip_l):.2f} px")
        else:
            self.tip_length_px_label.setText("-")
        detect_l = params.get("tip_length_detect_px")
        if detect_l is not None:
            self.tip_length_detect_px_label.setText(f"{float(detect_l):.2f} px")
        else:
            self.tip_length_detect_px_label.setText("-")

    def show_message_box(self, title, message):
        message_box = QMessageBox()
        message_box.setWindowTitle(title)
        message_box.setText(message)
        message_box.exec_()
