"""
Tracking window: ROI, live plot, quick oscillator fit — SONIK QA Vision Tool

Behaviour:
    Main window: load video, set ROI, run tracking, live position plot,
    zero to mean, "Estimate" oscillator fit + FFT, CSV/PNG export.
Implementation:
    select_roi: cv2.selectROI on a preview scaled by
        min(1, 1000/W, 650/H), mapped back to source px; ROI < 8 px rejected.
    fit_data_point: scipy.optimize.curve_fit(underdamped_harmonic_oscillator
        or simple_harmonic_oscillator, p0=[0.5*ptp, 0.05, 2*pi*f_fft, 0, mean],
        bounds from utils/contansts.py, maxfev=5000, ftol=1e-6). Bounds =>
        SciPy uses the 'trf' method.
    Analytics: utils.peak_to_peak, utils.dominant_fft_frequency.
    zero_position_to_mean subtracts mean(y). convert_cv_qt: BGR ndarray ->
        QPixmap. Plots: pyqtgraph; PNG export: utils/plot_export.py.
Math:
    x(t) = A*exp(-gamma*t)*cos(w*t + phi) + C     (damped)
    x(t) = A*cos(w*t + phi) + C                   (simple)
    gamma = zeta*w_n ; w = w_n*sqrt(1 - zeta^2)
References:
    - scipy curve_fit: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html
    - Harmonic oscillator: https://en.wikipedia.org/wiki/Harmonic_oscillator
    - Damping: https://en.wikipedia.org/wiki/Damping
    - OpenCV HighGUI (selectROI): https://docs.opencv.org/4.x/d7/dfc/group__highgui.html
Notes:
    One damped model cannot describe SONIK's three phases; use the
    comparison window's phase-aware analysis for QA numbers.
See: docs/SONIK QA Vision tool -codebase.md §2, 5, 15
"""

from PyQt5 import QtGui
from PyQt5.QtWidgets import (
    QWidget,
    QLabel,
    QGridLayout,
    QPushButton,
    QFileDialog,
    QComboBox,
    QHBoxLayout,
    QSplitter,
    QMessageBox,
    QSpinBox,
    QVBoxLayout,
    QScrollArea,
    QFrame,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
)
from PyQt5.QtCore import Qt, QRect, QSize
from PyQt5.QtGui import QPixmap, QColor
import pyqtgraph as pg
import os
import cv2
from PyQt5.QtCore import pyqtSlot
import numpy as np
from scipy.optimize import curve_fit
from processing.video_thread import VideoThread
from processing.timeconvert import VideoTimingError, inspect_video_timing
from windows.hsv_slider import HSVSlider
from windows.analyze_widget import AnalyzeWidget
from windows.graph_viewbox import GraphViewBox
from windows.compare_window import CompareWindow
from utils.utils import (
    underdamped_harmonic_oscillator,
    simple_harmonic_oscillator,
    upper_decaying_component_curve,
    lower_decaying_component_curve,
    peak_to_peak,
    dominant_fft_frequency,
    get_project_root,
    find_peak_to_peak_extrema,
    write_peak_to_peak_csv,
)
from utils.plot_export import (
    series_to_mm,
    export_displacement_vs_time,
    export_peak_to_peak_plot,
)
from utils.contansts import (
    lower_bounds,
    upper_bounds,
    simple_lower_bounds,
    simple_upper_bounds,
)

project_root = get_project_root(os.path.dirname(os.path.abspath(__file__)))


class _SideTabButton(QPushButton):
    """Vertical right-edge tab button that toggles the metadata side panel."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setFixedWidth(28)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

    def sizeHint(self):
        hint = super().sizeHint()
        return QSize(28, max(120, hint.width()))

    def paintEvent(self, _event):
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        label = option.text
        option.text = ""
        painter.drawControl(QStyle.CE_PushButton, option)
        painter.save()
        painter.translate(self.width() / 2.0, self.height() / 2.0)
        painter.rotate(-90)
        rect = QRect(
            -self.height() // 2,
            -self.width() // 2,
            self.height(),
            self.width(),
        )
        painter.drawText(rect, Qt.AlignCenter, label)
        painter.restore()


class AppWindow(QWidget):
    PLOT_UPDATE_EVERY = 10
    DEFAULT_FRAME_WIDTH = 1920
    DEFAULT_FRAME_HEIGHT = 1080

    def __init__(self):
        super().__init__()

        self.postion_plot_color = QColor(3, 252, 194)
        self.fitted_plot_color = QColor(255, 127, 80)

        self.setWindowTitle("NSI image capture")
        self.disply_width = 1280
        self.display_height = 720
        self.video_path = None
        self.initial_guess = [1.0, 0.1, 1.0, 0.0, 0.0]
        self.data_points = []  # (time_s, position_px)
        self._plot_t = []
        self._plot_y = []
        self._plot_since_refresh = 0
        self._y_zeroed = False
        self._tip_length_px_med = None
        self._estimate_done = False
        self.thread = None
        self._hsv_tip_slot = None
        self.selected_display_option = "Mask"
        self.selected_mask_option = "Tip Color (Red/Blue)"
        self.selected_motion_axis = "y"
        self.draw_params = True
        self.roi = None  # (x, y, w, h) or None
        self._frame_width = self.DEFAULT_FRAME_WIDTH
        self._frame_height = self.DEFAULT_FRAME_HEIGHT
        self._compare_window = None

        self.create_buttons()
        self.create_labels()
        self.create_graph_layout()
        self.create_hsv_slider()
        self.create_analyze_widget()

        self.create_layout()
        self.setMinimumSize(960, 620)
        self.resize(self.disply_width, self.display_height)

    def create_buttons(self):
        self.run_button = QPushButton("Run", self)
        self.run_button.clicked.connect(self.start_video_thread)
        self.run_button.setEnabled(False)

        self.stop_button = QPushButton("Stop", self)
        self.stop_button.clicked.connect(self.stop_video_thread)
        self.stop_button.setEnabled(False)

        self.select_file_button = QPushButton("Select Video", self)
        self.select_file_button.clicked.connect(self.select_video_file)

        self.roi_button = QPushButton("Set ROI", self)
        self.roi_button.clicked.connect(self.select_roi)
        self.roi_button.setEnabled(False)

        self.clear_roi_button = QPushButton("Clear ROI", self)
        self.clear_roi_button.clicked.connect(self.clear_roi)

        self.display_options = QComboBox(self)
        self.display_options.addItems(["Image Contours", "Main Video", "Mask"])
        self.display_options.setCurrentText("Mask")
        self.display_options.currentTextChanged.connect(self.display_selection_changed)

        self.axis_options = QComboBox(self)
        self.axis_options.addItems(["Horizontal (x)", "Vertical (y)"])
        self.axis_options.setCurrentText("Vertical (y)")
        self.axis_options.currentTextChanged.connect(self.axis_selection_changed)

        self.frame_width_spin = QSpinBox(self)
        self.frame_width_spin.setRange(0, 16000)
        self.frame_width_spin.setValue(self.DEFAULT_FRAME_WIDTH)
        self.frame_width_spin.setToolTip(
            "Full-frame video width (px). Defaults to 1920; edit before Run "
            "if needed — used for Tip L / position scale (detect → full)."
        )
        self.frame_height_spin = QSpinBox(self)
        self.frame_height_spin.setRange(0, 16000)
        self.frame_height_spin.setValue(self.DEFAULT_FRAME_HEIGHT)
        self.frame_height_spin.setToolTip(
            "Full-frame video height (px). Defaults to 1080; edit before Run "
            "if needed — used for Tip L / position scale (detect → full)."
        )

    def create_labels(self):
        self.video_label = QLabel("No video selected", self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(240, 180)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet(
            "font-size: 24px; background-color: black; color: white;"
        )
        self.roi_status_label = QLabel("ROI: full frame")

    def create_graph_layout(self):
        self.graph_layout = pg.GraphicsLayoutWidget()
        self.plot = self.graph_layout.addPlot(
            title="Position vs time",
            viewBox=GraphViewBox(),
        )
        self.graph_view_box = self.plot.getViewBox()
        self.graph_layout.setToolTip(
            "Wheel: zoom both axes | Ctrl+wheel/right-drag: X axis | "
            "Shift+wheel/right-drag: Y axis | Left-drag: pan"
        )
        self.plot.showGrid(x=True, y=True)
        self.plot.addLegend()
        self.plot.setLabel("left", "Position (pixels)")
        self.plot.setLabel("bottom", "time (s)")

        self.position_plot_data = self.plot.plot(
            pen=pg.mkPen(color=self.postion_plot_color, width=3),
            symbol="o",
            symbolPen="b",
            symbolBrush=self.postion_plot_color,
            symbolSize=3,
            name="Actual Position",
        )
        self.position_plot_data.setDownsampling(auto=True, method="subsample")
        self.position_plot_data.setClipToView(True)

        self.visual_plot_data = self.plot.plot(
            pen=pg.mkPen(color=(255, 200, 0), width=2, style=Qt.DashLine),
            name="Visual gain",
        )

        self.fitted_plot_data = self.plot.plot(
            pen=pg.mkPen(color=self.fitted_plot_color, width=3),
            name="Fitted Curve",
        )

        self.upper_decay_plot = self.plot.plot(
            pen=pg.mkPen(color="g", width=1),
        )

        self.lower_decay_plot = self.plot.plot(
            pen=pg.mkPen(color="g", width=1),
            name="Decay Curve",
        )

        self.peak_top_plot = self.plot.plot(
            pen=None,
            symbol="t",
            symbolPen=pg.mkPen(color=(255, 127, 14), width=1),
            symbolBrush=pg.mkBrush(255, 127, 14),
            symbolSize=10,
            name="Peaks (top)",
        )
        self.peak_bottom_plot = self.plot.plot(
            pen=None,
            symbol="t1",
            symbolPen=pg.mkPen(color=(23, 190, 207), width=1),
            symbolBrush=pg.mkBrush(23, 190, 207),
            symbolSize=10,
            name="Peaks (bottom)",
        )
        self.peak_plateau_plot = self.plot.plot(
            pen=None,
            symbol="s",
            symbolPen=pg.mkPen(color=(127, 127, 127), width=1),
            symbolBrush=pg.mkBrush(127, 127, 127),
            symbolSize=8,
            name="Peaks (plateau)",
        )

    def create_hsv_slider(self):
        self.hsv_slider = HSVSlider(self)
        self.hsv_slider.setEnabled(False)

    def create_analyze_widget(self):
        self.analyze_widget = AnalyzeWidget(self)
        self.analyze_widget.analyze_signal.connect(self.fit_data_point)
        self.analyze_widget.export_csv_signal.connect(self.export_csv)
        self.analyze_widget.export_graph_signal.connect(self.export_graph)
        self.analyze_widget.peak_to_peak_signal.connect(self.show_peak_to_peak)
        self.analyze_widget.zero_y_signal.connect(self.zero_position_to_mean)
        self.analyze_widget.mm_per_pixel_changed.connect(
            lambda _v: self._refresh_export_graph_button()
        )
        self.analyze_widget.setEnabled(False)
        self._refresh_export_graph_button()
        self._refresh_peak_to_peak_button()

    def _refresh_export_graph_button(self):
        enabled = (
            self._estimate_done
            and self.analyze_widget.mm_per_pixel() > 0
            and len(self.data_points) > 0
        )
        self.analyze_widget.set_export_graph_enabled(enabled)

    def _refresh_peak_to_peak_button(self):
        self.analyze_widget.set_peak_to_peak_enabled(len(self.data_points) >= 8)

    def create_layout(self):
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.run_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.select_file_button)
        button_layout.addWidget(self.roi_button)
        button_layout.addWidget(self.clear_roi_button)
        button_layout.addWidget(self.display_options)
        button_layout.addWidget(self.axis_options)
        button_layout.addWidget(QLabel("Frame W:"))
        button_layout.addWidget(self.frame_width_spin)
        button_layout.addWidget(QLabel("Frame H:"))
        button_layout.addWidget(self.frame_height_spin)
        self.compare_button = QPushButton("Compare…", self)
        self.compare_button.setToolTip(
            "Open a separate window to overlay two exported tracking CSVs."
        )
        self.compare_button.clicked.connect(self.open_compare_window)
        button_layout.addWidget(self.compare_button)

        graph_container = QWidget()
        graph_container_layout = QVBoxLayout(graph_container)
        graph_container_layout.setContentsMargins(0, 0, 0, 0)
        graph_container_layout.setSpacing(4)
        graph_container_layout.addWidget(self.graph_layout, stretch=1)

        graph_navigation_layout = QHBoxLayout()
        graph_navigation_layout.setContentsMargins(0, 0, 0, 0)
        self.graph_left_button = QPushButton("◀", self)
        self.graph_right_button = QPushButton("▶", self)
        self.graph_up_button = QPushButton("▲", self)
        self.graph_down_button = QPushButton("▼", self)
        for button in (
            self.graph_left_button,
            self.graph_right_button,
            self.graph_up_button,
            self.graph_down_button,
        ):
            button.setFixedSize(28, 24)
        self.graph_left_button.clicked.connect(lambda: self.pan_graph("left"))
        self.graph_right_button.clicked.connect(lambda: self.pan_graph("right"))
        self.graph_up_button.clicked.connect(lambda: self.pan_graph("up"))
        self.graph_down_button.clicked.connect(lambda: self.pan_graph("down"))
        graph_navigation_layout.addStretch()
        graph_navigation_layout.addWidget(self.graph_left_button)
        graph_navigation_layout.addWidget(self.graph_up_button)
        graph_navigation_layout.addWidget(self.graph_down_button)
        graph_navigation_layout.addWidget(self.graph_right_button)
        graph_navigation_layout.addStretch()
        graph_container_layout.addLayout(graph_navigation_layout)
        graph_container_layout.addWidget(self.analyze_widget.action_bar)

        left_pane = QWidget()
        left_pane_layout = QVBoxLayout(left_pane)
        left_pane_layout.setContentsMargins(0, 0, 0, 0)
        left_pane_layout.setSpacing(6)
        left_pane_layout.addWidget(self.video_label, stretch=1)
        left_pane_layout.addWidget(self.hsv_slider, stretch=0)

        self._metadata_drawer_width = 300
        self.metadata_drawer = QScrollArea(self)
        self.metadata_drawer.setWidgetResizable(True)
        self.metadata_drawer.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.metadata_drawer.setFrameShape(QFrame.StyledPanel)
        self.metadata_drawer.setMinimumWidth(260)
        self.metadata_drawer.setWidget(self.analyze_widget)
        self.metadata_drawer.setVisible(False)

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.addWidget(left_pane)
        self.main_splitter.addWidget(graph_container)
        self.main_splitter.addWidget(self.metadata_drawer)
        self.main_splitter.setStretchFactor(0, 2)
        self.main_splitter.setStretchFactor(1, 3)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes(
            [int(self.disply_width * 0.38), int(self.disply_width * 0.62), 0]
        )

        self.metadata_tab_button = _SideTabButton("◀  Metadata", self)
        self.metadata_tab_button.setToolTip(
            "Show or hide the metadata, fit parameters, and calibration side panel."
        )
        self.metadata_tab_button.toggled.connect(self.toggle_metadata_panel)

        content_layout = QHBoxLayout()
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(4)
        content_layout.addWidget(self.main_splitter, stretch=1)
        content_layout.addWidget(self.metadata_tab_button, stretch=0)

        grid_layout = QGridLayout()
        grid_layout.addLayout(button_layout, 0, 0)
        grid_layout.addWidget(self.roi_status_label, 1, 0)
        grid_layout.addLayout(content_layout, 2, 0)
        grid_layout.setRowStretch(0, 0)
        grid_layout.setRowStretch(1, 0)
        grid_layout.setRowStretch(2, 1)
        self.setLayout(grid_layout)

    def toggle_metadata_panel(self, visible):
        visible = bool(visible)
        sizes = self.main_splitter.sizes()
        if not visible and len(sizes) == 3 and sizes[2] > 0:
            self._metadata_drawer_width = sizes[2]

        self.metadata_drawer.setVisible(visible)
        self.metadata_tab_button.setText(
            "▶  Metadata" if visible else "◀  Metadata"
        )

        total = sum(sizes) if sum(sizes) > 0 else max(1, self.width() - 40)
        left_w = sizes[0] if len(sizes) == 3 and sizes[0] > 0 else int(total * 0.38)
        if visible:
            drawer_w = min(max(260, self._metadata_drawer_width), max(260, int(total * 0.35)))
            graph_w = max(240, total - left_w - drawer_w)
            self.main_splitter.setSizes([left_w, graph_w, drawer_w])
        else:
            graph_w = max(240, total - left_w)
            self.main_splitter.setSizes([left_w, graph_w, 0])

    def open_compare_window(self):
        if self._compare_window is None:
            self._compare_window = CompareWindow()
        self._compare_window.show()
        self._compare_window.raise_()
        self._compare_window.activateWindow()

    def pan_graph(self, direction):
        x_range, y_range = self.graph_view_box.viewRange()
        x_span = x_range[1] - x_range[0]
        y_span = y_range[1] - y_range[0]
        x_shift = x_span * 0.1
        y_shift = y_span * 0.1

        if direction == "left":
            x_range = (x_range[0] - x_shift, x_range[1] - x_shift)
        elif direction == "right":
            x_range = (x_range[0] + x_shift, x_range[1] + x_shift)
        elif direction == "up":
            y_range = (y_range[0] + y_shift, y_range[1] + y_shift)
        elif direction == "down":
            y_range = (y_range[0] - y_shift, y_range[1] - y_shift)

        self.graph_view_box.setRange(
            xRange=x_range,
            yRange=y_range,
            padding=0,
        )

    def _set_default_frame_size(self):
        self._frame_width = self.DEFAULT_FRAME_WIDTH
        self._frame_height = self.DEFAULT_FRAME_HEIGHT
        self.frame_width_spin.setValue(self._frame_width)
        self.frame_height_spin.setValue(self._frame_height)

    @pyqtSlot()
    def select_video_file(self):
        if self.thread is not None and self.thread.isRunning():
            return
        options = QFileDialog.Options()
        options |= QFileDialog.ReadOnly
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.avi *.mov *.MOV);;All Files (*)",
            options=options,
        )

        if file_name:
            try:
                timing_info = inspect_video_timing(file_name)
            except VideoTimingError as exc:
                QMessageBox.warning(self, "Video timing", str(exc))
                return
            self.video_path = file_name
            self.analyze_widget.reset_time_scale_verification()
            self.analyze_widget.set_video_timing_info(timing_info)
            self._set_default_frame_size()
            self.video_label.setText(
                f"{os.path.basename(file_name)} selected\n"
                f"Frame {self.frame_width_spin.value()}×{self.frame_height_spin.value()} "
                "(edit if needed) → Set ROI (optional) → Run"
            )
            self.video_label.adjustSize()
            self.run_button.setEnabled(True)
            self.roi_button.setEnabled(True)

    @pyqtSlot()
    def select_roi(self):
        if self.video_path is None:
            return
        if self.thread is not None and self.thread.isRunning():
            QMessageBox.information(self, "ROI", "Stop playback before setting ROI.")
            return

        cap = cv2.VideoCapture(self.video_path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            QMessageBox.warning(self, "ROI", "Could not read a frame from the video.")
            return

        # Select on a screen-sized preview, then map the ROI back to source pixels.
        frame_h, frame_w = frame.shape[:2]
        scale = min(1.0, 1000 / frame_w, 650 / frame_h)
        preview_w = max(1, round(frame_w * scale))
        preview_h = max(1, round(frame_h * scale))
        preview = (
            cv2.resize(frame, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame.copy()
        )
        cv2.putText(
            preview,
            "Drag tip ROI, ENTER/SPACE confirm, c cancel",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        x, y, w, h = cv2.selectROI(
            "Select tip ROI", preview, showCrosshair=True, fromCenter=False
        )
        cv2.destroyWindow("Select tip ROI")
        if w > 0 and h > 0:
            x0 = round(x * frame_w / preview_w)
            y0 = round(y * frame_h / preview_h)
            x1 = round((x + w) * frame_w / preview_w)
            y1 = round((y + h) * frame_h / preview_h)
            x, y, w, h = x0, y0, x1 - x0, y1 - y0
        if w < 8 or h < 8:
            QMessageBox.information(self, "ROI", "ROI too small — keeping previous/full frame.")
            return
        self.roi = (x, y, w, h)
        self.roi_status_label.setText(f"ROI: x={x} y={y} w={w} h={h} (native resolution)")

    @pyqtSlot()
    def clear_roi(self):
        self.roi = None
        self.roi_status_label.setText("ROI: full frame")

    @pyqtSlot(int)
    def processing_frame(self, count):
        self.video_label.setText(f"Loading: {count}%")

    @pyqtSlot(np.ndarray)
    def update_image(self, cv_img):
        qt_img = self.convert_cv_qt(cv_img)
        self.video_label.setPixmap(qt_img)

    @pyqtSlot(float, float)
    def update_graph(self, t_sec, pos_px):
        self.data_points.append((t_sec, pos_px))
        self._plot_t.append(t_sec)
        self._plot_y.append(pos_px)
        self._plot_since_refresh += 1
        if self._plot_since_refresh >= self.PLOT_UPDATE_EVERY:
            self._refresh_position_plot()
        if len(self.data_points) == 8:
            self._refresh_peak_to_peak_button()

    def _refresh_position_plot(self):
        if not self._plot_t:
            return
        self.position_plot_data.setData(x=self._plot_t, y=self._plot_y)
        gain = self.analyze_widget.visual_gain()
        if gain > 1 and len(self._plot_y) > 2:
            y_arr = np.asarray(self._plot_y, dtype=float)
            mean_y = float(np.mean(y_arr))
            y_vis = mean_y + gain * (y_arr - mean_y)
            self.visual_plot_data.setData(x=self._plot_t, y=y_vis)
        else:
            self.visual_plot_data.clear()
        self._plot_since_refresh = 0

    def convert_cv_qt(self, cv_img):
        if len(cv_img.shape) == 2:
            rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        else:
            rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        rgb_image = np.ascontiguousarray(rgb_image)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(
            rgb_image.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888
        ).copy()
        label_size = self.video_label.size()
        target_w = max(1, label_size.width())
        target_h = max(1, label_size.height())
        # Fallback if label not laid out yet
        if target_w < 8 or target_h < 8:
            target_w, target_h = self.disply_width, self.display_height
        scaled = qimg.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return QPixmap.fromImage(scaled)

    def closeEvent(self, event):
        if self.thread:
            self._disconnect_thread_signals()
            self.thread.stop()
            event.accept()

    def update_button_states(self, running):
        self.run_button.setEnabled(not running and self.video_path is not None)
        self.select_file_button.setEnabled(not running)
        self.display_options.setEnabled(not running)
        self.axis_options.setEnabled(not running)
        self.roi_button.setEnabled(not running and self.video_path is not None)
        self.clear_roi_button.setEnabled(not running)
        self.frame_width_spin.setEnabled(not running)
        self.frame_height_spin.setEnabled(not running)
        self.analyze_widget.setEnabled(not running)

        self.stop_button.setEnabled(running)
        self.hsv_slider.setEnabled(running)

    def _disconnect_thread_signals(self):
        if self._hsv_tip_slot is not None:
            try:
                self.hsv_slider.tip_config_signal.disconnect(self._hsv_tip_slot)
            except TypeError:
                pass
            self._hsv_tip_slot = None
        if self.thread is None:
            return
        for signal, slot in (
            (self.thread.finished_signal, self.video_thread_finished),
            (self.thread.change_pixmap_signal, self.update_image),
            (self.thread.new_contour_signal, self.update_graph),
            (self.thread.parameter_signal, self.on_thread_params),
            (self.thread.processing_signal, self.processing_frame),
            (self.thread.error_signal, self.video_thread_error),
        ):
            try:
                signal.disconnect(slot)
            except TypeError:
                pass

    def start_video_thread(self):
        if (
            self.thread is None
            or not self.thread.isRunning()
            and self.video_path is not None
        ):
            scale = self.analyze_widget.time_scale()
            if (
                abs(scale - 1.0) >= 0.00005
                and not self.analyze_widget.time_scale_verified()
            ):
                QMessageBox.warning(
                    self,
                    "Verify time scale",
                    "A non-unit time scale requires confirmation that it is "
                    "correct for this recording. FPS alone cannot establish "
                    "a slow-motion multiplier.",
                )
                return
            fw = int(self.frame_width_spin.value())
            fh = int(self.frame_height_spin.value())
            if fw < 8 or fh < 8:
                QMessageBox.warning(
                    self,
                    "Frame size",
                    "Set Frame W and Frame H (full video resolution in pixels) "
                    "before Run. Defaults are 1920×1080; edit if needed.",
                )
                return

            self._disconnect_thread_signals()

            try:
                self.thread = VideoThread(
                    video_path=self.video_path,
                    display_option=self.selected_display_option,
                    mask_option=self.selected_mask_option,
                    motion_axis=self.selected_motion_axis,
                    draw_params=self.draw_params,
                    roi=self.roi,
                    visual_gain=self.analyze_widget.visual_gain(),
                    time_scale=scale,
                    time_scale_verified=self.analyze_widget.time_scale_verified(),
                    frame_width=fw,
                    frame_height=fh,
                )
            except VideoTimingError as exc:
                QMessageBox.warning(self, "Video timing", str(exc))
                return
            self.data_points.clear()
            self.analyze_widget.set_export_time_range(0.0, 0.0)
            self._plot_t.clear()
            self._plot_y.clear()
            self._plot_since_refresh = 0
            self._y_zeroed = False
            self._tip_length_px_med = None
            self._estimate_done = False
            self.position_plot_data.clear()
            self.visual_plot_data.clear()
            self.fitted_plot_data.clear()
            self.upper_decay_plot.clear()
            self.lower_decay_plot.clear()
            self.peak_top_plot.clear()
            self.peak_bottom_plot.clear()
            self.peak_plateau_plot.clear()
            self._set_position_axis_label(zeroed=False)
            self.analyze_widget.tip_length_px_label.setText("-")
            self.analyze_widget.tip_length_detect_px_label.setText("-")
            self._refresh_export_graph_button()
            self._refresh_peak_to_peak_button()

            self.thread.finished_signal.connect(self.video_thread_finished)
            self.thread.change_pixmap_signal.connect(self.update_image)
            self.thread.new_contour_signal.connect(self.update_graph)
            self.thread.parameter_signal.connect(self.on_thread_params)
            self.thread.processing_signal.connect(self.processing_frame)
            self.thread.error_signal.connect(self.video_thread_error)
            self._hsv_tip_slot = self.thread.update_tip_config
            self.hsv_slider.tip_config_signal.connect(self._hsv_tip_slot)
            self.thread.update_tip_config(self.hsv_slider.current_config())

            self.thread.start()
            self.update_button_states(running=True)

    @pyqtSlot(str)
    def video_thread_error(self, message):
        QMessageBox.warning(self, "Video processing", message)

    def stop_video_thread(self):
        if self.thread and self.thread.isRunning():
            self.thread.stop()
            tip_l = self.thread.params.get("tip_length_px_med")
            if tip_l is not None:
                self._tip_length_px_med = float(tip_l)
                self.analyze_widget.show_params(dict(self.thread.params))
            self._refresh_position_plot()
        self.update_button_states(running=False)

    def display_selection_changed(self, selected_option):
        self.selected_display_option = selected_option

    def axis_selection_changed(self, selected_option):
        self.selected_motion_axis = "y" if "Vertical" in selected_option else "x"
        self._set_position_axis_label(zeroed=self._y_zeroed)

    def _set_position_axis_label(self, zeroed=False):
        if zeroed:
            axis = "y" if self.selected_motion_axis == "y" else "x"
            self.plot.setLabel("left", f"Displacement {axis} (px, mean=0)")
        elif self.selected_motion_axis == "y":
            self.plot.setLabel("left", "Position y (pixels, up+)")
        else:
            self.plot.setLabel("left", "Position x (pixels)")

    @pyqtSlot()
    def zero_position_to_mean(self):
        """Subtract mean position so the series / plot is centered at 0."""
        if self.thread is not None and self.thread.isRunning():
            QMessageBox.information(
                self, "Zero Y", "Stop tracking before zeroing the Y axis."
            )
            return
        if len(self.data_points) < 2:
            QMessageBox.warning(self, "Zero Y", "Need tracked points first.")
            return
        if self._y_zeroed:
            QMessageBox.information(
                self, "Zero Y", "Series is already zeroed to the mean."
            )
            return

        y = np.asarray([p[1] for p in self.data_points], dtype=float)
        mean_y = float(np.mean(y))
        self.data_points = [(t, pos - mean_y) for t, pos in self.data_points]
        self._plot_t = [t for t, _ in self.data_points]
        self._plot_y = [pos for _, pos in self.data_points]
        self._y_zeroed = True

        self.fitted_plot_data.clear()
        self.upper_decay_plot.clear()
        self.lower_decay_plot.clear()
        self.peak_top_plot.clear()
        self.peak_bottom_plot.clear()
        self.peak_plateau_plot.clear()
        self._set_position_axis_label(zeroed=True)
        self._refresh_position_plot()
        self.analyze_widget.equilibrium_value_label.setText("0.00 px (zeroed)")
        self._estimate_done = False
        self._refresh_export_graph_button()
        self._refresh_peak_to_peak_button()
        QMessageBox.information(
            self,
            "Zero Y",
            f"Subtracted mean {mean_y:.2f} px.\n"
            "Plot and series are now centered at 0. Time / wavelength unchanged.\n"
            "Re-run Estimate if you already fitted.",
        )

    @pyqtSlot(dict)
    def on_thread_params(self, params):
        tip_l = params.get("tip_length_px_med")
        self._tip_length_px_med = float(tip_l) if tip_l is not None else None
        self.analyze_widget.show_params(params)

    def video_thread_finished(self):
        if self.thread is not None:
            tip_l = self.thread.params.get("tip_length_px_med")
            self._tip_length_px_med = float(tip_l) if tip_l is not None else None
            self.analyze_widget.show_params(dict(self.thread.params))
        if self.data_points:
            times = [point[0] for point in self.data_points]
            self.analyze_widget.set_export_time_range(min(times), max(times))
        self._refresh_position_plot()
        self._disconnect_thread_signals()
        self.update_button_states(False)
        self._refresh_peak_to_peak_button()

    def fit_data_point(self):
        if len(self.data_points) < 8:
            QMessageBox.warning(self, "Estimate", "Need more tracked points first.")
            return

        data = np.array(self.data_points)
        t_data = data[:, 0]
        y_data = data[:, 1]
        fit_model = self.analyze_widget.fit_model()

        amp0 = 0.5 * (np.max(y_data) - np.min(y_data)) or 1.0
        c0 = float(np.mean(y_data))
        w0 = 2.0 * np.pi * max(dominant_fft_frequency(t_data, y_data), 0.5)

        try:
            if fit_model == "simple":
                p0 = [amp0, w0, 0.0, c0]
                raw_params, _ = curve_fit(
                    simple_harmonic_oscillator,
                    t_data,
                    y_data,
                    p0=p0,
                    bounds=(simple_lower_bounds, simple_upper_bounds),
                    maxfev=5000,
                    ftol=1e-6,
                )
                A, w, phi, C = raw_params
                gamma = 0.0
                params = [A, gamma, w, phi, C]
                self.fitted_plot_data.setData(
                    x=t_data,
                    y=simple_harmonic_oscillator(t_data, A, w, phi, C),
                )
                # Constant amplitude bounds (no decay)
                self.upper_decay_plot.setData(
                    x=t_data, y=np.full_like(t_data, C + abs(A), dtype=float)
                )
                self.lower_decay_plot.setData(
                    x=t_data, y=np.full_like(t_data, C - abs(A), dtype=float)
                )
            else:
                p0 = [amp0, 0.05, w0, 0.0, c0]
                raw_params, _ = curve_fit(
                    underdamped_harmonic_oscillator,
                    t_data,
                    y_data,
                    p0=p0,
                    bounds=(lower_bounds, upper_bounds),
                    maxfev=5000,
                    ftol=1e-6,
                )
                A, gamma, w, phi, C = raw_params
                params = [A, gamma, w, phi, C]
                self.fitted_plot_data.setData(
                    x=t_data,
                    y=underdamped_harmonic_oscillator(t_data, A, gamma, w, phi, C),
                )
                self.upper_decay_plot.setData(
                    x=t_data, y=upper_decaying_component_curve(t_data, A, gamma, C)
                )
                self.lower_decay_plot.setData(
                    x=t_data, y=lower_decaying_component_curve(t_data, A, gamma, C)
                )
        except Exception as exc:
            QMessageBox.warning(self, "Estimate", f"Curve fit failed: {exc}")
            self._estimate_done = False
            self._refresh_export_graph_button()
            return

        analytics = {
            "p2p_px": peak_to_peak(y_data),
            "fft_hz": dominant_fft_frequency(t_data, y_data),
            "tip_length_px": self._tip_length_px_med,
            "tip_length_detect_px": self.analyze_widget.visual_params.get(
                "tip_length_detect_px"
            ),
        }
        self.analyze_widget.update_params(
            params, analytics=analytics, fit_model=fit_model
        )

        axis = self.selected_motion_axis
        csv_name = f"estimate_{axis}.csv"
        path = VideoThread.save_timeseries_csv(
            csv_name,
            self.data_points,
            mm_per_pixel=self.analyze_widget.mm_per_pixel(),
            motion_axis=axis,
        )
        self._estimate_done = True
        self._refresh_export_graph_button()
        model_label = "simple" if fit_model == "simple" else "damped"
        tip_msg = (
            f"\nTip L (px, median mask bbox): {self._tip_length_px_med:.2f}"
            if self._tip_length_px_med is not None
            else "\nTip L (px): unavailable (no mask contour samples)"
        )
        QMessageBox.information(
            self,
            "Estimate",
            f"Fit complete ({model_label}).\nSaved time + {axis} series:\n{path}"
            f"{tip_msg}\n"
            "mm/pixel ≈ tip_mm / Tip L (px) after tuning Mask/HSV.",
        )

    def _choose_save_path(self, title, start_dir, suggested_name, file_filter, extension):
        """Save dialog. Returns the chosen path, or None if cancelled."""
        os.makedirs(start_dir, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self,
            title,
            os.path.join(start_dir, suggested_name),
            file_filter,
        )
        if not path:
            return None
        if extension and not path.lower().endswith(extension):
            path += extension
        return path

    @pyqtSlot()
    def export_csv(self):
        if not self.data_points:
            QMessageBox.warning(self, "Export CSV", "No tracked data to export.")
            return
        axis = self.selected_motion_axis
        path = self._choose_save_path(
            "Export CSV",
            os.path.join(project_root, "data", "csv"),
            f"tracked_tip_{axis}.csv",
            "CSV files (*.csv);;All files (*)",
            ".csv",
        )
        if not path:
            return
        path = VideoThread.save_timeseries_csv(
            os.path.basename(path),
            self.data_points,
            mm_per_pixel=self.analyze_widget.mm_per_pixel(),
            motion_axis=axis,
            path=path,
        )
        QMessageBox.information(self, "Export CSV", f"Saved:\n{path}")

    @pyqtSlot()
    def export_graph(self):
        mpp = self.analyze_widget.mm_per_pixel()
        if not self._estimate_done or mpp <= 0 or not self.data_points:
            QMessageBox.warning(
                self,
                "Export Graph",
                "Set mm/pixel > 0 and run Estimate successfully before exporting.",
            )
            return
        axis = self.selected_motion_axis
        path = self._choose_save_path(
            "Export Graph",
            os.path.join(project_root, "data", "plots"),
            f"displacement_vs_time_{axis}.png",
            "PNG images (*.png);;All files (*)",
            ".png",
        )
        if not path:
            return
        try:
            time_start, time_end = self.analyze_widget.export_time_range()
            if time_start > time_end:
                QMessageBox.warning(
                    self,
                    "Export Graph",
                    "The start time must be less than or equal to the end time.",
                )
                return
            selected_points = [
                point
                for point in self.data_points
                if time_start <= point[0] <= time_end
            ]
            if not selected_points:
                raise ValueError("No tracked points fall within the selected time range")
            t = [point[0] for point in selected_points]
            y_px = [point[1] for point in selected_points]
            times_s, displacement_mm = series_to_mm(t, y_px, mpp)
            export_displacement_vs_time(path, times_s, displacement_mm)
        except Exception as exc:
            QMessageBox.warning(self, "Export Graph", f"Failed to export graph:\n{exc}")
            return
        QMessageBox.information(self, "Export Graph", f"Saved:\n{path}")

    @pyqtSlot()
    def show_peak_to_peak(self):
        if len(self.data_points) < 8:
            QMessageBox.warning(
                self, "Peak to Peak", "Need at least 8 tracked points first."
            )
            return

        t = [p[0] for p in self.data_points]
        y_px = [p[1] for p in self.data_points]
        axis = self.selected_motion_axis
        try:
            rows = find_peak_to_peak_extrema(t, y_px)
            if not rows:
                QMessageBox.warning(
                    self, "Peak to Peak", "No extrema found in the tracked series."
                )
                return

            tops_t, tops_y = [], []
            bottoms_t, bottoms_y = [], []
            plateaus_t, plateaus_y = [], []
            for row in rows:
                if row["label"] == "top":
                    tops_t.append(row["time_s"])
                    tops_y.append(row["position_px"])
                elif row["label"] == "bottom":
                    bottoms_t.append(row["time_s"])
                    bottoms_y.append(row["position_px"])
                else:
                    plateaus_t.append(row["time_s"])
                    plateaus_y.append(row["position_px"])

            self.peak_top_plot.setData(x=tops_t, y=tops_y)
            self.peak_bottom_plot.setData(x=bottoms_t, y=bottoms_y)
            self.peak_plateau_plot.setData(x=plateaus_t, y=plateaus_y)

            csv_path = self._choose_save_path(
                "Save peak-to-peak CSV",
                os.path.join(project_root, "data", "csv"),
                f"peak_to_peak_{axis}.csv",
                "CSV files (*.csv);;All files (*)",
                ".csv",
            )
            if csv_path:
                write_peak_to_peak_csv(csv_path, rows)

        except Exception as exc:
            QMessageBox.warning(
                self, "Peak to Peak", f"Failed to compute peak-to-peak:\n{exc}"
            )
            return

        saved = []
        if csv_path:
            saved.append(f"CSV:\n{csv_path}")
        detail = "\n".join(saved) if saved else "No files saved."
        QMessageBox.information(
            self,
            "Peak to Peak",
            f"Found {len(rows)} extrema.\n{detail}",
        )
