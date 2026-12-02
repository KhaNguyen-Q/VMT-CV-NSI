"""
Mask / HSV controls — SONIK QA Vision Tool

Behaviour:
    Sliders for the tip colour mask (mode, H/S/V bounds, min/max area);
    pushes changes live to the tracking thread and saves them to JSON.
Implementation:
    HSVSlider(QWidget): current_config() builds the DEFAULT_TIP_HSV-shaped
    dict (processing.detector.normalize_tip_hsv); emitted as pyqtSignal(dict)
    -> VideoThread.update_tip_config (also reset_track()); save_hsv ->
    data/json/hsv.json.
Math:
    OpenCV 8-bit HSV: H in [0, 179] (= degrees/2), S and V in [0, 255].
References:
    - HSL and HSV: https://en.wikipedia.org/wiki/HSL_and_HSV
    - OpenCV colour spaces: https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html
See: docs/SONIK QA Vision tool -codebase.md §3.1, 15
"""

import os
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QLabel,
    QGridLayout,
    QWidget,
    QSlider,
    QPushButton,
    QMessageBox,
    QComboBox,
)
from utils.utils import load_json, save_json, get_project_root
from processing.detector import DEFAULT_TIP_HSV, normalize_tip_hsv

project_root = get_project_root(os.path.dirname(os.path.abspath(__file__)))
data_folder = os.path.join(project_root, "data")


class HSVSlider(QWidget):
    """Tip color controls: red, blue, or dark-object detection."""

    tip_config_signal = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.initUI()

    def initUI(self):
        loaded = load_json(os.path.join(data_folder, "json", "hsv.json"))
        self.cfg = normalize_tip_hsv(loaded if loaded else DEFAULT_TIP_HSV)

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItems(
            ["Both (red or blue)", "Red only", "Blue only", "Black only"]
        )
        mode_to_index = {"both": 0, "red": 1, "blue": 2, "black": 3}
        self.mode_combo.setCurrentIndex(mode_to_index.get(self.cfg["mode"], 0))
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.sliders = {}
        self.labels = {}
        self.value_labels = {}

        # Shared S/V for translucent tip tuning (applied to active color(s))
        red = self.cfg["red"]
        self.create_slider("smin", 0, 255, red["smin"])
        self.create_slider("smax", 0, 255, red["smax"])
        self.create_slider("vmin", 0, 255, red["vmin"])
        self.create_slider("vmax", 0, 255, red["vmax"])
        self.create_slider(
            "black_vmax", 0, 255, self.cfg["black"]["vmax"]
        )
        self.create_slider("min_area", 1, 20000, self.cfg["min_area"])
        self.create_slider("max_area", 100, 500000, self.cfg["max_area"])

        self.save_button = QPushButton("Save Tip HSV")
        self.save_button.clicked.connect(self.save_hsv)
        self.reset_button = QPushButton("Reset Defaults")
        self.reset_button.clicked.connect(self.reset_defaults)

        layout = QGridLayout()
        layout.addWidget(QLabel("Tip color:"), 0, 0)
        layout.addWidget(self.mode_combo, 0, 1, 1, 2)
        self.add_to_layout(layout, "smin", 1)
        self.add_to_layout(layout, "smax", 2)
        self.add_to_layout(layout, "vmin", 3)
        self.add_to_layout(layout, "vmax", 4)
        self.labels["black_vmax"].setText("Black max V:")
        self.sliders["black_vmax"].setToolTip(
            "Pixels at or below this brightness are treated as black. "
            "Raise it for a lighter line; lower it to reject shadows."
        )
        self.add_to_layout(layout, "black_vmax", 5)
        self.add_to_layout(layout, "min_area", 6)
        self.add_to_layout(layout, "max_area", 7)
        layout.addWidget(self.save_button, 8, 0)
        layout.addWidget(self.reset_button, 8, 1)
        hint = QLabel(
            "Use Mask view to tune detection. Black mode selects pixels by low "
            "brightness; red/blue modes use the shared S/V sliders. "
            "Area limits reject noise and oversized regions."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint, 9, 0, 1, 3)
        self.setLayout(layout)

    def create_slider(self, name, min_val, max_val, value):
        slider = QSlider(Qt.Horizontal)
        label = QLabel(f"{name}:")
        value_label = QLabel(str(value))
        slider.setRange(min_val, max_val)
        slider.setValue(int(value))
        self.sliders[name] = slider
        self.labels[name] = label
        self.value_labels[name] = value_label
        slider.valueChanged.connect(
            lambda v, n=name: self.update_value_label(n, v)
        )
        slider.valueChanged.connect(self.emit_tip_config)

    def add_to_layout(self, layout, name, row):
        layout.addWidget(self.labels[name], row, 0)
        layout.addWidget(self.sliders[name], row, 1)
        layout.addWidget(self.value_labels[name], row, 2)

    def update_value_label(self, name, value):
        self.value_labels[name].setText(str(value))

    def _on_mode_changed(self, _index):
        self.emit_tip_config()

    def _mode_key(self):
        idx = self.mode_combo.currentIndex()
        return {0: "both", 1: "red", 2: "blue", 3: "black"}[idx]

    def current_config(self):
        smin = self.sliders["smin"].value()
        smax = self.sliders["smax"].value()
        vmin = self.sliders["vmin"].value()
        vmax = self.sliders["vmax"].value()
        cfg = normalize_tip_hsv(self.cfg)
        cfg["mode"] = self._mode_key()
        for color in ("red", "blue"):
            cfg[color]["smin"] = smin
            cfg[color]["smax"] = smax
            cfg[color]["vmin"] = vmin
            cfg[color]["vmax"] = vmax
        cfg["black"]["vmax"] = self.sliders["black_vmax"].value()
        cfg["min_area"] = self.sliders["min_area"].value()
        cfg["max_area"] = self.sliders["max_area"].value()
        return cfg

    @pyqtSlot()
    def emit_tip_config(self):
        self.tip_config_signal.emit(self.current_config())

    def save_hsv(self):
        cfg = self.current_config()
        self.cfg = cfg
        save_json(os.path.join(data_folder, "json", "hsv.json"), cfg)
        message_box = QMessageBox()
        message_box.setWindowTitle("Tip HSV")
        message_box.setText("Saved tip color settings successfully")
        message_box.exec_()

    def reset_defaults(self):
        self.cfg = normalize_tip_hsv(DEFAULT_TIP_HSV)
        self.mode_combo.setCurrentIndex(0)
        red = self.cfg["red"]
        self.sliders["smin"].setValue(red["smin"])
        self.sliders["smax"].setValue(red["smax"])
        self.sliders["vmin"].setValue(red["vmin"])
        self.sliders["vmax"].setValue(red["vmax"])
        self.sliders["black_vmax"].setValue(self.cfg["black"]["vmax"])
        self.sliders["min_area"].setValue(self.cfg["min_area"])
        self.sliders["max_area"].setValue(self.cfg["max_area"])
        self.emit_tip_config()
