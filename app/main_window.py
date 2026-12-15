from PyQt6.QtCore import pyqtSlot
from PyQt6.QtWidgets import (
    QWidget, QGraphicsScene, QHBoxLayout, QGraphicsView,
    QTabWidget, QGridLayout, QPushButton, QVBoxLayout
)

from app.app_state import state
from app.detector_parameters import FlatDetectorSettingsTab, CurvedDetectorSettingsTab
from app.sample_parameters import SandSampleSettingsTab
from app.spectrum_parameters import AnodeSpectrumSettingsTab, MonochromaticSpectrumSettingsTab
from app.source_parameters import GaussianBeamSettingsTab, DivergentSourceSettingsTab
from app.goniometer_parameters import GoniometerSettings

class GeometryDisplayScene(QGraphicsScene):
    def __init__(self):
        super().__init__(-500.0, -200.0, 1200.0, 600.0)
        self.view = QGraphicsView(self)
        self.view.scale(1, -1)


class GeometryDisplayLayout(QHBoxLayout):
    def __init__(self):
        super().__init__()


        # --- Detector Tabs ---
        self.detector_tabs = QTabWidget()
        self.flat_detector_setting = FlatDetectorSettingsTab()
        self.curved_detector_setting = CurvedDetectorSettingsTab()
        self.detector_tabs.addTab(self._wrap_layout(self.flat_detector_setting), "Flat Detector")
        self.detector_tabs.addTab(self._wrap_layout(self.curved_detector_setting), "Curved Detector")

        # --- Source Tabs ---
        self.source_tabs = QTabWidget()
        self.gaussian_beam_setting = GaussianBeamSettingsTab()
        self.divergent_source_setting = DivergentSourceSettingsTab()
        self.source_tabs.addTab(self._wrap_layout(self.gaussian_beam_setting), "Gaussian Beam")
        self.source_tabs.addTab(self._wrap_layout(self.divergent_source_setting), "Divergent Source")

        # --- Spectrum Tabs ---
        self.spectrum_tabs = QTabWidget()
        self.mono_spectrum_setting = MonochromaticSpectrumSettingsTab()
        self.anode_spectrum_setting = AnodeSpectrumSettingsTab()
        self.spectrum_tabs.addTab(self._wrap_layout(self.mono_spectrum_setting), "Monochromatic")
        self.spectrum_tabs.addTab(self._wrap_layout(self.anode_spectrum_setting), "Anode")

        # --- Goniometer settings
        self.gonio_parameters = QWidget()
        self.gonio_parameters.setLayout(GoniometerSettings())

        # ---  Sample Tabs ---
        self.sample_tabs = QTabWidget()
        self.sample_setting = SandSampleSettingsTab()
        self.sample_tabs.addTab(self._wrap_layout(self.sample_setting), "Quartz Sand")

        # Parent vertical layout for the left settings panel
        self.settings_panel = QVBoxLayout()
        self.addLayout(self.settings_panel, stretch=1)

        # Horizontal container for the two independent columns
        columns_layout = QHBoxLayout()
        left_col = QVBoxLayout()
        right_col = QVBoxLayout()
        columns_layout.addLayout(left_col)
        columns_layout.addLayout(right_col)
        self.settings_panel.addLayout(columns_layout)

        # --- Left Column (3 items) ---
        left_col.addWidget(self.detector_tabs)
        left_col.addWidget(self.spectrum_tabs)
        left_col.addWidget(self.gonio_parameters)

        # --- Right Column (2 items) ---
        right_col.addWidget(self.source_tabs)
        right_col.addWidget(self.sample_tabs)

        # --- Right Side: 2D Geometry Scene ---
        self.geometry_display_scene = GeometryDisplayScene()
        self.addWidget(self.geometry_display_scene.view, stretch=2)
        self.geometry_display_scene.addItem(self.flat_detector_setting.visualization)
        self.geometry_display_scene.addItem(self.curved_detector_setting.visualization)
        self.geometry_display_scene.addItem(self.gaussian_beam_setting.visualization)
        self.geometry_display_scene.addItem(self.divergent_source_setting.visualization)
        self.geometry_display_scene.addItem(self.sample_setting.visualization)

        # --- Connect Tab Switchers ---
        self.detector_tabs.currentChanged.connect(self.on_detector_tab_changed)
        self.source_tabs.currentChanged.connect(self.on_source_tab_changed)
        self.spectrum_tabs.currentChanged.connect(self.on_spectrum_tab_changed)
        self.sample_tabs.currentChanged.connect(self.on_sample_tab_changed)

        self.on_detector_tab_changed(0)
        self.on_source_tab_changed(0)
        self.on_spectrum_tab_changed(0)
        self.on_sample_tab_changed(0)

        # --- Run Button ---
        self.run_button = QPushButton("Run Simulation")
        self.run_button.setMinimumHeight(34)
        self.run_button.setStyleSheet(
            "QPushButton { background-color: #0078D7; color: white; font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background-color: #0063B1; }"
            "QPushButton:disabled { background-color: #888888; }"
        )
        self.settings_panel.addWidget(self.run_button)
        self.run_button.clicked.connect(state.runSimulationRequested.emit)




    def _wrap_layout(self, layout) -> QWidget:
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setVerticalSpacing(4)
        container = QWidget()
        container.setLayout(layout)
        return container

    def on_detector_tab_changed(self, index: int):
        is_flat = (index == 0)
        self.flat_detector_setting.visualization.setVisible(is_flat)
        self.curved_detector_setting.visualization.setVisible(not is_flat)
        state.detector_type = "flat" if is_flat else "curved"

    def on_source_tab_changed(self, index: int):
        is_gaussian = (index == 0)
        self.gaussian_beam_setting.visualization.setVisible(is_gaussian)
        self.divergent_source_setting.visualization.setVisible(not is_gaussian)
        state.source_type = "gaussian" if is_gaussian else "divergent"

    def on_spectrum_tab_changed(self, index: int):
        state.spectrum_type = "monochromatic" if index == 0 else "anode"

    def on_sample_tab_changed(self, index: int):
        sample_types = ["sand"]
        if 0 <= index < len(sample_types):
            state.sample_type = sample_types[index]

    @pyqtSlot(bool)
    def set_simulation_busy(self, busy: bool):
        self.run_button.setEnabled(not busy)
        if busy:
            self.run_button.setText("Preparing Simulation...")
        else:
            self.run_button.setText("Run Simulation")

    @pyqtSlot(int, int)
    def set_simulation_progress(self, completed: int, total: int):
        self.run_button.setText(f"Running Simulation ({completed}/{total})...")