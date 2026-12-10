import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import pyqtSlot
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QSizePolicy


class SimulationResultsWidget(QWidget):
    def __init__(self):
        super().__init__()

        main_layout = QHBoxLayout(self)

        # --- Left: Auto-scaling 2D Detector Image ---
        image_container = QVBoxLayout()
        image_container.addWidget(QLabel("Simulated Detector Image:"))

        self.image_view = pg.ImageView()
        # self.image_view.getView().invertY(False)
        self.image_view.ui.roiBtn.hide()
        self.image_view.ui.menuBtn.hide()
        self.image_view.setPredefinedGradient("magma")
        self.image_view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        image_container.addWidget(self.image_view)

        # --- Right: Radial Integration Graph ---
        plot_container = QVBoxLayout()
        plot_container.addWidget(QLabel("Radial Integration:"))

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel("bottom", "2θ", units="deg")
        self.plot_widget.setLabel("left", "Intensity", units="a.u.")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.radial_curve = self.plot_widget.plot(pen=pg.mkPen(color="#0078D7", width=2))
        plot_container.addWidget(self.plot_widget)

        main_layout.addLayout(image_container, stretch=1)
        main_layout.addLayout(plot_container, stretch=1)

    @pyqtSlot(np.ndarray, np.ndarray, np.ndarray)
    def update_results(self, image: np.ndarray, two_theta: np.ndarray, intensity: np.ndarray):
        """Updates both the 2D detector image and 1D radial integration plot."""
        vmin = float(np.min(image))
        vmax = float(np.percentile(image, 99.9))

        # Guard against flat/empty images where vmin == vmax
        if vmax <= vmin:
            vmax = float(np.max(image))
            if vmax <= vmin:
                vmax = vmin + 1.0

        self.image_view.setImage(
            image,
            autoRange=True,
            autoLevels=False,
            levels=(vmin, vmax),
        )
        self.radial_curve.setData(two_theta, intensity)