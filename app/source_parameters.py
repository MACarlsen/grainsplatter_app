from PyQt6.QtWidgets import (
    QGridLayout, QLabel, QLineEdit,
    QGraphicsItem, QGraphicsRectItem, QGraphicsEllipseItem
)
from PyQt6.QtGui import QPen, QBrush, QColor
from PyQt6.QtCore import Qt, QPointF


from app.app_state import state


class GaussianBeamSettingsTab(QGridLayout):
    def __init__(self):
        super().__init__()
        params = state.gaussianBeamParameters

        self.addWidget(QLabel('Width (µm):'), 0, 0)
        self.widthInput = QLineEdit(f'{params.width:.1f}')
        self.addWidget(self.widthInput, 0, 1)
        self.widthInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Height (µm):'), 1, 0)
        self.heightInput = QLineEdit(f'{params.heigth:.1f}')
        self.addWidget(self.heightInput, 1, 1)
        self.heightInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Vertical divergence (deg):'), 2, 0)
        self.divergenceVInput = QLineEdit(f'{params.vertical_divergence:.2f}')
        self.addWidget(self.divergenceVInput, 2, 1)
        self.divergenceVInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Horizontal divergence (deg):'), 3, 0)
        self.divergenceHInput = QLineEdit(f'{params.horizontal_divergence:.2f}')
        self.addWidget(self.divergenceHInput, 3, 1)
        self.divergenceHInput.editingFinished.connect(self.on_input_finished)

        self.visualization = GaussianBeamVisualization()
        state.gaussianBeamChanged.connect(self.on_state_changed)

    def on_state_changed(self, name: str, value):
        if name == "width":
            self.widthInput.blockSignals(True)
            self.widthInput.setText(f'{value:.1f}')
            self.widthInput.blockSignals(False)
        elif name == "heigth":
            self.heightInput.blockSignals(True)
            self.heightInput.setText(f'{value:.1f}')
            self.heightInput.blockSignals(False)
        elif name == "vertical_divergence":
            self.divergenceVInput.blockSignals(True)
            self.divergenceVInput.setText(f'{value:.2f}')
            self.divergenceVInput.blockSignals(False)
        elif name == "horizontal_divergence":
            self.divergenceHInput.blockSignals(True)
            self.divergenceHInput.setText(f'{value:.2f}')
            self.divergenceHInput.blockSignals(False)

    def on_input_finished(self):
        sender = self.sender()
        params = state.gaussianBeamParameters
        try:
            if sender is self.widthInput:
                params.width = float(self.widthInput.text().strip())
            elif sender is self.heightInput:
                params.heigth = float(self.heightInput.text().strip())
            elif sender is self.divergenceVInput:
                params.vertical_divergence = float(self.divergenceVInput.text().strip())
            elif sender is self.divergenceHInput:
                params.horizontal_divergence = float(self.divergenceHInput.text().strip())
        
        except ValueError:
            self.on_state_changed("width", params.width)
            self.on_state_changed("heigth", params.heigth)
            self.on_state_changed("vertical_divergence", params.vertical_divergence)
            self.on_state_changed("horizontal_divergence", params.horizontal_divergence)


class GaussianBeamVisualization(QGraphicsRectItem):
    def __init__(self, beam_start_x=-500.0, beam_end_x=100.0):
        super().__init__()
        self.beam_start_x = beam_start_x
        self.beam_end_x = beam_end_x

        # Translucent beam ribbon with no border or mouse interaction
        self.setBrush(QBrush(QColor(255, 200, 0, 140)))
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

        # Black beamstop rectangle at (+100, 0)
        self.beamstop = QGraphicsRectItem(self)
        self.beamstop.setBrush(QBrush(Qt.GlobalColor.black))
        self.beamstop.setPen(QPen(Qt.PenStyle.NoPen))
        self.beamstop.setZValue(1)

        self._update_from_state()
        state.gaussianBeamChanged.connect(self.on_state_changed)

    def _update_from_state(self):
        # Convert heigth from microns (µm) to scene units (mm)
        ribbon_h = max(state.gaussianBeamParameters.heigth / 1000.0, 10.0)
        length = self.beam_end_x - self.beam_start_x

        # Beam ribbon spanning from beam_start_x to +100, centered on y = 0
        self.setRect(self.beam_start_x, -0.5 * ribbon_h, length, ribbon_h)

        # Beamstop slightly wider than the ribbon, positioned at x = +100
        stop_w = 12.0
        stop_h = ribbon_h + 20.0
        self.beamstop.setRect(self.beam_end_x, -0.5 * stop_h, stop_w, stop_h)

    def on_state_changed(self, name: str, value):
        if name == "heigth":
            self._update_from_state()


class DivergentSourceSettingsTab(QGridLayout):
    def __init__(self):
        super().__init__()
        params = state.divergentSourceParameters

        self.addWidget(QLabel("Divergent Source:"), 0, 0)

        self.addWidget(QLabel('Position X (mm):'), 1, 0)
        self.positionXInput = QLineEdit(f'{params.positionX:.1f}')
        self.addWidget(self.positionXInput, 1, 1)
        self.positionXInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Size (µm):'), 2, 0)
        self.sizeInput = QLineEdit(f'{params.size:.1f}')
        self.addWidget(self.sizeInput, 2, 1)
        self.sizeInput.editingFinished.connect(self.on_input_finished)

        self.visualization = DivergentSourceVisualization()
        state.divergentSourceChanged.connect(self.on_state_changed)

    def on_state_changed(self, name: str, value):
        if name == "positionX":
            self.positionXInput.blockSignals(True)
            self.positionXInput.setText(f'{value:.1f}')
            self.positionXInput.blockSignals(False)
        elif name == "size":
            self.sizeInput.blockSignals(True)
            self.sizeInput.setText(f'{value:.1f}')
            self.sizeInput.blockSignals(False)

    def on_input_finished(self):
        sender = self.sender()
        params = state.divergentSourceParameters
        try:
            if sender is self.positionXInput:
                params.positionX = float(self.positionXInput.text().strip())
            elif sender is self.sizeInput:
                params.size = float(self.sizeInput.text().strip())
        except ValueError:
            self.on_state_changed("positionX", params.positionX)
            self.on_state_changed("size", params.size)


class DivergentSourceVisualization(QGraphicsEllipseItem):
    def __init__(self):
        super().__init__()
        self._syncing = False

        self.setBrush(QBrush(QColor(255, 180, 0)))
        self.setPen(QPen(Qt.GlobalColor.black, 2))
        self.setCursor(Qt.CursorShape.SizeHorCursor)

        # Enable native dragging and geometry change interception
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)

        self._update_from_state()
        state.divergentSourceChanged.connect(self.on_state_changed)

    def _update_from_state(self):
        params = state.divergentSourceParameters
        # Convert size from µm to mm (/ 1000) and magnify by 100x -> size * 0.1 mm
        diameter = max((params.size / 1000.0) * 100.0, 10.0)

        self._syncing = True
        self.setRect(-0.5 * diameter, -0.5 * diameter, diameter, diameter)
        self.setPos(params.positionX, 0.0)
        self._syncing = False

    def on_state_changed(self, name: str, value):
        if name in ("positionX", "size"):
            self._update_from_state()

    def itemChange(self, change, value):
        # Constrain dragging strictly to the X-axis (y = 0)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange and not self._syncing:
            return QPointF(value.x(), 0.0)
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        state.divergentSourceParameters.positionX = round(self.pos().x(), 2)
