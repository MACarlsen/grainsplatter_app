from math import sqrt, atan2, sin, cos

from PyQt6.QtWidgets import (
    QGraphicsItem, QLabel, QGridLayout,
    QLineEdit, QApplication, QGraphicsObject,
    QGraphicsEllipseItem, QGraphicsRectItem,
    QGraphicsLineItem, 
)

from PyQt6.QtGui import QPen, QBrush, QColor, QCursor
from PyQt6.QtCore import Qt, QRectF, QPointF, pyqtSignal, QLineF

# Import your global state singleton
from app.app_state import state  


class SandSampleSettingsTab(QGridLayout):


    def __init__(self):
        
        super().__init__()
                
        self.addWidget(QLabel('Height (mm):'), 0, 0)
        self.heightInput = QLineEdit(f'{state.sandSampleParameters.height:.1f}')
        self.addWidget(self.heightInput, 0, 1)      
        self.heightInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Radius (mm):'), 1, 0)
        self.radiusInput = QLineEdit(f'{state.sandSampleParameters.radius:.1f}')
        self.addWidget(self.radiusInput, 1, 1)      
        self.radiusInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Omega (deg):'), 2, 0)
        self.omegaInput = QLineEdit(f'{state.sandSampleParameters.omega:.1f}')
        self.addWidget(self.omegaInput, 2, 1)      
        self.omegaInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Number of grains:'), 3, 0)
        self.numberInput = QLineEdit(f'{state.sandSampleParameters.numberGrains}')
        self.addWidget(self.numberInput, 3, 1)      
        self.numberInput.editingFinished.connect(self.on_input_finished)

        state.sandSampleChanged.connect(self.on_state_changed)

        self.visualization = SandSampleVisualization()


    def on_state_changed(self, name, value):
        if name == "height":
            self.heightInput.blockSignals(True)
            self.heightInput.setText(f'{state.sandSampleParameters.height:.1f}')
            self.heightInput.blockSignals(False)
        elif name == "radius": 
            self.radiusInput.blockSignals(True)
            self.radiusInput.setText(f'{state.sandSampleParameters.radius:.1f}')
            self.radiusInput.blockSignals(False)
        elif name == "omega":
            self.omegaInput.blockSignals(True)
            self.omegaInput.setText(f'{state.sandSampleParameters.omega:.1f}')
            self.omegaInput.blockSignals(False)
        elif name == "numberGrains":
            self.numberInput.blockSignals(True)
            self.numberInput.setText(f'{state.sandSampleParameters.numberGrains}')
            self.numberInput.blockSignals(False)

    def on_input_finished(self):
        sender = self.sender()
        try:
            if sender is self.heightInput:
                state.sandSampleParameters.height = float(self.heightInput.text())
            elif sender is self.radiusInput:
                state.sandSampleParameters.radius = float(self.radiusInput.text())
            elif sender is self.omegaInput:
                state.sandSampleParameters.omega = float(self.omegaInput.text()) % 360
            elif sender is self.numberInput:
                state.sandSampleParameters.numberGrains = int(self.numberInput.text())
        except ValueError:
            # Revert invalid text back to the current state values
            self.on_state_changed("height", state.sandSampleParameters.height)
            self.on_state_changed("radius", state.sandSampleParameters.radius)
            self.on_state_changed("omega", state.sandSampleParameters.omega)
            self.on_state_changed("numberGrains", state.sandSampleParameters.numberGrains)


class SandSampleVisualization(QGraphicsRectItem):

    
    def __init__(self):

        w = 2 * state.sandSampleParameters.radius
        h  = state.sandSampleParameters.height
        super().__init__(-0.5*w, -0.5 * h, w, h)

        self.setBrush(QBrush(QColor(200, 150, 50)))
        self.setPen(QPen(QColor(0, 0, 0), 5))
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsMovable)


        self.stem = QGraphicsLineItem(0, 0, 0, 100, self)
        self.stem.setPen(QPen(QColor(0, 0, 0), 3))

        self.handle = SampleRotationControl(self)
        self.handle.setPos(0, 100)
        self.handle.setZValue(1)

        self.setRotation(state.sandSampleParameters.omega)
        state.sandSampleChanged.connect(self.on_state_changed)
        

    def _update_geometry(self):
        w = 2 * state.sandSampleParameters.radius
        h  = state.sandSampleParameters.height
        self.setRect(-0.5*w, -0.5 * h, w, h)
        self.setRotation(state.sandSampleParameters.omega)


    def on_state_changed(self, name, value):
        self._update_geometry()


class SampleRotationControl(QGraphicsEllipseItem):

    def __init__(self, parent):
        super().__init__(-10, -10, 20, 20, parent)
        self.setBrush(QBrush(QColor(100, 100, 100)))
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            # Store the parent's center in scene coordinates as the pivot
            parent = self.parentItem()
            self.pivot_scene = parent.mapToScene(parent.transformOriginPoint())
            event.accept()

    def mouseMoveEvent(self, event):
        parent = self.parentItem()
        # Vector from pivot to previous mouse position vs. current mouse position
        prev_line = QLineF(self.pivot_scene, event.lastScenePos())
        curr_line = QLineF(self.pivot_scene, event.scenePos())

        # Calculate the angle delta (angleTo is counter-clockwise, Qt rotation is clockwise)
        angle_delta = prev_line.angleTo(curr_line)
        parent.setRotation(parent.rotation() - angle_delta)
        

    def mouseReleaseEvent(self, event):
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseReleaseEvent(event)

        final_angle = round(self.parentItem().rotation() % 360, 2)
        state.sandSampleParameters.omega = final_angle
