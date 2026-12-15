from PyQt6.QtWidgets import (
    QGraphicsItem, QLabel, QGridLayout,
    QLineEdit, QApplication, QGraphicsRectItem, QGraphicsEllipseItem,
    QGraphicsPathItem, 
)
# from PyQt6.QtGui import QPen, QBrush, QColor, QPainterPath
# from PyQt6.QtCore import Qt, QRectF, QPointF

from app.app_state import state


class GoniometerSettings(QGridLayout):

    def __init__(self):
        super().__init__()
        self.addWidget(QLabel('Omega angle (deg):'), 1, 0)
        self.omegaInput = QLineEdit(f'{state.gonioParameters.omega:.2f}')
        self.addWidget(self.omegaInput, 1, 1)
        self.omegaInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Rotation during measurement (deg):'), 2, 0)
        self.deltaPhiInput = QLineEdit(f'{state.gonioParameters.rotation_during_measurement:.2f}')
        self.addWidget(self.deltaPhiInput, 2, 1)
        self.deltaPhiInput.editingFinished.connect(self.on_input_finished)

        # Listen to global state changes
        state.goinoChanged.connect(self.on_state_changed)


    def on_state_changed(self, name, value):
        if name == "omega":
            self.omegaInput.blockSignals(True)
            self.omegaInput.setText(f'{state.gonioParameters.omega:.2f}')
            self.omegaInput.blockSignals(False)
        elif name == "rotation_during_measurement":
            self.deltaPhiInput.blockSignals(True)
            self.deltaPhiInput.setText(f'{state.gonioParameters.rotation_during_measurement:.2f}')
            self.deltaPhiInput.blockSignals(False)


    def on_input_finished(self):
        sender = self.sender()
        try:
            if sender is self.omegaInput:
                state.gonioParameters.omega = float(self.omegaInput.text()) % 360
            elif sender is self.deltaPhiInput:
                state.gonioParameters.rotation_during_measurement = float(self.deltaPhiInput.text())

        except ValueError:
            # Revert invalid text back to the current state values
            self.on_state_changed("omega", state.gonioParameters.omega)
            self.on_state_changed("rotation_during_measurement", state.gonioParameters.rotation_during_measurement)
