from math import hypot, atan2, sin, cos, radians, degrees

from PyQt6.QtWidgets import (
    QGraphicsItem, QLabel, QGridLayout,
    QLineEdit, QApplication, QGraphicsRectItem, QGraphicsEllipseItem,
    QGraphicsPathItem, 
)
from PyQt6.QtGui import QPen, QBrush, QColor, QPainterPath
from PyQt6.QtCore import Qt, QRectF, QPointF

from app.app_state import state


class FlatDetectorSettingsTab(QGridLayout):
    def __init__(self):
        super().__init__()

        self.addWidget(QLabel('Center x (mm)='), 0, 0)
        self.centerXinput = QLineEdit(f'{state.flatDetectorParameters.center.x():.1f}')
        self.addWidget(self.centerXinput, 0, 1)
        self.centerXinput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Center y (mm)='), 1, 0)
        self.centerYinput = QLineEdit(f'{state.flatDetectorParameters.center.y():.1f}')
        self.addWidget(self.centerYinput, 1, 1)
        self.centerYinput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Size (mm):'), 2, 0)
        self.sizeInput = QLineEdit(f'{state.flatDetectorParameters.size:.1f}')
        self.addWidget(self.sizeInput, 2, 1)
        self.sizeInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('Angle (deg):'), 3, 0)
        self.angleInput = QLineEdit(f'{state.flatDetectorParameters.angle:.1f}')
        self.addWidget(self.angleInput, 3, 1)
        self.angleInput.editingFinished.connect(self.on_input_finished)

        self.visualization = FlatDetectorVisualization()

        # Listen to global state changes
        state.flatDetectorChanged.connect(self.on_state_changed)

    def on_state_changed(self, name, value):
        if name == "center":
            self.centerXinput.blockSignals(True)
            self.centerYinput.blockSignals(True)
            self.centerXinput.setText(f'{value.x():.1f}')
            self.centerYinput.setText(f'{value.y():.1f}')
            self.centerXinput.blockSignals(False)
            self.centerYinput.blockSignals(False)
        elif name == "size":
            self.sizeInput.blockSignals(True)
            self.sizeInput.setText(f'{value:.1f}')
            self.sizeInput.blockSignals(False)
        elif name == "angle":
            self.angleInput.blockSignals(True)
            self.angleInput.setText(f'{value:.1f}')
            self.angleInput.blockSignals(False)

    def on_input_finished(self):
        sender = self.sender()
        params = state.flatDetectorParameters
        try:
            if sender in (self.centerXinput, self.centerYinput):
                new_x = float(self.centerXinput.text().strip())
                new_y = float(self.centerYinput.text().strip())
                # Reassign a new QPointF so ObservableGroup.__setattr__ triggers
                params.center = QPointF(new_x, new_y)
            elif sender is self.sizeInput:
                params.size = float(self.sizeInput.text().strip())
            elif sender is self.angleInput:
                params.angle = float(self.angleInput.text().strip()) % 360
        except ValueError:
            # Revert invalid input back to current state values
            self.on_state_changed("center", params.center)
            self.on_state_changed("size", params.size)
            self.on_state_changed("angle", params.angle)


class FlatDetectorVisualization(QGraphicsRectItem):
    def __init__(self, thickness=10.0):
        super().__init__()
        self.thickness = thickness

        self.setBrush(QBrush(Qt.GlobalColor.black))
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)

        self.bot = DetectorCorner(self)
        self.top = DetectorCorner(self)
        self.bot.setZValue(1)
        self.top.setZValue(1)

        self._update_from_state()
        state.flatDetectorChanged.connect(self.on_state_changed)

    def _apply_endpoints(self, p_bot: QPointF, p_top: QPointF):
        """Updates the bar and both corner handles from two scene-space endpoints."""
        dx = p_top.x() - p_bot.x()
        dy = p_top.y() - p_bot.y()
        size = hypot(dx, dy)
        angle = degrees(atan2(dy, dx)) % 360
        center = QPointF(0.5 * (p_bot.x() + p_top.x()), 0.5 * (p_bot.y() + p_top.y()))

        half_size = 0.5 * size
        self.setRect(-half_size, -0.5 * self.thickness, size, self.thickness)
        self.setPos(center)
        self.setRotation(angle)

        self.bot.setPos(-half_size, 0.0)
        self.top.setPos(half_size, 0.0)

    def _update_from_state(self):
        params = state.flatDetectorParameters
        half_size = 0.5 * params.size

        self.setRect(-half_size, -0.5 * self.thickness, params.size, self.thickness)
        self.setPos(params.center)
        self.setRotation(params.angle)

        self.bot.setPos(-half_size, 0.0)
        self.top.setPos(half_size, 0.0)

    def on_state_changed(self, name, value):
        if name in ("center", "size", "angle"):
            self._update_from_state()

    def commit_to_state(self):
        p_bot = self.mapToScene(self.bot.pos())
        p_top = self.mapToScene(self.top.pos())

        dx = p_top.x() - p_bot.x()
        dy = p_top.y() - p_bot.y()

        state.flatDetectorParameters.center = QPointF(0.5 * (p_bot.x() + p_top.x()), 0.5 * (p_bot.y() + p_top.y()))
        state.flatDetectorParameters.size = round(hypot(dx, dy), 2)
        state.flatDetectorParameters.angle = round(degrees(atan2(dy, dx)) % 360, 2)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.commit_to_state()


class DetectorCorner(QGraphicsEllipseItem):
    def __init__(self, parent):
        super().__init__(-10, -10, 20, 20, parent)
        self.setBrush(QBrush(QColor(100, 100, 100)))
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        # Note: Do NOT set ItemIsMovable here—we position it via scenePos() in mouseMoveEvent

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            parent = self.parentItem()
            # Lock the opposite endpoint's scene coordinates for the duration of the drag
            other = parent.top if self is parent.bot else parent.bot
            self._anchor_scene = parent.mapToScene(other.pos())
            event.accept()
        else:
            event.ignore()

    def mouseMoveEvent(self, event):
        parent = self.parentItem()
        dragged_scene = event.scenePos()

        if self is parent.bot:
            parent._apply_endpoints(dragged_scene, self._anchor_scene)
        else:
            parent._apply_endpoints(self._anchor_scene, dragged_scene)

    def mouseReleaseEvent(self, event):
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        parent = self.parentItem()
        if parent:
            parent.commit_to_state()
        super().mouseReleaseEvent(event)

## CUrved detector
class CurvedDetectorSettingsTab(QGridLayout):
    def __init__(self):
        super().__init__()
        params = state.curvedDetectorParameters

        self.addWidget(QLabel("Curved Detector:"), 0, 0)

        self.addWidget(QLabel('Radius (mm):'), 1, 0)
        self.radiusInput = QLineEdit(f'{params.radius:.1f}')
        self.addWidget(self.radiusInput, 1, 1)
        self.radiusInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('2θ Start (deg):'), 2, 0)
        self.startInput = QLineEdit(f'{params.twothetaStart:.1f}')
        self.addWidget(self.startInput, 2, 1)
        self.startInput.editingFinished.connect(self.on_input_finished)

        self.addWidget(QLabel('2θ End (deg):'), 3, 0)
        self.endInput = QLineEdit(f'{params.twothetaEnd:.1f}')
        self.addWidget(self.endInput, 3, 1)
        self.endInput.editingFinished.connect(self.on_input_finished)

        self.visualization = CurvedDetectorVisualization()
        state.curvedDetectorChanged.connect(self.on_state_changed)

    def on_state_changed(self, name, value):
        if name == "radius":
            self.radiusInput.blockSignals(True)
            self.radiusInput.setText(f'{value:.1f}')
            self.radiusInput.blockSignals(False)
        elif name == "twothetaStart":
            self.startInput.blockSignals(True)
            self.startInput.setText(f'{value:.1f}')
            self.startInput.blockSignals(False)
        elif name == "twothetaEnd":
            self.endInput.blockSignals(True)
            self.endInput.setText(f'{value:.1f}')
            self.endInput.blockSignals(False)

    def on_input_finished(self):
        sender = self.sender()
        params = state.curvedDetectorParameters
        try:
            if sender is self.radiusInput:
                params.radius = max(10.0, float(self.radiusInput.text().strip()))
            elif sender is self.startInput:
                params.twothetaStart = float(self.startInput.text().strip())
            elif sender is self.endInput:
                params.twothetaEnd = float(self.endInput.text().strip())
        except ValueError:
            self.on_state_changed("radius", params.radius)
            self.on_state_changed("twothetaStart", params.twothetaStart)
            self.on_state_changed("twothetaEnd", params.twothetaEnd)


class CurvedDetectorVisualization(QGraphicsPathItem):
    def __init__(self, thickness=10.0):
        super().__init__()
        self.setPen(QPen(Qt.GlobalColor.black, thickness, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        self.setBrush(QBrush(Qt.BrushStyle.NoBrush))

        # Draggable endpoint handles for twothetaStart and twothetaEnd
        self.start_handle = ArcEndpointHandle(self, is_start=True)
        self.end_handle = ArcEndpointHandle(self, is_start=False)
        self.start_handle.setZValue(1)
        self.end_handle.setZValue(1)

        self._update_from_state()
        state.curvedDetectorChanged.connect(self.on_state_changed)

    def _build_arc(self, radius: float, start_deg: float, end_deg: float, segments: int = 10):
        """Builds a 10-segment polyline along the arc centered at (0,0) and positions the handles."""
        path = QPainterPath()

        for i in range(segments + 1):
            t = i / segments
            angle_rad = radians(start_deg + t * (end_deg - start_deg))
            pt = QPointF(radius * cos(angle_rad), radius * sin(angle_rad))

            if i == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)

        self.setPath(path)

        # Position the two draggable handles at the exact start and end points
        self.start_handle.setPos(radius * cos(radians(start_deg)), radius * sin(radians(start_deg)))
        self.end_handle.setPos(radius * cos(radians(end_deg)), radius * sin(radians(end_deg)))

    def _update_from_state(self):
        params = state.curvedDetectorParameters
        self._build_arc(params.radius, params.twothetaStart, params.twothetaEnd)

    def on_state_changed(self, name, value):
        if name in ("radius", "twothetaStart", "twothetaEnd"):
            self._update_from_state()

    def preview_angle_drag(self, is_start: bool, new_angle_deg: float):
        """Updates the arc live while an endpoint handle is dragged."""
        params = state.curvedDetectorParameters
        start = new_angle_deg if is_start else params.twothetaStart
        end = params.twothetaEnd if is_start else new_angle_deg
        self._build_arc(params.radius, start, end)

    def commit_angle(self, is_start: bool, final_angle_deg: float):
        """Commits the dropped angle to global state."""
        rounded = round(final_angle_deg, 2)
        if is_start:
            state.curvedDetectorParameters.twothetaStart = rounded
        else:
            state.curvedDetectorParameters.twothetaEnd = rounded


class ArcEndpointHandle(QGraphicsEllipseItem):
    def __init__(self, parent: CurvedDetectorVisualization, is_start: bool):
        super().__init__(-10, -10, 20, 20, parent)
        self.is_start = is_start
        self._current_angle = 0.0

        self.setBrush(QBrush(QColor(100, 100, 100)))
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            params = state.curvedDetectorParameters
            self._current_angle = params.twothetaStart if self.is_start else params.twothetaEnd
            event.accept()
        else:
            event.ignore()

    def mouseMoveEvent(self, event):
        # Project cursor position onto the circle centered at (0, 0)
        pos = event.scenePos()
        self._current_angle = degrees(atan2(pos.y(), pos.x()))
        self.parentItem().preview_angle_drag(self.is_start, self._current_angle)

    def mouseReleaseEvent(self, event):
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.parentItem().commit_angle(self.is_start, self._current_angle)
        super().mouseReleaseEvent(event)
