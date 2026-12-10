import numpy as np
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot

from app.app_state import state, state_to_config_dict  # Adjust import to your converter name
from simulator.simulator import XRDSimulator


class _SimulationWorker(QObject):
    """Lives permanently on the background QThread."""
    # Emits (image, two_theta, intensity)
    finished = pyqtSignal(np.ndarray, np.ndarray, np.ndarray)
    error = pyqtSignal(str)
    busy_changed = pyqtSignal(bool)
    progress = pyqtSignal(int, int)  # (completed_chunks, total_chunks)

    def __init__(self):
        super().__init__()
        self.simulator = XRDSimulator()

    @pyqtSlot(dict)
    def run(self, config_dict: dict):
        self.busy_changed.emit(True)
        try:
            self.simulator.update_parameters(config_dict)
            image, two_theta, intensity = self.simulator.compute_diffraction_pattern(
                progress_callback=self.progress.emit
            )
            self.finished.emit(image, two_theta, intensity)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.busy_changed.emit(False)


class SimulationController(QObject):
    """
    Lives on the Main Thread.
    Listens to `state.runSimulationRequested`, converts `state` safely on the
    main thread, and dispatches the dict to the persistent worker thread.
    """
    _dispatch_config = pyqtSignal(dict)

    simulationFinished = pyqtSignal(np.ndarray, np.ndarray, np.ndarray)
    simulationError = pyqtSignal(str)
    simulationBusy = pyqtSignal(bool)
    simulationProgress = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._is_running = False

        self._thread = QThread()
        self._worker = _SimulationWorker()
        self._worker.moveToThread(self._thread)

        # Main thread -> Background thread
        state.runSimulationRequested.connect(self._on_run_requested)
        self._dispatch_config.connect(self._worker.run)

        # Background thread -> Main thread
        self._worker.finished.connect(self.simulationFinished)
        self._worker.error.connect(self.simulationError)
        self._worker.busy_changed.connect(self._on_busy_changed)
        self._worker.progress.connect(self.simulationProgress)

        self._thread.start()

    @pyqtSlot()
    def _on_run_requested(self):
        # Prevent queuing multiple overlapping runs if the user double-clicks
        if self._is_running:
            return
        config_dict = state_to_config_dict(state)
        self._dispatch_config.emit(config_dict)

    @pyqtSlot(bool)
    def _on_busy_changed(self, busy: bool):
        self._is_running = busy
        self.simulationBusy.emit(busy)

    def shutdown(self):
        self._thread.quit()
        self._thread.wait()