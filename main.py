import sys
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QMessageBox

from app.main_window import GeometryDisplayLayout
from app.simulation_results import SimulationResultsWidget
from app.simulation_runner import SimulationController

if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = QWidget()
    window.setWindowTitle("XRD Scattering Simulator")
    layout = QVBoxLayout(window)

    geometry_window = GeometryDisplayLayout()
    results_widget = SimulationResultsWidget()

    layout.addLayout(geometry_window, stretch=1)
    layout.addWidget(results_widget, stretch=3)

    # Start the background simulation service and wire its signals
    sim_controller = SimulationController(parent=window)
    sim_controller.simulationFinished.connect(results_widget.update_results)
    sim_controller.simulationBusy.connect(geometry_window.set_simulation_busy)
    sim_controller.simulationProgress.connect(geometry_window.set_simulation_progress)
    sim_controller.simulationError.connect(
        lambda msg: QMessageBox.critical(window, "Simulation Error", msg)
    )
    
    

    # Cleanly stop the background QThread on exit
    app.aboutToQuit.connect(sim_controller.shutdown)

    window.showMaximized()
    sys.exit(app.exec())