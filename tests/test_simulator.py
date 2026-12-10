from pprint import pprint
import numpy as np

from app.app_state import state
from app.app_state import state_to_config_dict, state
from simulator.simulator import XRDSimulator

import matplotlib.pyplot as plt

def test_default_config_simulation():
    # 1. Build config from default app_state values (no QApplication needed)
    config = state_to_config_dict(state)

    print("Default Simulation Config:")
    pprint(config)

    simulator = XRDSimulator(config)

    pprint(simulator.detector)
    print(simulator.detector.W)
    print(simulator.detector.pixel_size)
    print(simulator.detector.detector_origin)
    image = simulator.compute_diffraction_pattern()

    plt.imshow(image)
    plt.show()



    # # 2. Run the simulator directly
    # image_2d, q_x, intensity_y = run_diffraction_simulation(config)

    # # 3. Verify output shapes and types match what SimulationResultsWidget expects
    # assert isinstance(image_2d, np.ndarray), "image_2d must be a NumPy array"
    # assert image_2d.ndim == 2, f"Expected 2D detector image, got {image_2d.ndim}D"
    # assert isinstance(q_x, np.ndarray) and isinstance(intensity_y, np.ndarray)
    # assert q_x.shape == intensity_y.shape, "Radial x and y arrays must have the same length"
    # assert not np.isnan(image_2d).any(), "Detector image contains NaN values"

    # print(f"\nSuccess! Image shape: {image_2d.shape}, Radial points: {len(q_x)}")

if __name__ == "__main__":
    test_default_config_simulation()