from pprint import pprint
# import numpy as np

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
    image, two_theta, intensity = simulator.compute_diffraction_pattern()

    plt.imshow(image)
    plt.show()

    plt.plot(two_theta, intensity)
    plt.show()


if __name__ == "__main__":
    test_default_config_simulation()