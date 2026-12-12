import numpy as np
from dataclasses import dataclass, field


@dataclass
class Grains:
    "Grains."
    positions: np.typing.NDArray = field(default_factory=lambda: np.zeros((1,3)))
    shape_concentration_tensors: np.typing.NDArray = field(default_factory=lambda: 0.01 * np.eye(3)[np.newaxis, :, :,])
    orientations: np.typing.NDArray = field(default_factory=lambda: np.eye(3)[np.newaxis, :, :,])
    misorientation_tensors: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 3, 3,)))
    strain: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 3, 3,)))
    averaged_square_strain: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 3, 3, 3, 3,)))
    max_grain_size: float = 10
    max_misorientation: float = 0.01

    def __len__(self):
        return self.positions.shape[0]


@dataclass
class IlluminatedGrains:
    "Grains and illumination."
    positions: np.typing.NDArray = field(default_factory=lambda: np.zeros((1,3)))
    shape_concentration_tensors: np.typing.NDArray = field(default_factory=lambda: 0.01 * np.eye(3)[np.newaxis, :, :,])
    beam_overlap_factor: np.typing.NDArray = field(default_factory=lambda: np.ones((1,)))
    incident_beam_direction: np.typing.NDArray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0])[np.newaxis, :,])
    illumination_angular_divergence: np.typing.NDArray = field(default_factory=lambda: 1e-4 * np.eye(3)[np.newaxis, :, :,])
    orientations: np.typing.NDArray = field(default_factory=lambda: np.eye(3)[np.newaxis, :, :,])
    misorientation_tensors: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 3, 3,)))
    strain: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 3, 3,)))
    averaged_square_strain: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 3, 3, 3, 3,)))
    max_misorientation: float = 0.01
    max_grain_size: float = 10

    def __len__(self):
        return self.positions.shape[0]
