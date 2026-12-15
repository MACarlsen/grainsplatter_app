import numpy as np
from dataclasses import dataclass
from simulator.grains import IlluminatedGrains

@dataclass
class GaussianBeamConfig:

    xray_dir = np.array([1.0, 0.0, 0.0])
    beam_center = np.array([0.0, 0.0, 0.0])
    beamshape_concentration_tensor = np.array([[0.0, 0.0, 0.0],
                                               [0.0, 0.01, 0.0],
                                               [0.0, 0.0, 0.01],])
    angular_divergence_concentration = 1/(1e-3)**2 * np.array([[0.0, 0.0, 0.0],
                                                                [0.0, 1.0, 0.0],
                                                                [0.0, 0.0, 1.0],])
    beam_max_size = 10
    max_divergence = 1e-3

class GaussianBeam:
    """ Represents a gaussian beam.
    """

    def __init__(
        self,
        gauss_beam_config = GaussianBeamConfig(),
    ):

        self.xray_dir = gauss_beam_config.xray_dir
        self.beam_center = gauss_beam_config.beam_center
        self.beam_concentration_tensor = gauss_beam_config.beamshape_concentration_tensor
        self.beam_max_size = gauss_beam_config.beam_max_size
        self.angular_divergence_concentration = gauss_beam_config.angular_divergence_concentration

        self.max_divergence = 0.01

    def illuminate(
            self,
            grains,
            rotation = np.eye(3),
            translation = np.zeros(3),
            threshold = 6.0,
        ):
        """Compute intersection-volumes of the beam with a collection of 3D gaussians.
        """

        # Rotate beam by inverse sample rotation
        xray_propagation_direction = np.einsum('ij,i->j', rotation, self.xray_dir )
        beam_center = np.einsum('ij,i->j', rotation, self.beam_center - translation ) #TODO Check how to compose translation and rotations
        beam_concentration_tensor = np.einsum('ij,ik,kl', rotation, self.beam_concentration_tensor, rotation) 
        rotated_angular_divergence = np.einsum('ij,ik,kl', rotation, self.angular_divergence_concentration, rotation) 

        # Filter by distance to beam
        a_minus_p = grains.positions - beam_center[None, :]
        proj_onto_line = np.einsum('gi,i->g', a_minus_p, xray_propagation_direction)[:, None] * xray_propagation_direction[None, :] 
        distance_from_beam = np.linalg.norm(a_minus_p - proj_onto_line, axis=1)
        grains_hit_indexvector = distance_from_beam < threshold * (self.beam_max_size + grains.max_grain_size) #IDEA: COnsider a per-gaussian max eingenvalue.

        # Compute the overlap of the beam with each grain
        intersection_shape_concentration_tensors = beam_concentration_tensor[None, :, :] + grains.shape_concentration_tensors[grains_hit_indexvector, :, :]
        n_grains_hit = intersection_shape_concentration_tensors.shape[0]
        B_plus_S_inv = np.linalg.inv(intersection_shape_concentration_tensors)
        B_b_plus_S_c = np.einsum('ij,j->i', beam_concentration_tensor, beam_center)[None, :]\
            + np.einsum('gij,gj->gi', grains.shape_concentration_tensors[grains_hit_indexvector, :, :], grains.positions[grains_hit_indexvector, :])
        intersection_positions = np.einsum('gij,gj->gi', B_plus_S_inv, B_b_plus_S_c)
        
        # Beam intensity term.
        bBb = np.einsum('i,ij,j', beam_center, beam_concentration_tensor, beam_center)
        cSc = np.einsum(
            'gi,gij,gj->g', grains.positions[grains_hit_indexvector, :],
            grains.shape_concentration_tensors[grains_hit_indexvector, :, :],
            grains.positions[grains_hit_indexvector, :]
            )
        C = np.einsum('gi,gij,gj->g', B_b_plus_S_c, B_plus_S_inv, B_b_plus_S_c)
        beam_intensity_factors = np.exp(C - bBb - cSc)

        return IlluminatedGrains(
            positions = intersection_positions,
            shape_concentration_tensors = intersection_shape_concentration_tensors,
            beam_overlap_factor = beam_intensity_factors,
            incident_beam_direction = xray_propagation_direction[np.newaxis, :,].repeat(n_grains_hit, 0),
            illumination_angular_divergence = rotated_angular_divergence[np.newaxis, :, :].repeat(n_grains_hit, 0),
            orientations = grains.orientations[grains_hit_indexvector, :, :,],
            misorientation_tensors= grains.misorientation_tensors[grains_hit_indexvector, :, :,],
            strain = grains.strain[grains_hit_indexvector, :, :,],
            averaged_square_strain = grains.averaged_square_strain[grains_hit_indexvector, :, :, :, :,],
            max_misorientation=grains.max_misorientation + self.max_divergence,
            max_grain_size=grains.max_grain_size,
        )

def make_gaussian_beam(heigth= 500.0, width = 500.0, vertical_divergence = 0.1, horizontal_divergence = 0.3):

    heigth = heigth / 1000
    width = width / 1000

    beam_cfg = GaussianBeamConfig()

    beam_cfg.xray_dir = np.array([1.0, 0.0, 0.0])
    beam_cfg.beam_center = np.zeros(3)
    beam_cfg.beamshape_concentration_tensor = \
        np.array([[0.0,         0.0, 0.0],
                  [0.0, 1/heigth**2, 0.0],
                  [0.0,         0.0, 1/width**2],])
    beam_cfg.angular_divergence_concentration = \
            np.array([[0.0,         0.0, 0.0],
                      [0.0, 1/(vertical_divergence * np.pi / 180)**2, 0.0],
                      [0.0,         0.0, 1/(horizontal_divergence * np.pi / 180)**2],])
    beam_cfg.beam_max_size = max(heigth, width)
    beam_cfg.max_divergence = max(vertical_divergence, horizontal_divergence)

    return GaussianBeam(beam_cfg)
