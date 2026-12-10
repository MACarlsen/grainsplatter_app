import numpy as np
from dataclasses import dataclass, field


@dataclass
class Reflections:

    source_positions: np.typing.NDArray = field(default_factory=lambda: np.zeros((1,3)))
    source_concentration_tensors: np.typing.NDArray = field(default_factory=lambda: 0.01 * np.eye(3)[np.newaxis, :, :,])
    scattered_directions: np.typing.NDArray = field(default_factory=lambda: np.array([np.cos(0.5), 0.0, np.sin(0.5),])[np.newaxis, :, :,])
    divergence_tensors: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 3, 3,)))
    log_partialities: np.typing.NDArray = field(default_factory=lambda: np.zeros((1,)) )
    intensities: np.typing.NDArray = field(default_factory=lambda: np.ones((1,)) )

    def __len__(self):
        return self.source_positions.shape[0]
    

class Monochromatic:

    def __init__(self, wavelength):

        self.wavelength = wavelength


    def diffract(self, illuminated_grains, h_vectors, structure_factors, max_misorientation = 0.01, threshold = 6):

        # Get scattering vectors and scattering angle.
        p_vectors = np.einsum('ghi,gij,kj->gkh', np.eye(3)[None,:,:] - illuminated_grains.strain, illuminated_grains.orientations, h_vectors)
        p_vectors_norm = np.linalg.norm(p_vectors, axis=-1)
        theta_angle = np.asin( p_vectors_norm * self.wavelength / 4 / np.pi )

        # Filter out reflections far from the bragg-condition
        dp = np.einsum('gi,ghi->gh', illuminated_grains.incident_beam_direction, p_vectors) / p_vectors_norm 
        does_diffract = np.abs( dp + np.sin(theta_angle) ) \
            < threshold * max_misorientation #IDEA: Consider a per-gaussian max misorientation.

        # Select the relevant reflections and flatten the grain- and hkl-indexes.
        grain_does_diffract, hkl_does_diffract = np.where(does_diffract) # Don't ask me what this line does
        misori_concentration_tensors = illuminated_grains.misorientation_tensors[grain_does_diffract]
        p_vectors = p_vectors[does_diffract]

        # Find the parameters of the scattered rays.
        mean_scattering_directions, log_partialities, normalization_factors, outgoing_beam_divergence_tensor = _get_diffraction_arcsegment(
            p_vectors,
            misori_concentration_tensors,
            illuminated_grains.incident_beam_direction,
            self.wavelength,
        )

        # Discard reflections too far out on the rocking curve.
        does_diffract = log_partialities > - 1 * threshold

        return Reflections(
            source_positions = illuminated_grains.positions[grain_does_diffract],
            source_concentration_tensors = illuminated_grains.shape_concentration_tensors[grain_does_diffract],
            scattered_directions = mean_scattering_directions,
            divergence_tensors = outgoing_beam_divergence_tensor,
            log_partialities = log_partialities,
            intensities = structure_factors[hkl_does_diffract] * normalization_factors * illuminated_grains.beam_overlap_factor[grain_does_diffract] * np.exp(log_partialities),
        )


_levi_cita_symbol = np.zeros((3,3,3))
_levi_cita_symbol[0, 1, 2] = 1
_levi_cita_symbol[1, 2, 0] = 1
_levi_cita_symbol[2, 0, 1] = 1
_levi_cita_symbol[0, 2, 1] = -1
_levi_cita_symbol[1, 0, 2] = -1
_levi_cita_symbol[2, 1, 0] = -1


def _get_diffraction_arcsegment(
        p_vectors,
        T,
        xray_propagation_direction,
        wavelength,
    ):
    r""" Given a range of orientation-concentration-tensors and reflection-information, compute the propeties
    of the scattered beam.

    Parameters
    ----------
    p_vectors : Tensor
        Lattice vectors in lattice reference frame (not hkl-tuples), shape ``(N, 3)``
        Uses the convention with
        .. math:: |h| = 4 \pi\sin\theta / \lambda
    T : Tensor
        Lab-space orientation concentration tensors, shape ``(N, 3, 3)``
    xray_propagation_direction : Tensor
        Incident x-ray propagation direction unit vector, shape ``(3,)``
    wavelength : float
        

    Returns
    -------
    mean_scattering_directions : Tensor
        Propagation direction unit vectors of the center of the scattered beams, shape ``(N, 3,)``
    partialities : Tenor
        Intensity of the scattered beams per unit-volume sample, shape ``(N,)``
    dir_scatteringplane_orth : Tensor
        Dispersion direction unit vectors of the scattered beams, shape ``(N, 3,)``
    azimuthal_divergence : Tensor
        Divergence of the scattered beams in radians, shape ``(N,)``        
    """

    # Project odf in hkl direction.
    T_proj = _project_misorientation_tensor(T, p_vectors)
    

    # Compute point of "exact bragg condition" in the plane Span(k_0, p)
    p_norm = np.linalg.norm(p_vectors, axis=-1)
    theta_angle = np.asin( p_norm * wavelength / 4 / np.pi )

    dir_scatteringplane_norm = (p_vectors - xray_propagation_direction * np.einsum('xi,xi->x', p_vectors, xray_propagation_direction)[:, None] )
    dir_scatteringplane_norm = dir_scatteringplane_norm / np.linalg.norm(dir_scatteringplane_norm, axis=-1)[:, None]
    q_0_unit = np.cos(theta_angle)[:, None] * dir_scatteringplane_norm - np.sin(theta_angle)[:, None] * xray_propagation_direction
    dir_scatteringplane_orth = np.einsum('ijk,xj,xk->xi', _levi_cita_symbol, xray_propagation_direction, dir_scatteringplane_norm)

    # Compute partiality, mean direction, and azimthal spread
    A = np.einsum('xi,xij,xj->x', q_0_unit, T_proj, q_0_unit,)
    B = np.einsum('xi,xij,xj->x', q_0_unit, T_proj, dir_scatteringplane_orth,)
    C = np.einsum('xi,xij,xj->x', dir_scatteringplane_orth, T_proj, dir_scatteringplane_orth,)
    
    azimuthal_divergence = np.sqrt(1 / C) * np.sin(2*theta_angle) # Trig. term converts from q_roll to psi_azim
    # radial_divergence = np.zeros(p_vectors.shape[0]) # Always zero in this model, but we do it like this to be ready
    #                                                     # for future improvements.
  
    outgoing_beam_divergence_tensor = np.einsum('xi,xj->xij', dir_scatteringplane_orth, dir_scatteringplane_orth) * azimuthal_divergence[:, None, None]**2
        # + np.eigsum('xi,xj->xij', k_rad, k_rad) * 1 / radial_divergence**2

    azim_offset = B / C
    mean_scattering_directions = np.cos(2*theta_angle)[:, None] * xray_propagation_direction\
        + np.sin(2*theta_angle)[:, None]*(np.cos(azim_offset)[:, None]*dir_scatteringplane_norm + np.sin(azim_offset)[:, None]*dir_scatteringplane_orth)
    D = np.einsum('xi,xij,xj->x', p_vectors, T, p_vectors)/ p_norm**2
    log_partialities = -A + B**2 / C
    normalization_factors = 2 * np.sqrt( np.linalg.det(T) / D / C )

    return mean_scattering_directions, log_partialities, normalization_factors, outgoing_beam_divergence_tensor


def _project_misorientation_tensor(T, p_vectors):
    r"""Calculate RSM-broadedning due to misorientation along specific (lab-space) scattering directions.

    Parameters
    ----------
    T : Tensor
        Lab-space inverse misorientation tensors, shape (N, 3, 3,)
    p_vectors : Tensor
        Lab-space scattering vectors, shape (N, 3,)
    
    Returns
    -------
    T_proj : Tensor
        Projected misorientations along the scattering directions represented as
        3-by-3 tensors. Singular along the ``p_vectors`` direction, shape (N, 3, 3,).
    """


    p_norm = np.linalg.norm(p_vectors, axis=-1)
    D = np.einsum('xi,xij,xj->x', p_vectors, T, p_vectors)/ p_norm**2

    inner_part = T - np.einsum(
        'xij,xj,xk,xkl->xil',
        T,
        p_vectors,
        p_vectors,
        T,
    ) / D[:, None, None] / p_norm[:, None, None]**2
    T_proj = np.einsum(
        'xj,ijk,xil,lmn,xm->xkn',
        p_vectors,
        _levi_cita_symbol,
        inner_part,
        _levi_cita_symbol,
        p_vectors,
    ) / p_norm[:, None, None]**2
    return T_proj
