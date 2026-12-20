import numpy as np
from dataclasses import dataclass, field
# from scipy.linalg import sqrtm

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

    def __init__(self, wavelength, relative_bandwidth = 2e-4):

        self.wavelength = wavelength
        self.relative_bandwidth = relative_bandwidth

    def coarse_filtering(self, illuminated_grains, h_vectors, threshold, max_deviation):

        # Get scattering vectors and scattering angle.
        p_vectors = np.einsum('ghi,gij,kj->gkh', np.eye(3)[None,:,:] - illuminated_grains.strain, illuminated_grains.orientations, h_vectors)
        p_vectors_norm = np.linalg.norm(p_vectors, axis=-1)
        sin_theta  = p_vectors_norm * self.wavelength / 4 / np.pi 
        theta_angle = np.asin( sin_theta )

        # Filter out reflections far from the bragg-condition
        dp = np.einsum('gi,ghi->gh', illuminated_grains.incident_beam_direction, p_vectors) / p_vectors_norm 
        does_diffract = np.logical_and(np.abs( dp + np.sin(theta_angle) ) < threshold * max_deviation, sin_theta < 1.0)

        return p_vectors, p_vectors_norm, does_diffract

    def diffract(self, illuminated_grains, h_vectors, structure_factors, threshold = 6, rotation = None, rotation_during_measurement=None):

        # Parse input
        if rotation_during_measurement is not None:
            if rotation is not None:
                rotation_during_measurement = rotation.T @ rotation_during_measurement
                
            smear_angle = np.linalg.norm(rotation_during_measurement)
        else:
            smear_angle = 0.0

        # Coarse filtering based on angle between incident beam and p-vector.
        p_vectors, p_vectors_norm, does_diffract = self.coarse_filtering(
            illuminated_grains, h_vectors, threshold,
            illuminated_grains.max_misorientation + self.relative_bandwidth + smear_angle,
        )

        # Select the relevant hkl-grain combinations and ravel the two indexes together 
        grain_does_diffract, hkl_does_diffract = np.where(does_diffract) # Don't ask me what this line does, but it works
        misori_concentration_tensors = illuminated_grains.misorientation_tensors[grain_does_diffract]
        p_vectors = p_vectors[does_diffract]
        p_vectors_norm = p_vectors_norm[does_diffract]

        k_0_hat = illuminated_grains.incident_beam_direction[grain_does_diffract, :]
        N_reflections = p_vectors.shape[0]

        # Builds axes of the sacttering-aligned coordinate system. This is the normal calculation needed for ray-tracing
        # #(HF Poulsen's `reference system` doi.org/10.1107/S1600576717011037)
        
        theta_angle, q_strain, q_rock, q_orth, zeta_vert, k_h_hat, psi_rad, rocking_angle = _get_scattering_coord_directions(
            self.wavelength, k_0_hat, p_vectors, p_vectors_norm
        )

        if rotation_during_measurement is not None:
            misori_concentration_tensors = np.linalg.inv(
                np.linalg.inv(misori_concentration_tensors) + np.outer(rotation_during_measurement, rotation_during_measurement)[None, :, :]
            )

        # Projected misorientation-concentration (3-by-3 tensor in lab-coordinates. Singular along p_vector.)
        T_proj = _project_misorientation_tensor(misori_concentration_tensors, p_vectors)


        # Build combined misorientation-strain broadedning concentration tensor
        M = np.zeros((N_reflections, 3, 3))
        M[:, 1,1] = np.einsum('xi,xij,xj->x', q_rock, T_proj, q_rock,)
        M[:, 2,1] = np.einsum('xi,xij,xj->x', q_rock, T_proj, q_orth,)
        M[:, 1,2] = M[:, 2,1]
        M[:, 2, 2] = np.einsum('xi,xij,xj->x', q_orth, T_proj, q_orth,)
        
        # See Eg. DOI:10.1007/978-3-662-06723-9_10
        # I assume the type-3 strain contribution to azimuthal smearing can be ignored.
        # I ignore the difference between p-direction and q_strain direction.
        # Precompute once per grain/E_lab: reshape (3, 3, 3, 3) -> (9, 9)
        # Trying to be efficient by squaring q_rock first. Output should be equivalent to `np.einsum('gijkl,gi,gj,gk,gl>g',E,q_rock,q_rock,q_rock,q_rock)`
        E = illuminated_grains.averaged_square_strain[grain_does_diffract]
        E = E.reshape((-1, 9, 9))
        q_strain_outerprod = q_strain[:, None, :] * q_strain[:, :, None]
        q_strain_outerprod = q_strain_outerprod.reshape((-1, 9))
        M[:, 0, 0] = 1 / np.einsum('gi,gij,gj->g', q_strain_outerprod, E, q_strain_outerprod, optimize=True)
        # print(M)

        # Build beam divergence tensor (angular and relative energy dispersion)
        D = np.zeros((N_reflections, 3, 3))
        D[:, 0, 0] = 1 / self.relative_bandwidth**2
        D_angular = illuminated_grains.illumination_angular_divergence[grain_does_diffract]
        D[:, 1,1] = np.einsum('xi,xij,xj->x', zeta_vert, D_angular, zeta_vert,)
        D[:, 2,1] = np.einsum('xi,xij,xj->x', zeta_vert, D_angular, q_orth,)
        D[:, 1,2] = D[:, 2,1]
        D[:, 2, 2] = np.einsum('xi,xij,xj->x', q_orth, D_angular, q_orth,)

        # print(D[0])

        # The scattering calculation:
        # I should unroll the matrix products so I don't have to build V and W ...
        
        # U = np.array([
        #     [-1/np.tan(theta_angle), 0],
        #     [-1, 0],
        #     [0, 1]
        # ])

        # V = np.array([
        #     [-1, -1/np.tan(theta), 0],
        #     [0, -2, 0],
        #     [0, 0, -2*np.sin(theta)]
        # ])
        V = np.zeros((N_reflections, 3, 3))
        V[:,0,0] = 1
        V[:,0,1] = -1 / np.tan(theta_angle)
        V[:,1,1] = -2
        V[:,2,2] = -2 * np.sin(theta_angle)

        # W = np.array([
        #     [1/2/np.tan(theta), 0],
        #     [1/2, 0],
        #     [0, -1/2/np.sin(theta)]
        # ])
        W = np.zeros((N_reflections, 3, 2))
        W[:, 0, 0] = -1.5 / np.tan(theta_angle)
        W[:, 1, 0] = 0.5
        W[:, 2, 1] =-0.5 / np.sin(theta_angle)


        # D_V = V.T @ D @ V
        D_V = np.einsum('gji,gjk,gkl->gil',V, D, V)

        # F = M - M @ np.linalg.inv(D_V + M) @ M
        D_V_plus_M_inv = np.linalg.inv(D_V + M)
        F = M - np.einsum('gij,gjk,gkl->gil', M, D_V_plus_M_inv, M)


        # F_W = W.T @ F @ W
        F_W = np.einsum('gja,gjk,gkb->gab',W, F, W)
        F_W_inv = np.linalg.inv(F_W) # This is the 2D divergence   

        # Deflection of mean scattering direction in (psi_rad, psi_orth) coords
        G = np.einsum('gab,gib,gi->ga', F_W_inv, W, F[:,:,1])
        Psi_0 = G * rocking_angle[:, None]
        # Intensity modification
        # Rocking partiality
        square_completion_intensity_term = np.einsum('ga,gab,gb->g', G, F_W, G)
        log_partialities = -rocking_angle**2  * ( F[:, 1, 1] - square_completion_intensity_term )
        
        # log(intensity) includes partiality plus square-completion

        # Discard reflections too far out on the rocking curve, taking into account 
        # Anisotropy of the individual reflections.
        does_diffract = log_partialities > - 1 * threshold

        # Put divergence angles back in lab coordinates:
        deflection_angle_lab = Psi_0[does_diffract, 0, None] * psi_rad[does_diffract, :]\
            + Psi_0[does_diffract, 1, None] * q_orth[does_diffract, :]
        mean_scattering_directions = k_h_hat[does_diffract, :] + deflection_angle_lab

        div_to_lab = np.stack([psi_rad[does_diffract, :], q_orth[does_diffract, :]], axis = -1)
        outgoing_beam_divergence_tensor = np.einsum('gia,gab,gjb->gij', div_to_lab, np.linalg.inv(F_W[does_diffract]), div_to_lab)

        norm_factor = np.sqrt(np.linalg.det(F_W[does_diffract]))  *  np.sqrt(F[does_diffract, 1, 1] - square_completion_intensity_term[does_diffract])
        
        scaling_factor = structure_factors[hkl_does_diffract][does_diffract]\
            * illuminated_grains.beam_overlap_factor[grain_does_diffract][does_diffract]\
                * np.exp(log_partialities[does_diffract]) * norm_factor



        return Reflections(
            source_positions = illuminated_grains.positions[grain_does_diffract][does_diffract],
            source_concentration_tensors = illuminated_grains.shape_concentration_tensors[grain_does_diffract][does_diffract],
            scattered_directions = mean_scattering_directions,
            divergence_tensors = outgoing_beam_divergence_tensor,
            log_partialities = log_partialities[does_diffract],
            intensities = scaling_factor,
        )


_levi_cita_symbol = np.zeros((3,3,3))
_levi_cita_symbol[0, 1, 2] = 1
_levi_cita_symbol[1, 2, 0] = 1
_levi_cita_symbol[2, 0, 1] = 1
_levi_cita_symbol[0, 2, 1] = -1
_levi_cita_symbol[1, 0, 2] = -1
_levi_cita_symbol[2, 1, 0] = -1


def _get_scattering_coord_directions(wavelength, k_0_hat, p_vectors, p_norm):
    """Builds axes of the sacttering-aligned coordinate system. This is the normal calculation needed for ray-tracing
    (HF Poulsen's `reference system` doi.org/10.1107/S1600576717011037)"""

    # Compute point of "exact bragg condition" in the plane Span(k_0, p)
    theta_angle = np.asin( p_norm * wavelength / 4 / np.pi )

    # Direction in scattering plane normal to k_0
    zeta_vert = (p_vectors - k_0_hat * np.einsum('xi,xi->x', p_vectors, k_0_hat)[:, None] )
    zeta_vert = zeta_vert / np.linalg.norm(zeta_vert, axis=-1)[:, None]

    # Direction parallel to Q (observed scattering direction)
    q_strain = np.cos(theta_angle)[:, None] * zeta_vert - np.sin(theta_angle)[:, None] * k_0_hat

    # Direction in scattering plane normal to q_strain. Sign convention as in [Poulsen 2017]
    q_rock = np.cos(theta_angle)[:, None] * k_0_hat + np.sin(theta_angle)[:, None] * zeta_vert
    
    # Direction orthorgonal to scattering plane
    q_orth = np.einsum('ijk,xj,xk->xi', _levi_cita_symbol, q_strain, q_rock)

    # Deviation from exact Bragg condition in radians
    # rocking_angle = np.einsum('xi,xi->x', q_rock, q_strain - p_vectors/p_norm[:, None])
    rocking_angle = np.linalg.norm(q_strain - p_vectors/p_norm[:, None], axis=-1)

    psi_rad = np.cos(2*theta_angle)[:, None] * zeta_vert - np.sin(2*theta_angle)[:, None] * k_0_hat

    k_h_hat = np.cos(2*theta_angle)[:, None] * k_0_hat + np.sin(2*theta_angle)[:, None] * zeta_vert

    return theta_angle, q_strain, q_rock, q_orth, zeta_vert, k_h_hat, psi_rad, rocking_angle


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

    # Project odf in p direction.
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


    # norm_factor = 2 * np.sqrt( np.linalg.det(T) / np.einsum('xi,xij,xj->x', p_vectors, T, p_vectors)/ p_norm**2  )

    return T_proj #norm_factor


