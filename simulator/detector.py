import numpy as np
from simulator.spectrum import Reflections
from dataclasses import dataclass, field


@dataclass
class Spots:
    center_uv: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 2,)))
    concentration_tensor: np.typing.NDArray = field(default_factory=lambda: np.zeros((1, 2, 2,)))
    log_partialities: np.typing.NDArray = field(default_factory=lambda: np.zeros((1,)) )
    intensities: np.typing.NDArray = field(default_factory=lambda: np.ones((1,)) )


def build_flat_detector(
        angle = 90.0, center = (500.0, 100.0), size = 200.0, npixels = 1000
):

    pixel_direction_u = np.array(
        [-np.cos(angle/180.0*np.pi), -np.sin(angle/180.0*np.pi), 0.0,]
    )
    pixel_direction_v = np.array(
        [0.0, 0.0, 1.0,]
    )

    pixelsize = size / npixels
    shape = (npixels, npixels)
    mid = np.array([center[0], center[1], 0.0])  

    corner = mid - shape[0] * 0.5 * pixel_direction_u * pixelsize - shape[1] * 0.5 * pixel_direction_v * pixelsize    

    return FlatDetector(pixel_direction_u, pixel_direction_v, corner, pixelsize, shape)

def build_single_reflection_detector(
    two_theta,
    eta,
    shape,
    pixelsize,
    detector_distance,        

):


    

    mid = np.array([np.cos(two_theta),
                    np.sin(two_theta)*np.cos(eta),
                    np.sin(two_theta)*np.sin(eta)]) * detector_distance


    pixel_direction_u = np.array([-np.sin(two_theta),
                                  np.cos(two_theta) * np.cos(eta),
                                  np.cos(two_theta) * np.sin(eta)])
    pixel_direction_v = np.array([0.0,
                                  -np.sin(eta),
                                  np.cos(eta)])

    corner = mid - shape[0] * 0.5 * pixel_direction_u * pixelsize - shape[1] * 0.5 * pixel_direction_v * pixelsize

    return FlatDetector(pixel_direction_u, pixel_direction_v, corner, pixelsize, shape)


class FlatDetector():

    def __init__(self,
                 pixel_direction_u = np.array([0.0, 1.0, 0.0]),
                 pixel_direction_v = np.array([0.0, 0.0, 1.0]),
                 corner_pixel_corner = np.array([200, -204.9, -204.9]),
                 pixel_size = 0.2,
                 shape = (2048, 2048),
                 ):

        self.W = np.stack([pixel_direction_u, pixel_direction_v]) * pixel_size
        self.detector_origin = corner_pixel_corner
        self.shape = shape
        self.pixel_size = pixel_size
        self.two_theta_map = self._compute_pixel_two_theta()

    def get_spots(self, reflections : Reflections, rotation = np.eye(3)):

        #TODO Implement sample translations Shift detector
        detector_origin = rotation.T @ self.detector_origin
        W = np.einsum('ij,ui->uj', rotation, self.W)
        detector_norm = np.cross(W[0,:], W[1,:]) / self.pixel_size**2

        
        
        # Ray-trace onto detector plane
        ray_lengths = np.einsum('xi,i->x', detector_origin[None, :] - reflections.source_positions, detector_norm) / np.einsum('xi,i->x', reflections.scattered_directions, detector_norm)
        point_of_detector_intersection = reflections.source_positions + ray_lengths[:,None] * reflections.scattered_directions

        correct_direction = np.einsum('xi,xi->x',
            point_of_detector_intersection - reflections.source_positions,
            reflections.scattered_directions) > 0.0
                                      
        
        uv_coords = np.einsum('xi,vi->xv', point_of_detector_intersection[correct_direction] - detector_origin[None, :], W) * 1/self.pixel_size**2

        # Splat grain realspace shapes (#NOTE Consider using the non-strained non-azimuthally shifted directions to simplify gradients)
        detectorspace_grainshape_projections, projected_thicknes_scale_factors = self.splat_grainshapes(
            reflections.scattered_directions[correct_direction], reflections.source_concentration_tensors[correct_direction], W,)

        # Smearing due to angular divergence of the scattered beam.
        divergence_smearing_tensor = np.einsum('ui,xij,vj->xuv', W, reflections.divergence_tensors[correct_direction] * ray_lengths[correct_direction, None, None]**2, W) * 1 / self.pixel_size**4
        
        # Detector point stpead one pixel
        det_point_spread = 1.0
        det_point_spread_tensor = det_point_spread**2 * np.eye(2)

        # Peak shape is assumed to be convolution of divergence, detector pointstread, and projected grain shape.
        detspace_splat_concentration = np.linalg.inv( np.linalg.inv(detectorspace_grainshape_projections) + divergence_smearing_tensor + det_point_spread_tensor)
        intensity_spread_out_factor = np.sqrt( np.linalg.det(detspace_splat_concentration) / np.linalg.det(detectorspace_grainshape_projections)\
                                              * np.linalg.det(divergence_smearing_tensor) * det_point_spread**2 ) # I believe there is an equation for this...

        solid_angle_factor = np.abs(np.einsum('xi,i->x', reflections.scattered_directions[correct_direction], detector_norm))
        
        scalefactors = reflections.intensities[correct_direction] * projected_thicknes_scale_factors * intensity_spread_out_factor\
            * solid_angle_factor

        return Spots(
            center_uv = uv_coords,
            concentration_tensor = detspace_splat_concentration,
            log_partialities = reflections.log_partialities[correct_direction],
            intensities = scalefactors
        )

    def _compute_pixel_two_theta(self, beam_direction=np.array([1.0, 0.0, 0.0])) -> np.ndarray:
        """Computes the 2*theta scattering angle (in degrees) at the center of every pixel."""
        u = np.arange(self.shape[0], dtype=np.float64) + 0.5
        v = np.arange(self.shape[1], dtype=np.float64) + 0.5
        uu, vv = np.meshgrid(u, v, indexing="xy")  # shape: (shape[0], shape[1])

        # 3D coordinates of every pixel center relative to sample at (0, 0, 0)
        pixel_coords = (
            self.detector_origin
            + uu[..., None] * self.W[0]
            + vv[..., None] * self.W[1]
        )

        # Normalize pixel position vectors and beam direction
        norms = np.linalg.norm(pixel_coords, axis=-1, keepdims=True)
        pixel_hats = pixel_coords / norms
        beam_hat = beam_direction / np.linalg.norm(beam_direction)

        cos_two_theta = np.clip(pixel_hats @ beam_hat, -1.0, 1.0)
        return np.rad2deg(np.arccos(cos_two_theta))

    def integrate_radial(self, image: np.ndarray, num_bins: int = 500):
        """
        Performs radial integration via a 1D histogram over cached pixel 2*theta values.
        Returns (bin_centers_deg, average_intensity).
        """
        tth_flat = self.two_theta_map.ravel()
        img_flat = image.ravel()

        tth_min = float(tth_flat.min())
        tth_max = float(tth_flat.max())

        # Weighted sum of intensities per 2*theta bin
        intensity_sum, bin_edges = np.histogram(
            tth_flat, bins=num_bins, range=(tth_min, tth_max), weights=img_flat
        )
        # Number of pixels falling into each bin (for solid-angle / ring-length normalization)
        pixel_counts, _ = np.histogram(
            tth_flat, bins=num_bins, range=(tth_min, tth_max)
        )

        # Avoid division by zero for empty bins
        avg_intensity = np.divide(
            intensity_sum,
            pixel_counts,
            out=np.zeros_like(intensity_sum, dtype=np.float64),
            where=pixel_counts > 0,
        )

        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        return bin_centers, avg_intensity


    def render_spots(self, spots : Spots, patch_size = 32, threshold = 6):
        r"""Basic 2D Gaussian rasterizer. Each gaussian has the expression:

        .. math:: f = s \exp(-[u-u_0, v-v_0] S [u-u_0, v-v_0]^T).
        
        Parameters
        ----------
        uv_corrds : Tensor
            Centroid pixel coordinates, shape ``(N, 2)``
        scale_factors : Tensor
            Intensity scale factors, shape ``(N,)``
        concentration_tensors : Tensor
            Shape concentration tensors, shape ``(N, 2, 2)``
        threshold : Tensor, shape ``(N,)``
            Per gaussian threshold value used to truncate the Gaussians. Gaussians are set to zero
            when the value falls bellow ``scale_factors*torch.exp(-theshold)``.
        patch_size : int
            For evaluation the detector is split into patches of shize `patch_size` by `patch_size`.

        Returns
        -------
        detector_image : Tensor
            Detector image, shape ``self.shape``.
        """

        # assert np.allclose(concentration_tensors[:, 0, 1], concentration_tensors[:, 1, 0])

        u, v = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]))
        f = np.zeros(self.shape)
        n_patches_dim1 = (self.shape[0]-1)//patch_size+1
        n_patches_dim2 = (self.shape[1]-1)//patch_size+1


        threshold = threshold + spots.log_partialities

        ### SnugBox algorithm from https://speedysplat.github.io/
        D = spots.concentration_tensor[:, 0, 1]**2 - spots.concentration_tensor[:, 0, 0]*spots.concentration_tensor[:, 1, 1]
        x_dargs = np.sqrt(- threshold * spots.concentration_tensor[:, 0, 1]**2/ D / spots.concentration_tensor[:, 0, 0])
        sqrt_term = np.sqrt(D  * x_dargs**2 + threshold * spots.concentration_tensor[:, 1, 1])
        y_offset = np.abs((np.abs(spots.concentration_tensor[:, 0, 1]) * x_dargs + sqrt_term)/spots.concentration_tensor[:, 1, 1])

        y_dargs = np.sqrt(- threshold * spots.concentration_tensor[:, 0, 1]**2/ D / spots.concentration_tensor[:, 1, 1])
        sqrt_term = np.sqrt(D  * y_dargs**2 + threshold * spots.concentration_tensor[:, 0, 0])
        x_offset = np.abs((np.abs(spots.concentration_tensor[:, 0, 1])* y_dargs + sqrt_term)/spots.concentration_tensor[:, 0, 0])

        # Loop over patches (Should be parallelized)
        for patch_index_1 in range(n_patches_dim1):    
            for patch_index_2 in range(n_patches_dim2):

                patch_slice = (slice(patch_size*patch_index_1, patch_size*(patch_index_1+1)),
                               slice(patch_size*patch_index_2, patch_size*(patch_index_2+1)),)
                patch_center = np.array([(patch_index_2+0.5)*patch_size, (patch_index_1+0.5)*patch_size]) 
                

                # Determine which gaussians bounding boxes intersect this patch
                in_bbox_x = np.logical_and(patch_center[0] - 0.5 * patch_size < x_offset + spots.center_uv[:,0],
                                           patch_center[0] + 0.5 * patch_size > -x_offset + spots.center_uv[:,0])
                in_bbox_y = np.logical_and(patch_center[1] - 0.5 * patch_size < y_offset + spots.center_uv[:,1],
                                           patch_center[1] + 0.5 * patch_size > -y_offset + spots.center_uv[:,1])
                include_index = np.logical_and(in_bbox_x, in_bbox_y)

                # Evaluate the gaussians
                local_coords = np.stack([u[patch_slice][None, :, :] - spots.center_uv[include_index, 0, None, None],
                                         v[patch_slice][None, :, :] - spots.center_uv[include_index, 1, None, None],
                                         ], axis=1)
                
                arg = np.einsum('xiuv,xij,xjuv->xuv' ,local_coords, spots.concentration_tensor[include_index, :, :], local_coords)
                below_threshold = arg < threshold[include_index, None, None]
                f[patch_slice] += np.sum(spots.intensities[include_index, None, None] * np.exp(-arg)*below_threshold, axis=0)

        return f

    def splat_grainshapes(
        self,
        mean_scattering_directions,
        shape_concentration_tensors,
        W,
    ):
        """ Project the labratory space shape-concentration-tensors of a range of grains along a the scattering directions
        into 2D detector pixels space.

        Parameters
        ----------
        mean_scattering_directions : Tensor
            Scattering direction unit vectors, shape ``(N, 3)``
        shape_concentration_tensors : Tensor
            Shape concentration tensors in laboratory coordinates, shape ``(N, 3, 3)``
        W : Tensor
            Pixel-direction unit vectors stacked, shape ``(2, 3)``
        pixellengths : Tensor
            Pixel lengths, shape ``(2, 3)``
            
        Returns
        -------
        projected_shape_pixelunits : Tensor
            Concentarion tensor of the projected grainshape in detector pixel units, shape ``(N, 2, 2)``  
        projected_thicknes_scale_factors : Tensor
            Intensity scaling factor due the projected thickness of the grain, shape ``(N,)``
        """

        # grain_volume = torch.sqrt(1/torch.linalg.det(shape_concentration_tensors))
        dSd = np.einsum('xi,xij,xj->x', mean_scattering_directions, shape_concentration_tensors, mean_scattering_directions)

        inner_term = shape_concentration_tensors - np.einsum(
            'xij,xj,xk,xkl->xil',
            shape_concentration_tensors,
            mean_scattering_directions,
            mean_scattering_directions,
            shape_concentration_tensors,
        ) / dSd[:, None, None]

        projected_shape_pixelunits = np.einsum(
            'ui,xij,vj->xuv', W, inner_term, W, 
        )

        return projected_shape_pixelunits, 1/np.sqrt(dSd)

    def get_corner_positions(self):

        # Pixel corner indices (u, v) for the 4 outer corners of the detector
        corner_indices = np.array([
            [0.0, 0.0],
            [self.shape[0], 0.0],
            [0.0, self.shape[1]],
            [self.shape[0], self.shape[1]],
        ])

        # 3D positions of the 4 corners relative to sample at (0, 0, 0)
        corners_3d = self.detector_origin + corner_indices @ self.W
        return corners_3d


    def get_max_scattering_angle(self, beam_direction=np.array([1.0, 0.0, 0.0])) -> float:
        """
        Computes the maximum scattering angle (2*theta, in radians) subtended
        by the four outer corners of the detector from a sample at (0, 0, 0).
        """
        corners_3d = self.get_corner_positions()

        # Normalize position vectors and beam direction
        beam_hat = beam_direction / np.linalg.norm(beam_direction)
        corner_hats = corners_3d / np.linalg.norm(corners_3d, axis=1, keepdims=True)

        cos_two_theta = np.clip(corner_hats @ beam_hat, -1.0, 1.0)
        max_two_theta = float(np.max(np.arccos(cos_two_theta)))

        return max_two_theta