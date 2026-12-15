import copy
import numpy as np
import pprint
from xfab.tools import form_b_mat

from scipy.spatial.transform import Rotation as R

from simulator.sample_collection import make_sand_sample
from simulator.detector import build_flat_detector
from simulator.light import make_gaussian_beam
from simulator.spectrum import Monochromatic


class XRDSimulator:
    def __init__(self, config_dict: dict | None = None):
        self.detector_type = None
        self.detector_parameters = None
        self.detector = None

        self.sample_type = None
        self.sample_parameters = None
        self.sample = None
        self.phase = None

        self.source_type = None
        self.source_parameters = None
        self.source = None

        self.spectrum_type = None
        self.spectrum_parameters = None
        self.spectrum = None

        if config_dict is not None:
            self.update_parameters(config_dict)

    def update_parameters(self, config_dict: dict):

        pprint.pp(config_dict)
        """Updates only the sub-components whose type or parameters changed."""


        # 0. Goniometer
        self.goniometer_settings = config_dict['gonimeter']

        # 1. Detector
        det_type = config_dict['detector_type']
        det_params = config_dict['detector']
        if det_type != self.detector_type or det_params != self.detector_parameters:
            if det_type == 'flat':
                self.detector = build_flat_detector(**det_params)
            elif det_type == 'curved':
                raise NotImplementedError("Curved detector not implemented yet.")
            else:
                raise ValueError(f"Detector type '{det_type}' not known.")
            self.detector_type = det_type
            self.detector_parameters = copy.deepcopy(det_params)

        # 2. Sample (expensive to rebuild—only runs if sample settings changed)
        samp_type = config_dict['sample_type']
        samp_params = config_dict['sample']
        if samp_type != self.sample_type or samp_params != self.sample_parameters:
            if samp_type == 'sand':
                self.sample, self.phase = make_sand_sample(**samp_params)
            else:
                raise ValueError(f"Sample '{samp_type}' not known.")
            self.sample_type = samp_type
            self.sample_parameters = copy.deepcopy(samp_params)

        # 3. Source
        src_type = config_dict['source_type']
        src_params = config_dict['source']
        if src_type != self.source_type or src_params != self.source_parameters:
            if src_type == 'gaussian':
                self.source = make_gaussian_beam(**src_params)
            elif src_type == 'divergent':
                raise NotImplementedError("Divergent source not implemented yet.")
            else:
                raise ValueError(f"Source type '{src_type}' not known.")
            self.source_type = src_type
            self.source_parameters = copy.deepcopy(src_params)

        # 4. Spectrum
        spec_type = config_dict['spectrum_type']
        spec_params = config_dict['spectrum']
        if spec_type != self.spectrum_type or spec_params != self.spectrum_parameters:
            if spec_type == 'monochromatic':
                print('Changing wavelengths')
                wavelength = 12.398 / spec_params['photonEnergy']
                realtive_bandwidth = spec_params['relativeBandwidth'] / 100
                self.spectrum = Monochromatic(wavelength, relative_bandwidth=realtive_bandwidth)
            elif spec_type == 'anode':
                raise NotImplementedError("Anode spectrum not implemented yet.")
            else:
                raise ValueError(f"Spectrum type '{spec_type}' not known.")
            self.spectrum_type = spec_type
            self.spectrum_parameters = copy.deepcopy(spec_params)

    def compute_diffraction_pattern(self, progress_callback=None, threshold = 6):

        
        omega = self.goniometer_settings['omega'] * np.pi / 180
        sample_orientation = R.from_euler('z', omega).as_matrix()


        phi_axis = np.array([-np.sin(omega), np.cos(omega), 0.0])
        phi_angle = self.goniometer_settings["rotation_during_measurement"] * np.pi / 180
        phi_rotvec = phi_axis * phi_angle

        max_two_theta = self.detector.get_max_scattering_angle()
        max_bragg_angle = 0.5 * max_two_theta + np.deg2rad(1.0)
        wavelength = self.spectrum.wavelength

        B = np.array(form_b_mat(self.phase.unit_cell))
        self.phase._setup_diffracting_planes(
            wavelength=wavelength, min_bragg_angle=0.0, max_bragg_angle=max_bragg_angle
        )
        miller_indices = np.array(self.phase.miller_indices)
        h_vectors = np.einsum('ij,gj->gi', B, miller_indices)
        structure_factors = np.sum(self.phase.structure_factors**2, axis=1)

        # Filter zero-intensity reflections
        valid = structure_factors > 1e-6
        h_vectors = h_vectors[valid]
        structure_factors = structure_factors[valid]

        # Determine which grains overlap with the beam
        illuminated_grains = self.source.illuminate(self.sample, rotation=sample_orientation)

        # Chunk the computation to avoid memory problems
        num_grains = len(illuminated_grains)
        max_pairs_per_batch = 1_000_000  
        hkl_chunk_size = max(1, max_pairs_per_batch // max(1, num_grains))

        # Pre-allocate the full detector image
        image = np.zeros(self.detector.shape, dtype=np.float64)
        total_hkls = len(h_vectors)
        total_chunks = max(1, (total_hkls + hkl_chunk_size - 1) // hkl_chunk_size)


        # Report initial 0 / total state
        if progress_callback is not None:
            progress_callback(0, total_chunks)

        for chunk_idx, start in enumerate(range(0, total_hkls, hkl_chunk_size), start=1):
            end = start + hkl_chunk_size
            h_chunk = h_vectors[start:end]
            sf_chunk = structure_factors[start:end]

            reflections = self.spectrum.diffract(
                illuminated_grains,
                h_chunk,
                sf_chunk,
                rotation=sample_orientation,
                rotation_during_measurement = phi_rotvec,
                threshold=threshold,
            )

            if len(reflections) > 0:
                spots = self.detector.get_spots(reflections, rotation=sample_orientation)
                image += self.detector.render_spots(spots, threshold=threshold)

            if progress_callback is not None:
                progress_callback(chunk_idx, total_chunks)



        two_theta, intensity = self.detector.integrate_radial(image, num_bins=1000)


        return image, two_theta, intensity