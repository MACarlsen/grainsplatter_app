import copy
import numpy as np
import pprint
import gemmi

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
            self.max_two_theta = self.detector.get_max_scattering_angle()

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

        # Handle sample orientation
        omega = self.goniometer_settings['omega'] * np.pi / 180
        sample_orientation = R.from_euler('z', omega).as_matrix()
        phi_axis = np.array([-np.sin(omega), np.cos(omega), 0.0])
        phi_angle = self.goniometer_settings["rotation_during_measurement"] * np.pi / 180
        phi_rotvec = phi_axis * phi_angle


        ############################ THIS BLOCK DOES CRYSTALLOGRHY SHOULD BE WRAPPED IN A UTILITY FUNCTION ######
        B = 2 * np.pi * np.array(self.phase.cell.frac.mat.transpose().tolist())
        wavelength = self.spectrum.wavelength
        max_bragg_angle = min(0.5 * self.max_two_theta + 0.1, np.pi/2) 
        d_min = wavelength / 2 / np.sin(max_bragg_angle) 

        sg = gemmi.SpaceGroup(self.phase.spacegroup_hm)
        hkls = gemmi.make_miller_array(self.phase.cell, sg, dmin=d_min, unique=False)

        # 3. Compute d-spacings and Bragg angles (theta & 2*theta)
        d_spacings = self.phase.cell.calculate_d_array(hkls)
        sin_theta = np.clip(wavelength / (2.0 * d_spacings), -1.0, 1.0)
        theta_deg = np.degrees(np.arcsin(sin_theta))
        two_theta_deg = 2.0 * theta_deg

        # 4. Sort HKLs and angles in ascending order of Bragg angle
        sort_idx = np.argsort(theta_deg)
        hkls = hkls[sort_idx]
        d_spacings = d_spacings[sort_idx]
        theta_deg = theta_deg[sort_idx]
        two_theta_deg = two_theta_deg[sort_idx]

        # 5. Compute complex structure factors F(hkl) in sorted order
        calc_x = gemmi.StructureFactorCalculatorX(self.phase.cell)
        f_hkl = np.array([
            calc_x.calculate_sf_from_small_structure(self.phase, tuple(hkl))
            for hkl in hkls
        ], dtype=np.complex128)

        h_vectors = np.einsum('ij,gj->gi', B, hkls)
        structure_factors = np.abs(f_hkl**2)
        ############################## THIS BLOCK DOES CRYSTALLOGRHY SHOULD BE WRAPPED IN A UTILITY FUNCTION ######
        
        # Determine which grains overlap with the beam
        illuminated_grains = self.source.illuminate(self.sample, rotation=sample_orientation)


        # Chunk the computation to avoid memory problems
        num_grains = len(illuminated_grains)
        max_pairs_per_batch = 1_000_000  
        hkl_chunk_size = max(1, max_pairs_per_batch // max(1, num_grains))
        image = np.zeros(self.detector.shape, dtype=np.float64)
        total_hkls = len(h_vectors)
        total_chunks = max(1, (total_hkls + hkl_chunk_size - 1) // hkl_chunk_size)

        # Progress bar
        if progress_callback is not None:
            progress_callback(0, total_chunks)

        # Lop over chunks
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

            # Add peaks to detector image
            if len(reflections) > 0:
                spots = self.detector.get_spots(reflections, rotation=sample_orientation)
                image += self.detector.render_spots(spots, threshold=threshold)

            # Progress bar
            if progress_callback is not None:
                progress_callback(chunk_idx, total_chunks)

        # Radial integration
        two_theta, intensity = self.detector.integrate_radial(image, num_bins=1000)
        return image, two_theta, intensity