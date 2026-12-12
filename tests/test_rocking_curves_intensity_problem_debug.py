from simulator.grains import Grains
from simulator.light import GaussianBeam
from simulator.spectrum import Monochromatic
from simulator.detector import build_single_reflection_detector

import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

def make_simulation_structures(
    wavelength = 0.7,
    theta_angle = 30 * np.pi / 180,
    relative_bandwidth = 1e-6,
    strain_spread_value = 1e-6,
    vertical_beam_divergence = 1e-6,
    horizontal_beam_divergence = 1e-6,
    isotropic_misorientation = 0.0015,
):

    # We done need a full crystal structure for a single reflection experiment.
    k = 2*np.pi / wavelength
    h_vectors = 2 * k * np.sin(theta_angle) * np.array([-np.sin(theta_angle), np.cos(theta_angle), 0.0])[None, :]

    grains = Grains()

    # grains.orientations[0, :, :] = R.from_rotvec(-np.array([1, 1, 1]) * 0.33 * 1e-2).as_matrix()

    grains.shape_concentration_tensors[0,...] = np.eye(3) * (1/0.25)**2\
    + 0.0 *(1/0.5)**2 * 1/3 * np.outer(np.array([1, 1, 1]), np.array([1, 1, 1]))
    grains.misorientation_tensors[0,...] = np.eye(3) * (1/isotropic_misorientation)**2\
        - 0.8 *(1/isotropic_misorientation)**2 * 1/3 * np.outer(np.array([1, 1, 1]), np.array([1, 1, 1]))
    

    deformation_spread_tensor = np.zeros((1, 3, 3, 3, 3))
    deformation_spread_tensor[:, 0,0,0,0] = 1/strain_spread_value**2
    deformation_spread_tensor[:, 1,1,1,1] = 1/strain_spread_value**2
    deformation_spread_tensor[:, 2,2,2,2] = 1/strain_spread_value**2
    grains.averaged_square_strain[:, ...] = deformation_spread_tensor
    
    grains.max_grain_size = 0.1
    grains.max_misorientation = isotropic_misorientation

    beam = GaussianBeam()
    beam.beam_concentration_tensor = np.diag([0.0, (1/100.0)**2, (1/100.0)**2,])
    beam.angular_divergence_concentration = np.diag([0.0, (1/vertical_beam_divergence)**2, (1/horizontal_beam_divergence)**2,])

    spectrum = Monochromatic(wavelength=wavelength,
                            relative_bandwidth=relative_bandwidth)

    detector = build_single_reflection_detector(
        two_theta=2*theta_angle,
        eta=0.0,
        shape = (512, 512),
        pixelsize=0.025,
        detector_distance=500,
    )

    return grains, beam, spectrum, detector, h_vectors



def test_rocking_curve_widths():

    grains, beam, spectrum, detector, h_vectors = make_simulation_structures()

    # h_vectors = grains.orientations[0].T @ h_vectors[0]
    # h_vectors= h_vectors[None, :]

    rocking_angles = np.linspace(-0.02, 0.02, 512)
    RSM_simulated = np.zeros((512,)*3)

    intensity = 0
    intensities = []
    for rock_index, rocking_angle in enumerate(rocking_angles):

        rot = R.from_euler('z', rocking_angle).as_matrix()



        # print(grains.orientations.shape)
        # print(beam.)

        illuminated_grains = beam.illuminate(grains, rotation=rot)
        reflections = spectrum.diffract(illuminated_grains, h_vectors, np.array([1.0,]))
        spots = detector.get_spots(reflections, rotation=rot)
        if spots.center_uv.shape[0] == 1:
            intensities.append(spots.intensities[0] / np.sqrt(np.linalg.det(spots.concentration_tensor[0])))       
            intensity += spots.intensities[0] / np.sqrt(np.linalg.det(spots.concentration_tensor[0]))
        else:
            intensities.append(0)
            
        
        # image = detector.render_spots(spots)
        # RSM_simulated[rock_index, :, :] = image

        



        # plt.imshow(image.T)
        # plt.show()
        # return 0

    print(intensity)
    intensity = 0
    plt.plot(intensities)
    intensities = []

    isotropic_misorientation = 0.0015 

    grains.misorientation_tensors[0,...] = np.eye(3) * (1/isotropic_misorientation)**2\
            + 0.3 *(1/isotropic_misorientation)**2 * 1/3 * np.outer(np.array([1, 1, 1]), np.array([1, 1, 1]))

    for rock_index, rocking_angle in enumerate(rocking_angles):

        rot = R.from_euler('z', rocking_angle).as_matrix()



        # print(grains.orientations.shape)
        # print(beam.)


        illuminated_grains = beam.illuminate(grains, rotation=rot)
        reflections = spectrum.diffract(illuminated_grains, h_vectors, np.array([1.0,]))
        spots = detector.get_spots(reflections, rotation=rot)
        if spots.center_uv.shape[0] == 1:   
            intensities.append(spots.intensities[0] / np.sqrt(np.linalg.det(spots.concentration_tensor[0])))  
            intensity += spots.intensities[0] / np.sqrt(np.linalg.det(spots.concentration_tensor[0]))
        else:
            intensities.append(0)
            
        
        # image = detector.render_spots(spots)
        # RSM_simulated[rock_index, :, :] = image

        



        # plt.imshow(image.T)
        # plt.show()
        # return 0

    
    plt.plot(np.array(intensities))
    print(intensity)
    plt.show()

    return 0
    return 0
    print('Integrated RSM divided by grain volume (Expected 2155000)')
    # print(np.sum(RSM_simulated))
    print(np.sum(RSM_simulated))
    print(np.sum(RSM_simulated) / intensity)
    # print(1/np.linalg.det(grains.shape_concentration_tensors[0]))

    fig, axs = plt.subplots(2,2, figsize = (8,8))
    n_pixels = 512
    rocking_steps = 512
    pixelsize = detector.pixel_size
    detector_distance = 500

    theta = 30 * np.pi / 180
    y_lab = (np.arange(n_pixels) - n_pixels/2) * pixelsize
    z_lab = np.tan(2 * theta) * detector_distance
    eta_pixels = np.atan2(y_lab, z_lab)
    q_orth_coord = 1 / (2 * np.sin(theta)) * eta_pixels

    # axs[0,0].imshow(np.log10(RSM_simulated[rocking_steps//2, :, :]))
    axs[0,0].imshow(np.sum(RSM_simulated, axis=2), extent = (q_orth_coord[0], q_orth_coord[-1], rocking_angles[0], rocking_angles[-1]))
    axs[0,0].set_title('RSM averaged over detector z')
    axs[0,0].set_xlabel('Apparent q_roll')
    axs[0,0].set_ylabel('Rocking angle (q_rock)')

    from simulator.spectrum import _project_misorientation_tensor
    g = grains.orientations[0]
    p = h_vectors[0]
    p = p / np.linalg.norm(p)
    T_proj = np.array(_project_misorientation_tensor(grains.misorientation_tensors, p[None, :]))[0]



    q_rock = np.array([np.cos(theta), np.sin(theta), 0])
    q_roll = np.array([0, 0, 1])
    trans_mat = np.stack([q_roll, q_rock])
    T_proj_reduced = np.einsum('ui,ij,vj->uv', trans_mat, T_proj, trans_mat)
    misori_projected_eta = np.sqrt(np.linalg.inv(T_proj_reduced)[0,0])
    
    

    shape_tensor = np.linalg.inv(grains.shape_concentration_tensors[0])
    prop_factor = y_lab[-1] / eta_pixels[-1]
    
    a = 1 / (misori_projected_eta * (2*np.sin(theta)) * detector_distance / detector.pixel_size)**2
    b = 1/shape_tensor[0, 0] * pixelsize**2
    c = 1/ (1/a + 1/b)

    pixel_number = np.arange(n_pixels) - n_pixels/2
    

    axs[0,1].plot(eta_pixels, np.sum(RSM_simulated, axis =(0,2))/np.max(np.sum(RSM_simulated, axis =(0,2))), linewidth = 4)
    axs[0,1].plot(eta_pixels, np.exp(-pixel_number**2 * a ), '--')
    axs[0,1].plot(eta_pixels, np.exp(-pixel_number**2 * b), '--')
    axs[0,1].plot(eta_pixels, np.exp(-pixel_number**2 * c), 'k--')
    axs[0,1].legend(['Simulated angular width', 'misorientation contribution', 'grain size contribution', 'combined effects'])
    axs[0,1].set_xlabel('Eta (rad)')

    
    z_det = np.arange(n_pixels) * pixelsize - n_pixels/2
    z_mid = np.mean(z_det)
    axs[1,0].plot(z_det, np.sum(RSM_simulated, axis =(0,1))/np.max(np.sum(RSM_simulated, axis =(0,1))), linewidth = 4)
    axs[1,0].plot(z_det, np.exp(-(z_det -z_mid)**2 * 1/shape_tensor[1, 1]), '--',  color='C2')
    axs[1,0].set_xlabel('Detector z (\u03bcm)')


    
    misori_projected_rock = 1/np.linalg.inv(T_proj_reduced)[1,1]

    axs[1,1].plot(rocking_angles, np.sum(RSM_simulated, axis =(1,2))/np.max(np.sum(RSM_simulated, axis =(1,2))), linewidth = 4)
    axs[1,1].plot(rocking_angles, np.exp(-rocking_angles**2 * misori_projected_rock), '--',  color='C1')
    axs[1,1].set_xlabel('Rocking angle (q_rock)')
    plt.show()




if __name__ == "__main__":

    test_rocking_curve_widths()