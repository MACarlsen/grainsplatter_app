import numpy as np
from scipy.spatial.transform import Rotation as R


def get_aligning_rotation(ori, hkl, B, wavelength, eta = 0.0):

    q = np.array(ori @ B @ hkl)
    theta = np.arcsin(wavelength * np.linalg.norm(q) / 4 / np.pi)

    target_orientation = np.array([-np.sin(theta), np.cos(theta)*np.cos(eta), np.cos(theta)*np.sin(eta)])

    current_orientation = q / np.linalg.norm(q)

    rotation_to_x = R.from_euler('zx',
                                (np.arctan2(np.sqrt(current_orientation[1]**2 +current_orientation[2]**2, ), current_orientation[0]),
                                    np.arctan2(current_orientation[2], current_orientation[1]),)).inv()
    rotation_to_target = R.from_euler('zx',
                                (np.arctan2(np.sqrt(target_orientation[1]**2 +target_orientation[2]**2, ), target_orientation[0]),
                                    np.arctan2(target_orientation[2], target_orientation[1]),))

    total_rotation = (rotation_to_target*rotation_to_x)
    return total_rotation
