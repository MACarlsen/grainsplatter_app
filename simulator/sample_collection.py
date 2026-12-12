
from simulator.grains import Grains
import numpy as np
from scipy.spatial.transform import Rotation as R
from xrd_simulator.phase import Phase

def make_random_tensor(axis_1, axis_2):
    random_direction = np.random.randn(3)
    random_direction = random_direction/np.linalg.norm(random_direction)
    tensor = axis_1**2 * np.eye(3) + (axis_2**2-axis_1**2) * np.outer(random_direction, random_direction)
    return tensor


def make_sand_sample(height = 1.0, numberGrains = 10000, radius=5.0, omega = 0.0):


    N_gaussians = 7 * numberGrains
    
    tetrahedron_bbox_size = 1.0
    tetr_vertexes = np.array(
        [[tetrahedron_bbox_size, tetrahedron_bbox_size, tetrahedron_bbox_size,],
        [tetrahedron_bbox_size, -tetrahedron_bbox_size, -tetrahedron_bbox_size,],
        [-tetrahedron_bbox_size, tetrahedron_bbox_size, -tetrahedron_bbox_size,],
        [-tetrahedron_bbox_size, -tetrahedron_bbox_size, tetrahedron_bbox_size,],
        ]
    )

    positions = np.zeros((N_gaussians, 3))
    shape_concentration_tensors = np.zeros((N_gaussians, 3, 3))
    orientations = np.zeros((N_gaussians, 3, 3))
    misorientation_tensors = np.zeros((N_gaussians, 3, 3))
    strain = np.zeros((N_gaussians, 3, 3))
    deformation_spread_tensor = np.zeros((N_gaussians, 3, 3, 3, 3))
    deformation_spread_tensor[:, 0,0,0,0] = 1/0.0001**2
    deformation_spread_tensor[:, 1,1,1,1] = 1/0.0001**2
    deformation_spread_tensor[:, 2,2,2,2] = 1/0.0001**2
    

    rng = np.random.default_rng()

    r = radius * np.sqrt(rng.uniform(0, 1, size=numberGrains))
    theta = rng.uniform(0, 2 * np.pi, size=numberGrains)
    y = rng.uniform(-height / 2, height / 2, size=numberGrains)

    x = r * np.cos(theta)
    z = r * np.sin(theta)
    mean_positions = np.column_stack((x, y, z))

    average_grain_volume = height * radius**2 / numberGrains
    average_grain_len = np.power(average_grain_volume , 1/3)
    misorientation_magnitude = 1e-4

    for n in range(numberGrains):


        size = (np.random.rand(1) * 0.4 + 0.8) * average_grain_len

        # Misorientation
        misorientation_tensor = make_random_tensor(
            np.random.uniform(1/(0.5 * misorientation_magnitude), 1/(2.0 * misorientation_magnitude)),
            np.random.uniform(1/(0.5 * misorientation_magnitude), 1/(2.0 * misorientation_magnitude)),
        )

        #Center gaussian
        positions[7*n] = mean_positions[n]
        shape_concentration_tensors[7*n] = 2 * np.eye(3) * 1/size**2
        ori = R.random().as_matrix()
        orientations[7*n] =  ori
        misorientation_tensors[7*n] = misorientation_tensor

        edge_index = 0
        for ii, vert1 in enumerate(tetr_vertexes):
            for vert2 in tetr_vertexes[ii+1:]:
                edge_index+=1

                #Edge gaussian
                positions[7*n+edge_index] = np.einsum('ij,j->i', ori, 2.0*(vert1+vert2))*size + mean_positions[n]
                shape_concentration_tensors[7*n+edge_index] = np.linalg.inv(np.einsum('ij,jk,lk->il', ori, (np.eye(3)/8 + np.outer(vert1-vert2, vert1-vert2)/8), ori)*size**2)
                orientations[7*n+edge_index] = ori
                misorientation_tensors[7*n+edge_index] = misorientation_tensor



    grains = Grains(
        positions,
        shape_concentration_tensors,
        orientations,
        misorientation_tensors,
        strain,
        deformation_spread_tensor,
        max_grain_size = 1.2 * size,
        max_misorientation = 2*misorientation_magnitude
    )

    phase = Phase(
        unit_cell=[4.926, 4.926, 5.4189, 90.0, 90.0, 120.0],
        sgname="P3221",  # (Quartz)
        path_to_cif_file="simulator/cifs/quartz.cif",  # phases can be defined from crystalographic information files
    )

    return grains, phase


def tetr_powder(
        N_crystals = 100,
        sample_size = 2.0,
        crystallite_size = 0.1,
        misorientation_magnitude = 0.001
):

    N_gaussians = 7 * N_crystals
    sample_size = 2.0
    # strain = 0.0
    # strain_broadedning_scale_factor = 0.0

    tetrahedron_bbox_size = 1.0

    tetr_vertexes = np.array(
        [[tetrahedron_bbox_size, tetrahedron_bbox_size, tetrahedron_bbox_size,],
        [tetrahedron_bbox_size, -tetrahedron_bbox_size, -tetrahedron_bbox_size,],
        [-tetrahedron_bbox_size, tetrahedron_bbox_size, -tetrahedron_bbox_size,],
        [-tetrahedron_bbox_size, -tetrahedron_bbox_size, tetrahedron_bbox_size,],
        ]
    )

    positions = np.zeros((N_gaussians, 3))
    shape_concentration_tensors = np.zeros((N_gaussians, 3, 3))
    orientations = np.zeros((N_gaussians, 3, 3))
    misorientation_tensors = np.zeros((N_gaussians, 3, 3))
    strain = np.zeros((N_gaussians, 3, 3))
    deformation_spread_tensor = np.zeros((N_gaussians, 3, 3, 3, 3))

    for n in range(N_crystals):

        mean_position = np.random.rand(3)*sample_size - sample_size/2
        size = (np.random.rand(1) * 0.4 + 0.8) * crystallite_size

        # Misorientation
        misorientation_tensor = make_random_tensor(
            np.random.uniform(1/(0.5 * misorientation_magnitude), 1/(2.0 * misorientation_magnitude)),
            np.random.uniform(1/(0.5 * misorientation_magnitude), 1/(2.0 * misorientation_magnitude)),
        )

        #Center gaussian
        positions[7*n] = mean_position
        shape_concentration_tensors[7*n] = 4 * np.eye(3) * 1/size**2
        ori = R.random().as_matrix()
        orientations[7*n] =  ori
        misorientation_tensors[7*n] = misorientation_tensor

        edge_index = 0
        for ii, vert1 in enumerate(tetr_vertexes):
            for vert2 in tetr_vertexes[ii+1:]:
                edge_index+=1

                #Edge gaussian
                positions[7*n+edge_index] = np.einsum('ij,j->i', ori, 2.0*(vert1+vert2))*size + mean_position
                shape_concentration_tensors[7*n+edge_index] = np.linalg.inv(np.einsum('ij,jk,lk->il', ori, (np.eye(3)/8 + np.outer(vert1-vert2, vert1-vert2)/8), ori)*size**2)
                orientations[7*n+edge_index] = ori
                misorientation_tensors[7*n+edge_index] = misorientation_tensor



    grains = Grains(
        positions,
        shape_concentration_tensors,
        orientations,
        misorientation_tensors,
        strain,
        deformation_spread_tensor,
        max_grain_size = 1.2 * crystallite_size,
    )

    return grains