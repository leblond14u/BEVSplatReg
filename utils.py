from multiprocessing.managers import Namespace

import numpy as np
import json
from scipy.spatial.transform import Rotation as R
import os
import sys
import cv2



def load_gt_transformations(npz_path):
    """
    Load ground-truth transformation matrices from an .npz file
    containing a pickled dictionary of transformations.

    Args:
        npz_path (str): Path to the .npz file.

    Returns:
        scene_names (list): Sorted list of scene name keys.
        transform_matrices (list of np.ndarray): Corresponding 4x4 transformation matrices.
    """
    try:
        data = np.load(npz_path, allow_pickle=True)
        transformations = data['transformations'].item()
        gt_list = transformations['gt_transformations_list']

        scene_names = sorted(gt_list.keys())
        transform_matrices = [gt_list[scene] for scene in scene_names]

        return scene_names, transform_matrices
    except Exception as e:
        print(f"Error loading transformations: {e}")
        return [], []
    
def load_gt_translation(npz_path):
    """
    Load ground-truth transformation matrices from an .npz file
    containing a pickled dictionary of transformations.

    Args:
        npz_path (str): Path to the .npz file.

    Returns:
        scene_names (list): Sorted list of scene name keys.
        transform_matrices (list of np.ndarray): Corresponding 4x4 transformation matrices.
    """
    try:
        data = np.load(npz_path, allow_pickle=True)
        transformations = data['transformations'].item()
        gt_list = transformations['gt_transformations_list']

        scene_names = sorted(gt_list.keys())
        transform_matrices = [gt_list[scene] for scene in scene_names]
        translation_matrices = [mat[:3, 3] for mat in transform_matrices]  # Extract translation vectors

        return scene_names, translation_matrices
    except Exception as e:
        print(f"Error loading transformations: {e}")
        return [], []

# scene, transforms = load_gt_transformations("/home/hleblond/Bureau/PhD/GLOBE/gs_output_data/test_transformations.npz")
# print("Scene Names:", scene[1])
# print("Transforms:", transforms[1])
    

def load_dataset_path_json(json_path="all_dataset_paths.json"):
    """
    Load the JSON file containing all dataset absolute paths.
    Returns a list of full paths.
    """
    with open(json_path, "r") as f:
        data = json.load(f)
    return data

def load_gs_metadata_json_inputs(json_path="output_structure.json", overlap_percent="20%"):
    """
    Load the JSON with dataset structure and return the inputs
    for a given overlap percentage (e.g., "20%", "40%", "60%", "80%").

    Returns a dict with keys: list_input_A, list_input_B, dataset
    or None if the percentage key is not found.
    """
    with open(json_path, "r") as f:
        dataset_json = json.load(f)
    
    return dataset_json.get(overlap_percent, None)

def load_GT_matrix_from_cfg_file(cfg_file_path):
    # Read the config file content
    with open(cfg_file_path, 'r') as f:
        cfg_text = f.read().strip()

    # Evaluate the Namespace string to get a real Namespace object
    try:
        cfg = eval(cfg_text, {"Namespace": Namespace})
    except Exception as e:
        raise ValueError(f"Failed to parse config file: {e}")

    # Build the GT matrix path
    gt_matrix_path = os.path.join(cfg.source_path, 'GT_transform.npy')

    if not os.path.exists(gt_matrix_path):
        raise FileNotFoundError(f"GT_transform.npy not found at {gt_matrix_path}")

    # Load and return the matrix
    return np.load(gt_matrix_path)

def load_GT_matrix_from_dataset_path(dataset_path):

    # Build the GT matrix path
    gt_matrix_path = os.path.join(dataset_path, 'GT_transform.npy')

    if not os.path.exists(gt_matrix_path):
        raise FileNotFoundError(f"GT_transform.npy not found at {gt_matrix_path}")

    # Load and return the matrix
    return np.load(gt_matrix_path)


def rotation_matrix_to_euler_degrees(R_mat, order='xyz'):
    """
    Converts a 3x3 rotation matrix to Euler angles in degrees.
    
    Args:
        R_mat: 3x3 numpy array (rotation matrix)
        order: Order of Euler rotations, e.g., 'xyz', 'zyx', etc.

    Returns:
        Euler angles (in degrees) as a NumPy array
    """
    r = R.from_matrix(R_mat)
    euler_deg = r.as_euler(order, degrees=True)
    return euler_deg


def fix_estimated_rotation(R_est):
    R_fixed = R_est.copy()
    # Flip signs on second column and second row
    R_fixed[1, 1] *= -1
    R_fixed[1, 0] *= -1
    # Flip signs on third row and third column (Z-axis flip)
    R_fixed[2, 2] *= -1
    return R_fixed

def fix_estimated_pose(Estimated_pose):
    pose_fixed = Estimated_pose.copy()
    pose_fixed[:3, :3] = fix_estimated_rotation(pose_fixed[:3, :3])
    return pose_fixed

def compute_success_and_robust_metrics(list_of_rot_errors, list_of_trans_errors):
    import numpy as np
    
    # Convert lists to arrays
    rot_errors = np.array(list_of_rot_errors)
    trans_errors = np.array(list_of_trans_errors)

    threshold_rot = 5.0       # degrees
    threshold_trans = 0.2     # meters

    # Success = below both thresholds
    success_mask = (rot_errors <= threshold_rot) & (trans_errors <= threshold_trans)
    success_indices = np.where(success_mask)[0]

    # Outliers = above either threshold
    outlier_mask = ~success_mask
    outlier_indices = np.where(outlier_mask)[0]

    success_ratio = len(success_indices) / len(trans_errors)

    if len(success_indices) == 0:
        return success_ratio, outlier_indices, None, None, None, None

    # Compute metrics for successful runs
    successful_rot_errors = rot_errors[success_indices]
    successful_trans_errors = trans_errors[success_indices]

    mean_rot_success = np.mean(successful_rot_errors)
    median_rot_success = np.median(successful_rot_errors)
    mean_trans_success = np.mean(successful_trans_errors)
    median_trans_success = np.median(successful_trans_errors)

    return (
        success_ratio,
        outlier_indices,
        mean_rot_success,
        median_rot_success,
        mean_trans_success,
        median_trans_success,
    )




