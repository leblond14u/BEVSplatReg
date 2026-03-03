import sys
sys.path.append('/home/hleblond/Bureau/PhD/GLOBE')

import os
import json
import numpy as np
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData
import matplotlib.pyplot as plt

from submodules.LightGlue.lightglue import viz2d  # Assuming viz2d is from a module 'utils'

import random  # For random.seed
import torch  # For torch.manual_seed
import numpy as np  # For np.random.seed
import cv2  # For cv2.setRNGSeed

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)  # Seed NumPy random operations
cv2.setRNGSeed(42)  # Seed OpenCV random operations

############ File I/O and Loading Utilities ############

def load_depth_image(path):
    """
    Loads a depth image from the given path and converts it into a NumPy array.
    
    Parameters:
        path (str): File path to the depth image.
    
    Returns:
        np.ndarray: Depth image as a NumPy array.
    """
    image_path = os.path.join(path, "renders_V2/BEV_image_ortho_V2_depth_argmax.tiff")
    depth_image = Image.open(image_path)
    depth_array = np.array(depth_image)
    return depth_array


def load_ply_pointcloud(path):
    """
    Loads a .ply file and returns the point cloud (x, y, z, opacity, scale_0, scale_1, scale_2) as a NumPy array.

    Parameters:
        path (str): Path to the .ply file.

    Returns:
        np.ndarray: Array of shape (N, 7) containing the point cloud data.
    """
    plydata = PlyData.read(path)
    vertex = plydata['vertex']
    pointcloud = np.stack([vertex['x'], vertex['y'], vertex['z'], vertex['opacity'], vertex['scale_0'], vertex['scale_1'], vertex['scale_2']], axis=-1)
    return pointcloud


############ Geometric Operations ############

def rotation_matrix(axis, angle):
    """
    Generate a 3D rotation matrix for a given axis ('x', 'y', or 'z') and angle (in radians).
    
    Parameters:
        axis (str): Axis of rotation ('x', 'y', or 'z').
        angle (float): Rotation angle in radians.
    
    Returns:
        np.ndarray: 3x3 rotation matrix.
    """
    if axis == 'x':
        Rot = np.array([
            [1, 0, 0],
            [0, np.cos(angle), -np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)]
        ])
    elif axis == 'y':
        Rot = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)]
        ])
    elif axis == 'z':
        Rot = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])
    else:
        raise ValueError("Invalid axis! Choose 'x', 'y', or 'z'.")
    
    return Rot


############ 3D Gaussian Splatting Data Access Functions ############

def get_BEV_img_from_GS_output_name(output1, output2, noise=0):
    """
    Constructs file paths to BEV (bird's eye view) images based on output names.
    
    Parameters:
        output1 (str): Name of the first GS output folder.
        output2 (str): Name of the second GS output folder.
        orthographic (bool): Whether to retrieve orthographic view images.
    
    Returns:
        tuple[str, str]: Paths to BEV images for output1 and output2.
    """
    # path = "/home/hleblond/Bureau/PhD/Depth_3DGS/output/"
    # path_1 = path + output1 + "/"
    # path_2 = path + output2 + "/"
    path_1 = output1 + "/"
    path_2 = output2 + "/"

    if noise == 0:
        img_name = "BEV_image_ortho_V2.png"
        path_BEV_1 = path_1 + "renders_V2/" + img_name
        path_BEV_2 = path_2 + "renders_V2/" + img_name
    if noise == 1:
        img_name = "BEV_image_ortho_V2.png"
        path_BEV_1 = path_1 + "renders_noise/" + img_name
        path_BEV_2 = path_2 + "renders_noise/" + img_name
    elif noise == 2:
        img_name = "BEV_image_ortho_V2_noise_2.png"
        path_BEV_1 = path_1 + "renders_noise/" + img_name
        path_BEV_2 = path_2 + "renders_noise/" + img_name

    return path_BEV_1, path_BEV_2

def get_BEV_density_img_from_GS_output_name(output1, output2, noise=0):
    """
    Constructs file paths to BEV (bird's eye view) images based on output names.
    
    Parameters:
        output1 (str): Name of the first GS output folder.
        output2 (str): Name of the second GS output folder.
        orthographic (bool): Whether to retrieve orthographic view images.
    
    Returns:
        tuple[str, str]: Paths to BEV images for output1 and output2.
    """
    # path = "/home/hleblond/Bureau/PhD/Depth_3DGS/output/"
    # path_1 = path + output1 + "/"
    # path_2 = path + output2 + "/"
    path_1 = output1 + "/"
    path_2 = output2 + "/"

    if noise == 0:
        img_name = "BEV_image_ortho_density_V2.png"
        path_BEV_1 = path_1 + "renders_V2/" + img_name
        path_BEV_2 = path_2 + "renders_V2/" + img_name
    if noise == 1:
        img_name = "BEV_image_ortho_density_V2.png"
        path_BEV_1 = path_1 + "renders_noise/" + img_name
        path_BEV_2 = path_2 + "renders_noise/" + img_name
    elif noise == 2:
        img_name = "BEV_image_ortho_density_V2_noise_2.png"
        path_BEV_1 = path_1 + "renders_noise/" + img_name
        path_BEV_2 = path_2 + "renders_noise/" + img_name 

    return path_BEV_1, path_BEV_2

def load_GS_map_from_GS_output_name(output1, output2):
    """
    Loads Gaussian Splatting point clouds from two output folders.

    Parameters:
        output1 (str): Name of the first output folder.
        output2 (str): Name of the second output folder.
    
    Returns:
        tuple[np.ndarray, np.ndarray]: Point cloud arrays from both outputs.
    """
    path = "/home/hleblond/Bureau/PhD/Depth_3DGS/output/"
    path_1 = path + output1 + "/"
    path_2 = path + output2 + "/"
    path_map_1 = path_1 + "point_cloud/iteration_10000/point_cloud.ply"
    path_map_2 = path_2 + "point_cloud/iteration_10000/point_cloud.ply"
    GS_centroid_cloud_1 = load_ply_pointcloud(path_map_1)
    GS_centroid_cloud_2 = load_ply_pointcloud(path_map_2)
    return GS_centroid_cloud_1, GS_centroid_cloud_2


def get_BEV_pose_from_GS_output_name(output1, output2):
    """
    Loads pose matrices for two GS render outputs.

    Parameters:
        output1 (str): First output folder name.
        output2 (str): Second output folder name.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pose matrices from both folders.
    """
    path = "/home/hleblond/Bureau/PhD/Depth_3DGS/output/"
    path_1 = path + output1 + "/renders_V2/"
    path_2 = path + output2 + "/renders_V2/"
    pose_file = "camera_center_pose_and_rot_no_noise.npy"
    pose_1 = np.load(path_1 + pose_file)
    pose_2 = np.load(path_2 + pose_file)
    return pose_1, pose_2


def load_gs_metadata_inputs(file_path):
    """
    Loads the dataset from the JSON file and processes it.
    """
    with open(file_path, 'r') as file:
        scan_data = json.load(file)
        
    data = {}
    for percentage, content in scan_data.items():
        list_input_A = content.get("list_input_A", [])
        list_input_B = content.get("list_input_B", [])
        dataset = content.get("dataset", "ScanNet")  # Defaulting to ScanNet
        
        data[percentage] = {
            "list_input_A": list_input_A,
            "list_input_B": list_input_B,
            "dataset": dataset
        }
    
    return data

def extract_list_data(dataset, percentage):
    """
    Extract list_input_A and list_input_B for a given percentage group and dataset.
    """
    list_input_A = dataset.get(percentage, {}).get("list_input_A", [])
    list_input_B = dataset.get(percentage, {}).get("list_input_B", [])
    
    return list_input_A, list_input_B

############ Image Processing Utilities ############

def add_center_marker(image_tensor):
    """
    Computes the center pixel coordinates of the image.

    Parameters:
        image_tensor (torch.Tensor): Image tensor of shape (C, H, W).
    
    Returns:
        tuple[None, tuple[int, int]]: None and (x, y) center coordinates.
    """
    image_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    (h, w) = image_np.shape[:2]
    center = (w // 2, h // 2)
    return None, center

def pad_images_to_square_numpy(image1, image2):
    """
    Pads two input NumPy arrays to the same square shape (bottom and right)
    based on the maximum height or width across both images.
    
    Supports grayscale (H, W) and color (H, W, C) images.
    
    Returns:
        padded_image1, padded_image2: images of shape (target, target) or (target, target, C)
    """
    if image1 is None or image2 is None:
        raise ValueError("One or both images are not loaded properly.")

    # Check dimensions
    if image1.ndim not in [2, 3] or image2.ndim not in [2, 3]:
        raise ValueError("Images must be 2D (grayscale) or 3D (color).")

    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    # Determine target size
    target_size = max(h1, w1, h2, w2)

    def pad_to_target(img, target_h, target_w):
        pad_h = target_h - img.shape[0]
        pad_w = target_w - img.shape[1]
        if img.ndim == 2:
            return np.pad(img, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
        else:
            return np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)

    padded_image1 = pad_to_target(image1, target_size, target_size)
    padded_image2 = pad_to_target(image2, target_size, target_size)

    return padded_image1, padded_image2 

def pad_images_to_same_shape_tensor(image1, image2):
    """
    Pads two input tensors to the same shape (bottom and right).
    Assumes the input tensors are of shape (C, H, W) for color or (H, W) for grayscale.

    Parameters:
        image1 (torch.Tensor): First image tensor.
        image2 (torch.Tensor): Second image tensor.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Padded image tensors.
    """
    if image1 is None or image2 is None:
        raise ValueError("One or both images are not loaded properly.")

    h1, w1 = image1.shape[-2], image1.shape[-1]
    h2, w2 = image2.shape[-2], image2.shape[-1]

    target_height = max(h1, h2)
    target_width = max(w1, w2)

    pad_h1 = target_height - h1
    pad_w1 = target_width - w1
    pad_h2 = target_height - h2
    pad_w2 = target_width - w2

    padded_image1 = F.pad(image1, (0, pad_w1, 0, pad_h1), mode='constant', value=0)
    padded_image2 = F.pad(image2, (0, pad_w2, 0, pad_h2), mode='constant', value=0)

    return padded_image1, padded_image2


def pad_images_to_square_tensor(image1, image2):
    """
    Pads two input tensors to the same square shape (bottom and right).
    Assumes the input tensors are of shape (C, H, W) for color or (H, W) for grayscale.

    Parameters:
        image1 (torch.Tensor): First image tensor.
        image2 (torch.Tensor): Second image tensor.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Padded square image tensors.
    """
    if image1 is None or image2 is None:
        raise ValueError("One or both images are not loaded properly.")

    h1, w1 = image1.shape[-2], image1.shape[-1]
    h2, w2 = image2.shape[-2], image2.shape[-1]

    target_size = max(h1, w1, h2, w2)

    pad_h1 = target_size - h1
    pad_w1 = target_size - w1
    pad_h2 = target_size - h2
    pad_w2 = target_size - w2

    padded_image1 = F.pad(image1, (0, pad_w1, 0, pad_h1), mode='constant', value=0)
    padded_image2 = F.pad(image2, (0, pad_w2, 0, pad_h2), mode='constant', value=0)

    return padded_image1, padded_image2


############ Visualization Functions ############

def create_visuals_paper(image0, image1, m_kpts0_np, m_kpts1_np, inliers):
    """
    Creates a side-by-side visualization of two images with inlier keypoint matches.

    Parameters:
        image0 (torch.Tensor): First image tensor (C, H, W).
        image1 (torch.Tensor): Second image tensor (C, H, W).
        m_kpts0_np (np.ndarray): Keypoints in image0.
        m_kpts1_np (np.ndarray): Keypoints in image1.
        inliers (np.ndarray): Boolean mask of inliers.
    
    Returns:
        None
    """
    image0_np = image0.cpu().numpy().transpose(1, 2, 0)
    image1_np = image1.cpu().numpy().transpose(1, 2, 0)
    h1, w1 = image0_np.shape[:2]
    h2, w2 = image1_np.shape[:2]
    combined_img = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    combined_img[:h1, :w1, :] = (image0_np * 255).astype(np.uint8)
    combined_img[:h2, w1:w1 + w2, :] = (image1_np * 255).astype(np.uint8)

    inliers_mask = inliers.ravel().astype(bool)
    inlier_pts0 = m_kpts0_np[inliers_mask]
    inlier_pts1 = m_kpts1_np[inliers_mask]  # + np.array([w1, 0])

    axes = viz2d.plot_images([image0, image1])
    viz2d.plot_matches(inlier_pts0, inlier_pts1, color="lime", lw=0.2)
    plt.show()
