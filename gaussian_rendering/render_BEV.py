#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
import torch
from gaussian_rendering.scene import Scene
from tqdm import tqdm
from os import makedirs
from gaussian_rendering.gaussian_renderer import render, render_w_pose
import torchvision
from gaussian_rendering.utils.general_utils import safe_state
from argparse import ArgumentParser
from gaussian_rendering.arguments import ModelParams, PipelineParams, get_combined_args, OptimizationParams
from gaussian_rendering.gaussian_renderer import GaussianModel
from sklearn.neighbors import NearestNeighbors
import torch.nn.functional as F
import contextlib

import cv2
from PIL import Image
import open3d as o3d

import numpy  as np
import matplotlib.pyplot as plt

from gaussian_rendering.scene.cameras import BEV_render_cam, BEVPipeline, CameraPipeline
import random
from scipy.optimize import minimize

import time
import copy
from gaussian_rendering.utils.loss_utils import *

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)  # Seed NumPy random operations
cv2.setRNGSeed(42)  # Seed OpenCV random operations

def visualize_camera_poses_and_point_with_pcd(
    extrinsic_1=None,
    extrinsic_2=None,
    extrinsic_3=None,
    extrinsic_4=None,
    point_position=None,
    point_position_2=None,
    pcd_points=None,
    camera_extrinsics=None
):
    """
    Visualizes coordinate axes, up to 4 individual camera poses, a list of additional cameras, 
    one or two points, and an optional point cloud using their extrinsic matrices.

    Args:
        extrinsic_1, ..., extrinsic_4 (np.ndarray): 4x4 extrinsic matrices for individual cameras.
        camera_extrinsics (List[np.ndarray]): List of 4x4 extrinsic matrices for additional cameras.
        point_position (np.ndarray): 3D position [x, y, z] of the first point.
        point_position_2 (np.ndarray): 3D position [x, y, z] of the second point.
        pcd_points (np.ndarray): Nx3 array of 3D point cloud coordinates.
    """
    # Create XYZ coordinate frame
    xyz_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)

    # Visualizer setup
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(xyz_frame)

    # Add first point
    if point_position is not None:
        point = o3d.geometry.TriangleMesh.create_sphere(radius=0.1)
        point.translate(point_position)
        point.paint_uniform_color([1, 0, 0])  # Red
        vis.add_geometry(point)

    # Add second point
    if point_position_2 is not None:
        point_2 = o3d.geometry.TriangleMesh.create_sphere(radius=0.1)
        point_2.translate(point_position_2)
        point_2.paint_uniform_color([0, 1, 0])  # Green
        vis.add_geometry(point_2)

    # Function to create and transform camera coordinate frame
    def create_camera_pose(extrinsic_matrix, size=0.5):
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
        frame.transform(extrinsic_matrix)
        return frame

    # Add up to four fixed camera poses
    for ext in [extrinsic_1, extrinsic_2, extrinsic_3, extrinsic_4]:
        if ext is not None:
            vis.add_geometry(create_camera_pose(ext))

    # Add list of camera poses
    if camera_extrinsics is not None:
        for ext in camera_extrinsics:
            vis.add_geometry(create_camera_pose(ext, size=0.1))

    # Add point cloud if provided
    if pcd_points is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pcd_points)
        vis.add_geometry(pcd)

    # Launch viewer
    vis.run()
    vis.destroy_window()

def compute_degree_noise_to_distance(degree_noise_gravity_vector, radius_sphere):
    distance = (degree_noise_gravity_vector * 2 * np.pi * radius_sphere)/360
    return distance
    

def compute_camera_pose_on_sphere(center, radius, azimuth_deg, elevation_deg, rotate_camera=False):
    """
    Computes a camera pose on a sphere given azimuth and elevation angles.
    
    Args:
    - center: (3,) array, the center of the sphere the camera is looking at.
    - radius: float, the radius of the sphere.
    - azimuth_deg: float, azimuth angle in degrees (rotation around the vertical axis).
    - elevation_deg: float, elevation angle in degrees (rotation up/down from the equator).

    Returns:
    - extrinsic_matrix: (4, 4) NumPy array representing the new camera pose.
    """
    # Convert degrees to radians
    azimuth = np.radians(azimuth_deg-90)
    elevation = np.radians(elevation_deg)

    # Compute new camera position (Spherical to Cartesian)
    x = center[0] + radius * np.cos(elevation) * np.cos(azimuth)
    y = center[1] + radius * np.cos(elevation) * np.sin(azimuth)
    z = center[2] + radius * np.sin(elevation)
    new_camera_pos = np.array([x, y, z])

    # Compute camera direction (flip the forward direction so it faces the center)
    forward = -(center - new_camera_pos)  # Reverse the direction to face the center
    forward /= np.linalg.norm(forward)  # Normalize the direction

    # Choose a reasonable "up" vector (assume world up is [0, 0, 1])
    world_up = np.array([0, 0, 1])
    
    # If forward is too close to world_up, choose another up vector
    if np.abs(np.dot(forward, world_up)) > 0.99:
        world_up = np.array([1, 0, 0])  # Change to a horizontal up vector

    # Compute right and adjusted up vectors using Gram-Schmidt orthogonalization
    right = np.cross(world_up, forward)
    right /= np.linalg.norm(right)

    up = np.cross(forward, right)
    up /= np.linalg.norm(up)

    # Construct the rotation matrix (Z-axis flipped to face the center)
    R = np.vstack([right, -up, -forward]).T  # Negative forward (camera points towards center)
    
    if rotate_camera:
        rot_z = np.array([[np.cos(azimuth), -np.sin(azimuth), 0],
                        [np.sin(azimuth),  np.cos(azimuth), 0],
                        [0,                 0,              1]])
        R = R @ rot_z
    
    # Build the 4x4 extrinsic matrix (rotation + translation)
    extrinsic_matrix = np.eye(4)
    extrinsic_matrix[:3, :3] = R
    extrinsic_matrix[:3, 3] = new_camera_pos

    return extrinsic_matrix


def shift_point_on_sphere(center, point, radius, distance):
    """
    Shifts a 3D point on the surface of a sphere by a given distance along the surface.
    
    Args:
    - center (np.array): (3,) array, center of the sphere.
    - point (np.array): (3,) array, point on the surface of the sphere.
    - radius (float): Radius of the sphere.
    - distance (float): Distance to move the point along the surface.

    Returns:
    - new_point (np.array): (3,) array, the new point after movement.
    """
    # Step 1: Compute the direction vector from the center to the point
    point = point[:3, 3]
    direction = point - center
    direction /= np.linalg.norm(direction)  # Normalize the direction vector
    
    # Step 2: Generate a random direction vector on the sphere surface
    random_vector = np.random.randn(3)  # Random 3D vector
    random_vector -= random_vector.dot(direction) * direction  # Make it orthogonal to the original direction
    random_vector /= np.linalg.norm(random_vector)  # Normalize the random direction vector
    
    # Step 3: Move the point along this random direction by a distance D
    moved_point = point + distance * random_vector
    
    # Step 4: Ensure the new point stays on the surface of the sphere
    moved_point = center + radius * (moved_point - center) / np.linalg.norm(moved_point - center)
    
    return moved_point





def downsample_points(points, percentage=1):
    """
    Downsamples the point cloud to keep only the given percentage of points.
    
    Args:
    - points: numpy array of shape (n_points, 3), representing the point cloud.
    - percentage: float between 0 and 100, representing the percentage of points to keep.
    
    Returns:
    - downsampled_points: numpy array of shape (n_downsampled_points, 3), the downsampled point cloud.
    """
    num_points = points.shape[0]
    num_downsampled_points = int(num_points * (percentage / 100))

    # Randomly sample the indices of the points to keep
    sampled_indices = np.random.choice(num_points, num_downsampled_points, replace=False)
    
    # Select the sampled points
    downsampled_points = points[sampled_indices]
    
    return downsampled_points

def clean_pcd(pcd, downsample_ratio=0.1, outlier_threshold=0.05, k_neighbors=20):
    """
    Clean a point cloud by filtering distant points, downsampling, removing outliers, and removing duplicate points.

    Parameters:
    - pcd: (N, 3) numpy array, the point cloud (each row is a point [x, y, z]).
    - downsample_ratio: float, the ratio of points to keep after downsampling (default 0.1, i.e., 10% of the points).
    - outlier_threshold: float, the distance threshold for identifying outliers (default 0.05).
    - k_neighbors: int, the number of neighbors for the outlier detection (default 20).

    Returns:
    - cleaned_pcd: (M, 3) numpy array, the cleaned point cloud.
    """

    # Step 1: Remove points further than 6 meters from camera_path_center
    # FIXME - uniquement pour TUM RGBD
    # FIXME - changer pour ScanNet ?
    # print(pcd.shape)
    pcd_center = np.median(pcd, axis=0)
    distances_to_center = np.linalg.norm(pcd - pcd_center, axis=1)
    # NOTE - take 6 meters for for ScanNet and 10 for t&t
    pcd_filtered = pcd[distances_to_center <= 10.0] 
    # print(pcd_filtered.shape)
    # Step 2: Remove duplicate points (if any)
    pcd_unique = np.unique(pcd_filtered, axis=0)

    # Step 3: Downsample the point cloud by randomly selecting a subset of points
    num_points = pcd_unique.shape[0]
    if num_points == 0:
        return np.empty((0, 3))  # Return an empty array if no points remain
    
    downsampled_points = pcd_unique[np.random.choice(num_points, int(downsample_ratio * num_points), replace=False)]
    # print(downsampled_points.shape)
    
    # Step 4: Remove outliers using k-nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=min(k_neighbors, len(downsampled_points)), algorithm='auto').fit(downsampled_points)
    distances, _ = nbrs.kneighbors(downsampled_points)
    mean_distances = np.mean(distances, axis=1)

    # Identify points that are within the threshold (not outliers)
    non_outliers = mean_distances < outlier_threshold
    cleaned_pcd = downsampled_points[non_outliers]

    return cleaned_pcd

def get_camera_center_placement(pcd):
    projected_points = np.asarray(pcd)[:, :2]  # Keep only X and Y coordinates
    return np.mean(projected_points, axis=0)

def update_camera_extrinsic(center, new_camera_center, old_extrinsic_matrix):
    """
    Updates the camera extrinsic matrix when moving the camera to a new position on the surface of the sphere,
    while keeping the camera pointing towards the center of the sphere but preserving the relative orientation.

    Args:
    - center (np.array): (3,) array, the center of the sphere.
    - radius (float): Radius of the sphere.
    - new_camera_center (np.array): (3,) array, the new camera position on the sphere surface.
    - old_extrinsic_matrix (np.array): (4, 4) old extrinsic matrix of the camera.

    Returns:
    - new_extrinsic_matrix (np.array): (4, 4) new extrinsic matrix after updating the position and orientation.
    """
    # Extract the old rotation matrix (first 3x3 part of the extrinsic matrix)
    old_rotation_matrix = old_extrinsic_matrix[:3, :3]

    # Compute the forward vector from the new camera position to the center of the sphere
    forward = (center - new_camera_center) / np.linalg.norm(center - new_camera_center)

    # Compute the right and up vectors from the old rotation matrix
    old_up = old_rotation_matrix[:, 1]

    # The forward vector should remain consistent in direction (pointing towards the center of the sphere)
    # Adjust the new forward vector to align with the same orientation as the old camera
    new_forward = forward

    # Adjust the right and up vectors based on the new forward direction
    new_right = np.cross(old_up, new_forward)
    new_right /= np.linalg.norm(new_right)
    new_up = np.cross(new_forward, new_right)
    new_up /= np.linalg.norm(new_up)

    # Construct the new rotation matrix
    new_rotation_matrix = np.vstack([new_right, new_up, new_forward]).T

    # Build the new extrinsic matrix with the updated position and orientation
    new_extrinsic_matrix = np.eye(4)
    new_extrinsic_matrix[:3, :3] = new_rotation_matrix
    new_extrinsic_matrix[:3, 3] = new_camera_center

    return new_extrinsic_matrix


def get_pcd_bbox(pcd):
    """
    Computes the axis-aligned bounding box (AABB) of the given point cloud in camera coordinates.

    Parameters:
    - pcd: (N, 3) or (N, 2) NumPy array representing point cloud in camera coordinates.

    Returns:
    - bbox: (4, 2) NumPy array containing the 2D bounding box corners in camera coordinates.
    - bbox_center: (2,) NumPy array representing the center of the bounding box.
    """
    projected_points = np.asarray(pcd)[:, :2]  # Keep only X and Y coordinates

    # Compute min and max bounds
    min_x, min_y = np.min(projected_points, axis=0)
    max_x, max_y = np.max(projected_points, axis=0)

    # Define bounding box corners (axis-aligned)
    bbox = np.array([
        [min_x, min_y],  # Bottom-left
        [max_x, min_y],  # Bottom-right
        [max_x, max_y],  # Top-right
        [min_x, max_y]   # Top-left
    ])

    # Compute bounding box center
    bbox_center = np.array([(min_x + max_x) / 2, (min_y + max_y) / 2])

    return bbox, bbox_center

def transform_bbox_with_rotation(world_bbox_2d, rotation_matrix, fixed_z=0):
    """
    Transforms a 2D bounding box from world coordinates to camera coordinates 
    using only the rotation matrix (ignoring translation).

    Parameters:
    - world_bbox_2d: (4,2) NumPy array of (X, Y) bounding box corners in world coordinates.
    - rotation_matrix: (3,3) Rotation matrix for world-to-camera transformation.
    - fixed_z: Fixed Z depth for the bounding box in world space.

    Returns:
    - new_bbox_2d: (4,2) NumPy array of aligned 2D bounding box corners in **camera coordinates**.
    - bbox_center_2d: (2,) NumPy array of the center (X, Y) of the bounding box in camera coordinates.
    """

    # Convert 2D bounding box to 3D world coordinates (assume fixed Z)
    world_bbox_3d = np.hstack((world_bbox_2d, np.full((4, 1), fixed_z)))  # Shape (4,3)

    # Apply only the rotation (skip translation)
    cam_bbox_3d = (rotation_matrix @ world_bbox_3d.T).T  # Shape (4,3)

    # Compute the new axis-aligned bounding box in camera coordinates
    min_x, min_y = np.min(cam_bbox_3d[:, :2], axis=0)
    max_x, max_y = np.max(cam_bbox_3d[:, :2], axis=0)

    # Define new bounding box corners
    new_bbox_2d = np.array([
        [min_x, min_y], 
        [max_x, min_y], 
        [max_x, max_y], 
        [min_x, max_y]
    ])  # Shape (4,2) in camera space
    
    # Compute the center of the bounding box in world coords
    bbox_center_cam = np.array([(min_x + max_x) / 2, (min_y + max_y) / 2])  # (X_center, Y_center)
    bbox_center_cam_3d = np.array([bbox_center_cam[0], bbox_center_cam[1], fixed_z])

        # Project the center back into world coordinates using the inverse rotation
    rotation_inv = np.linalg.inv(rotation_matrix)  # Compute inverse rotation
    bbox_center_world_3d = rotation_inv @ bbox_center_cam_3d  # Shape (3,)

    # Extract the (X, Y) components
    bbox_center_world = bbox_center_world_3d[:2]

    return new_bbox_2d, bbox_center_world  # Center is now in world coordinates

def scale_bbox(new_bbox_2d, scale_x, scale_y):
    """
    Scales the bounding box width and height by the given scaling factors.
    
    Parameters:
    - new_bbox_2d: (4, 2) NumPy array of bounding box corners in camera coordinates.
    - scale_x: Scaling factor for the width (X direction).
    - scale_y: Scaling factor for the height (Y direction).
    
    Returns:
    - scaled_width: The new scaled width.
    - scaled_height: The new scaled height.
    """
    # Compute the original width and height of the bounding box
    min_x, min_y = np.min(new_bbox_2d, axis=0)
    max_x, max_y = np.max(new_bbox_2d, axis=0)

    # Original width and height
    width = max_x - min_x
    height = max_y - min_y

    # Apply the scaling factors
    scaled_width = width / scale_x
    scaled_height = height / scale_y

    return scaled_width, scaled_height, width, height

def calculate_distance(point1, point2):
    """
    Calculate the Euclidean distance between two 3D points.
    
    Args:
    - point1 (np.array): (3,) array, the first 3D point.
    - point2 (np.array): (3,) array, the second 3D point.

    Returns:
    - distance (float): The Euclidean distance between the two points.
    """
    distance = np.linalg.norm(point2 - point1)
    return distance

def add_gravity_vector_noise_on_pose(gravity_vector_noise_degree, radius_sphere, camera_center, camera_pose_no_noise):
    distance_moved_on_sphere = compute_degree_noise_to_distance(gravity_vector_noise_degree, radius_sphere)
    translation_new = shift_point_on_sphere(camera_center, camera_pose_no_noise, radius_sphere, distance_moved_on_sphere)
    pose_with_noise = update_camera_extrinsic(camera_center, translation_new , camera_pose_no_noise)
    return pose_with_noise

def get_cameras_from_BEV_render_cam(BEV_camera_pose, camera_c2w_path_list, BEV_img, scale_m_per_px=0.005):
    """
    Transforms OpenCV-style camera poses (Z forward, Y down, X right)
    into the BEV camera coordinate frame, maps them to a BEV image
    (center-origin, scaled), and plots them.

    Args:
        BEV_camera_pose (np.ndarray): 4x4 camera-to-world pose of the BEV camera.
        camera_c2w_path_list (list of np.ndarray): list of 4x4 camera-to-world poses
            with transposed rotation matrices.
        BEV_img (np.ndarray): top-down BEV image (H x W).
        scale_m_per_px (float): meters per pixel.

    Returns:
        list of np.ndarray: camera poses in BEV camera's frame.
    """
    H, W = BEV_img.shape[:2]
    center_px = np.array([W / 2, H / 2])

    BEV_pose_inv = np.linalg.inv(BEV_camera_pose)
    camera_poses_in_BEV = []
    pixel_positions = []

    for pose in camera_c2w_path_list:
        # Transposed rotation fix
        R = pose[:3, :3].T
        T = pose[:3, 3:4]
        pose_fixed = np.vstack([np.hstack([R, T]), [0, 0, 0, 1]])

        # Transform to BEV camera frame
        pose_in_BEV = BEV_pose_inv @ pose_fixed
        camera_poses_in_BEV.append(pose_in_BEV)

        # OpenCV: X right, Z forward → project X-Z onto BEV image
        x_m = pose_in_BEV[0, 3]
        z_m = pose_in_BEV[2, 3]

        x_px = x_m / scale_m_per_px + center_px[0]
        y_px = -z_m / scale_m_per_px + center_px[1]  # image Y axis = -Z

        pixel_positions.append((x_px, y_px))

    # Plot
    plt.imshow(BEV_img, origin='upper')
    x_vals, y_vals = zip(*pixel_positions)
    plt.scatter(x_vals, y_vals, c='red', s=10, label='Camera positions')

    for pose, (x_px, y_px) in zip(camera_poses_in_BEV, pixel_positions):
        forward = pose[:3, 2]  # OpenCV forward = Z axis
        dx_px = forward[0] / scale_m_per_px
        dy_px = -forward[2] / scale_m_per_px  # map Z → Y and flip

        plt.arrow(x_px, y_px, dx_px * 0.3, dy_px * 0.3, head_width=5, color='blue')

    plt.title("Camera Poses in BEV Frame (OpenCV Axes)")
    plt.axis('equal')
    plt.legend()
    plt.show()

    return camera_poses_in_BEV
    
def complanarity_score(R: np.ndarray) -> float:
    """
    Compute complanarity score of camera pose rotation R.
    Score is high if X and Z axes are parallel to XY plane.
    
    Args:
        R (np.ndarray): 3x3 rotation matrix.
    
    Returns:
        float: score between 0 and 1.
    """
    n = np.array([0, 0, 1])  # normal to the XY plane

    x_axis = R[:, 0]
    z_axis = R[:, 2]

    x_z = abs(np.dot(x_axis, n))
    z_z = abs(np.dot(z_axis, n))

    score = 1 - (x_z + z_z) / 2
    return score

def plot_camera_poses_with_BEV_image(
    BEV_camera_pose,
    camera_c2w_path_list,
    BEV_image=None,
    resolution_m_per_pixel=0.005,
    arrow_scale=0.2,
    origin_axis_scale=0.5
):
    """
    Plot 2D (XY) projection of camera poses in the BEV camera's coordinate system, with optional BEV image background.

    Args:
        BEV_camera_pose (np.ndarray): 4x4 camera-to-world matrix for the BEV camera.
        camera_c2w_path_list (List[np.ndarray]): List of 4x4 camera-to-world matrices.
        BEV_image (np.ndarray): Optional BEV image (H x W x C or H x W).
        resolution_m_per_pixel (float): Meters per pixel in BEV image.
        arrow_scale (float): Scaling factor for the arrows representing each camera's axes.
        origin_axis_scale (float): Scale for the bold origin X/Y axes.
    """
    cam_in_BEV_frame_list = []

    assert BEV_camera_pose.shape == (4, 4)
    
    world_to_BEV = np.linalg.inv(BEV_camera_pose)
    
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.set_title("Camera poses in BEV frame (XY projection)")
    ax.set_xlabel("X (right)")
    ax.set_ylabel("Y (down)")
    ax.grid(True)

    # Overlay the BEV image (centered at origin)
    if BEV_image is not None:
        h, w = BEV_image.shape[:2]
        extent = [
            -w / 2 * resolution_m_per_pixel,
            w / 2 * resolution_m_per_pixel,
            -h / 2 * resolution_m_per_pixel,
            h / 2 * resolution_m_per_pixel
        ]
        ax.imshow(BEV_image, extent=extent, origin='lower')  # 'upper' to match Y-down

    # Draw BEV origin axes
    ax.arrow(0, 0, origin_axis_scale, 0, color='r', head_width=0.03, linewidth=2.0, label='BEV X (right)')
    ax.arrow(0, 0, 0, origin_axis_scale, color='g', head_width=0.03, linewidth=2.0, label='BEV Y (down)')
    ax.plot(0, 0, 'ks', markersize=6, label='BEV Origin')

    for i, cam_c2w in enumerate(camera_c2w_path_list):
        assert cam_c2w.shape == (4, 4)

        # Transform camera pose into BEV frame
        cam_in_BEV = world_to_BEV @ cam_c2w

        # Extract camera origin and axes
        origin = cam_in_BEV[:3, 3]
        R = cam_in_BEV[:3, :3]

        x_dir = R[:, 0]  # X right
        y_dir = R[:, 1]  # Y down
        z_dir = R[:, 2]  # Z forward
        
        # Save camera poses in BEV frame
        cam_in_BEV_frame_list.append(cam_in_BEV)
        
        
        # Plot origin
        ax.plot(origin[0], origin[1], 'o', color='magenta' if i == 0 else 'black')

        # Plot OpenCV axes
        ax.arrow(origin[0], origin[1], arrow_scale * x_dir[0], arrow_scale * x_dir[1], color='r', head_width=0.02)
        ax.arrow(origin[0], origin[1], arrow_scale * y_dir[0], arrow_scale * y_dir[1], color='g', head_width=0.02)
        ax.arrow(origin[0], origin[1], arrow_scale * z_dir[0], arrow_scale * z_dir[1], color='b', head_width=0.02)

    ax.invert_yaxis()  # Because Y is down in OpenCV
    ax.legend()
    plt.show()
    
    # compute coplanarity score to be able to select the best camera poses for delta z estimations
    scores = [complanarity_score(cam[:3, :3]) for cam in cam_in_BEV_frame_list] 
    
    return cam_in_BEV_frame_list, scores


def visualize_scenes_with_cameras(scenes, camera_poses, camera_size=0.1, max_points=200000):
    """
    Visualize Gaussian point clouds from multiple scenes and camera poses using Open3D.

    Args:
        scenes: list of Scene objects (each must have scene.gaussians._xyz as Nx3 torch tensor).
        camera_poses: list of 4x4 numpy arrays (camera-to-world matrices).
        camera_size: float, scale of the camera frustums.
        max_points: int, subsample point cloud if too large.
    """
    geometries = []

    # --- 1. Add point clouds from each scene ---
    colors = [
        [0.7, 0.7, 0.7],   # gray for scene 1
        [0.2, 0.5, 1.0],   # bluish for scene 2
        [0.5, 1.0, 0.2],   # greenish (if you add more scenes later)
        [1.0, 0.3, 0.3],   # reddish
    ]
    
    for i, scene in enumerate(scenes):
        xyz = scene.gaussians._xyz.detach().cpu().numpy()
        if xyz.shape[0] > max_points:
            idx = np.random.choice(xyz.shape[0], max_points, replace=False)
            xyz = xyz[idx]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        color = colors[i % len(colors)]
        pcd.paint_uniform_color(color)
        geometries.append(pcd)

    # --- 2. Camera poses ---
    for i, c2w in enumerate(camera_poses):
        cam_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=camera_size)
        cam_frame.transform(c2w)
        geometries.append(cam_frame)

        # Frustum
        frustum = create_camera_frustum(c2w, scale=camera_size*1.5)
        geometries.append(frustum)

    # --- 3. Visualize ---
    o3d.visualization.draw_geometries(geometries)


def create_camera_frustum(c2w, scale=0.1):
    """
    Create a simple pyramid frustum mesh for a camera pose.
    """
    pts = np.array([
        [0, 0, 0],  # origin
        [ scale,  scale, scale*2],
        [-scale,  scale, scale*2],
        [-scale, -scale, scale*2],
        [ scale, -scale, scale*2],
    ])
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
    pts_w = (c2w @ pts_h.T).T[:, :3]

    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],
        [1, 2], [2, 3], [3, 4], [4, 1]
    ]
    colors = [[0, 0, 0] for _ in lines]

    frustum = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts_w),
        lines=o3d.utility.Vector2iVector(lines),
    )
    frustum.colors = o3d.utility.Vector3dVector(colors)
    return frustum

def hat_omega_torch(omega):
    """
    Differentiable SO(3) hat operator.
    omega: [3] tensor, requires_grad=True
    returns: [3,3] tensor, differentiable w.r.t omega
    """
    x, y, z = omega[0], omega[1], omega[2]
    O = torch.stack([
        torch.stack([0*x, -z, y]),
        torch.stack([z, 0*x, -x]),
        torch.stack([-y, x, 0*x])
    ])
    return O

def se3_exp(xi):
    omega = xi[:3]
    v = xi[3:]

    theta = torch.norm(omega)          # this should track gradients
    Omega = hat_omega_torch(omega)     # use the differentiable hat_omega_torch above
    I = torch.eye(3, dtype=omega.dtype, device=omega.device)

    eps = 1e-8
    sin_t_over_t = torch.sin(theta) / (theta + eps)
    one_minus_cos_over_t2 = (1 - torch.cos(theta)) / (theta**2 + eps)
    theta_minus_sin_over_t3 = (theta - torch.sin(theta)) / (theta**3 + eps)

    R = I + sin_t_over_t*Omega + one_minus_cos_over_t2*(Omega@Omega)
    V = I + one_minus_cos_over_t2*Omega + theta_minus_sin_over_t3*(Omega@Omega)

    T = torch.eye(4, dtype=omega.dtype, device=omega.device)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    
    return T

def downsample_image(image: torch.Tensor, factor: float, mode='bilinear') -> torch.Tensor:
    """
    Differentiable downsampling of an image by a factor.
    Accepts 2D (H,W), 3D (C,H,W), or 4D (N,C,H,W) images.
    """
    if factor <= 0:
        raise ValueError("Factor must be positive")
    
    # Ensure input is 4D: (N, C, H, W)
    if image.ndim == 2:
        image = image.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    elif image.ndim == 3:
        image = image.unsqueeze(0)  # (1,C,H,W)
    elif image.ndim != 4:
        raise ValueError(f"Unsupported input dimensions: {image.shape}")

    B, C, H, W = image.shape
    new_H = max(1, int(H / factor))
    new_W = max(1, int(W / factor))

    downsampled = F.interpolate(image, size=(new_H, new_W), mode=mode, align_corners=False)

    # Return same shape as input
    if image.ndim == 2:
        downsampled = downsampled.squeeze(0).squeeze(0)
    elif image.ndim == 3:
        downsampled = downsampled.squeeze(0)

    return downsampled
        
def normalize_to_unit_range(x, eps=1e-8):
    min_val = x.min()
    max_val = x.max()
    return (x - min_val) / (max_val - min_val + eps)
        
        
def render_BEV_globe(GS_model_path : str, dataset_path : str, scale_X : float, scale_Y : float, rotation : int, noise : bool, noise_amount_degree : float, save_imgs : bool):

    parser = ArgumentParser(description="Testing script parameters")
    print(GS_model_path, dataset_path)
    dataset = ModelParams(parser, GS_model_path, dataset_path, sentinel=True)
    opt = OptimizationParams(parser)
    # pipeline = PipelineParams(parser)  # Uncomment if needed

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true", default=True)  # Ensure quiet has a default

    # Get merged args from CLI + config + overrides
    args = get_combined_args(parser, GS_model_path, dataset_path)

    print("rotation:", rotation)
    print("noise amount degree:", noise_amount_degree)

    if noise:
        print("add noise: True")
        print("noise amount in degrees:", noise_amount_degree)
    else:
        noise_amount_degree = 0
        print("add noise: False")
        print("noise amount in degrees: 0")

    # Safe RNG state init
    safe_state(args.quiet)

    dataset = dataset.extract(args)
    opt = opt.extract(args)
    iteration = args.iteration
    
    with torch.no_grad():
        start_init = time.time()
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, depth_supervision=opt.depth_supervision, init_from_depth=opt.init_from_depth)
        end_init = time.time() - start_init    
        with open("/home/hleblond/Bureau/PhD/GLOBE/pcd_treatment_time.txt", "a") as f:
            f.write(f"{end_init:.6f}\n")

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        
        pcd = np.array(scene.gaussians.get_xyz_copy())
        pcd = clean_pcd(pcd)
        
        # NOTE - scaling
        scale_x, scale_y = [scale_X, scale_Y]
        
        camera_path_center = np.median(pcd, axis=0)
        camera_placement_wrong_center = compute_camera_pose_on_sphere(camera_path_center, 6, rotation, 90, rotate_camera=True)
        pcd_bbox_global_coord_system, camera_center_world_coords = get_pcd_bbox(pcd)
        pcd_bbox_camera_coord, new_camera_center = transform_bbox_with_rotation(pcd_bbox_global_coord_system, camera_placement_wrong_center[:3, :3])
        new_camera_center = np.array([new_camera_center[0], new_camera_center[1], camera_path_center[2]]) # center in the global coordinate system
        W_pixel, H_pixel, W, H = scale_bbox(pcd_bbox_camera_coord, scale_x, scale_y)
    
        

        BEV_camera = BEV_render_cam(R=None, T=None, FoVx=5, FoVy=5,scale_x=scale_x, scale_y=scale_y, W=W_pixel, H=H_pixel, use_image_properties=True)
        camera_pose = compute_camera_pose_on_sphere(new_camera_center, 6, rotation, 90, rotate_camera=True)
        GT_camera_pose = camera_pose
        
        # NOTE - adds a gravity vector noise to the "perfect" camera extrinsics matrix
        if noise :
            camera_pose = add_gravity_vector_noise_on_pose(noise_amount_degree, 6, new_camera_center, camera_pose)
        
        if noise :
            BEV_camera.update_camera_pose(camera_pose)
        else :
            BEV_camera.update_camera_pose(camera_pose)
            
        render_pkg_BEV_orthographic= render(BEV_camera, gaussians, BEVPipeline(), background, orthographic=True)
        result_rgb, result_density, result_depth = render_pkg_BEV_orthographic["render"], render_pkg_BEV_orthographic["density"], render_pkg_BEV_orthographic["depth"]
        
        if save_imgs == False:
            result_rgb = result_rgb.clamp(0.0, 1.0)

            # Density: [1, H, W] -> [H, W], normalized
            if result_density.dim() == 3 and result_density.shape[0] == 1:
                result_density = result_density[0]
            result_density = normalize_to_unit_range(result_density)

            # Depth: [1, H, W] -> [H, W]
            if result_depth.dim() == 3 and result_depth.shape[0] == 1:
                result_depth = result_depth[0]
            return result_rgb, result_density, result_depth, GT_camera_pose, scene
        
        else : 
        
            depth_numpy = result_depth.squeeze().cpu().detach().numpy()
            depth_image = Image.fromarray(depth_numpy.astype(np.float32))
            
            result_rgb_numpy = result_rgb.cpu().detach().numpy()
            result_rgb_numpy = result_rgb_numpy.transpose(1, 2, 0)
            result_rgb_numpy = np.clip(result_rgb_numpy, 0, 1)  # RGB is already in [0, 1]

            result_density_numpy = result_density.cpu().detach().numpy()
            if result_density_numpy.ndim == 3 and result_density_numpy.shape[0] == 1:
                result_density_numpy = result_density_numpy[0]
            result_density_numpy = normalize_to_unit_range(result_density_numpy)  # Normalize density
            
            # Saving the render data :
            os.makedirs(dataset.model_path+"/renders_V2/", exist_ok=True)
            
            if not noise :
                depth_save_path = dataset.model_path +"/renders_V2/BEV_image_ortho_V2_depth_argmax.tiff"
                depth_image.save(depth_save_path)
                
                plt.imsave(dataset.model_path +"/renders_V2/BEV_image_ortho_density_V2.png", result_density_numpy, cmap='gray')
                plt.imsave(dataset.model_path +"/renders_V2/BEV_image_ortho_V2.png", result_rgb_numpy)
                
                np.save(dataset.model_path +"/renders_V2/camera_center_pose_and_rot_no_noise.npy", np.hstack((camera_center_world_coords, rotation)))
                np.save(dataset.model_path +"/renders_V2/camera_extrinsic_real.npy", camera_pose)
                np.save(dataset.model_path + "/renders_V2/mean_camera_pose_GT.npy", new_camera_center)
            
            return result_rgb_numpy, result_density_numpy, result_depth, GT_camera_pose, scene
    
    
def render_BEV_globe_test_noise_pitch_roll(GS_model_path : str, dataset_path : str, scale_X : float, scale_Y : float, rotation : int, noise : bool, noise_amount_degree : float, roll : float, pitch : float):
    
    # First, create the parser
    # start_parsing = time.time()
    parser = ArgumentParser(description="Testing script parameters")
    print(GS_model_path, dataset_path)
    dataset = ModelParams(parser, GS_model_path, dataset_path, sentinel=True)
    opt = OptimizationParams(parser)
    # pipeline = PipelineParams(parser)  # Uncomment if needed

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true", default=True)  # Ensure quiet has a default

    # Get merged args from CLI + config + overrides
    args = get_combined_args(parser, GS_model_path, dataset_path)
    # end_parsing = time.time() - start_parsing
    # with open("/home/hleblond/Bureau/PhD/GLOBE/pcd_treatment_time.txt", "a") as f:
    #     f.write(f"{end_parsing:.6f}\n")
    # 0.0005 s ~

    print("rotation:", rotation)
    print("noise amount degree:", noise_amount_degree)

    if noise:
        print("add noise: True")
        print("noise amount in degrees:", noise_amount_degree)
    else:
        noise_amount_degree = 0
        print("add noise: False")
        print("noise amount in degrees: 0")

    # Safe RNG state init
    # safe_state(args.quiet)

    dataset = dataset.extract(args)
    opt = opt.extract(args)
    iteration = args.iteration
    
    with torch.no_grad():
        start_init = time.time()
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, depth_supervision=opt.depth_supervision, init_from_depth=opt.init_from_depth)
        end_init = time.time() - start_init    
        with open("/home/hleblond/Bureau/PhD/GLOBE/pcd_treatment_time.txt", "a") as f:
            f.write(f"{end_init:.6f}\n")

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        
        pcd = np.array(scene.gaussians.get_xyz_copy())
        pcd = clean_pcd(pcd)

        # NOTE - LE scale est ici !
        scale_x, scale_y = [scale_X, scale_Y]
        
        # TODO - add a rotation here (but it cannot be exactly the same rot as before i need to provide the rotation from the render_BEV_batch script)
        # start_pcd_treatment = time.time()
        camera_path_center = np.median(pcd, axis=0)
        camera_placement_wrong_center = compute_camera_pose_on_sphere(camera_path_center, 6, rotation, 90, rotate_camera=True)
        pcd_bbox_global_coord_system, camera_center_world_coords = get_pcd_bbox(pcd)
        pcd_bbox_camera_coord, new_camera_center = transform_bbox_with_rotation(pcd_bbox_global_coord_system, camera_placement_wrong_center[:3, :3])
        new_camera_center = np.array([new_camera_center[0], new_camera_center[1], camera_path_center[2]]) # center in the global coordinate system
        W_pixel, H_pixel, W, H = scale_bbox(pcd_bbox_camera_coord, scale_x, scale_y)
        print(W_pixel, H_pixel, W, H)

        BEV_camera = BEV_render_cam(R=None, T=None, FoVx=5, FoVy=5,scale_x=scale_x, scale_y=scale_y, W=W_pixel, H=H_pixel, use_image_properties=True)
        camera_pose = compute_camera_pose_on_sphere(new_camera_center, 6, rotation, 90, rotate_camera=True)
        GT_camera_pose = camera_pose
        # NOTE - adds a gravity vector noise to the "perfect" camera extrinsics matrix
        if noise :
            def rotation_matrix(axis, angle_deg):
                """ Rodrigues' rotation formula for rotation around arbitrary axis. """
                angle_rad = np.radians(angle_deg)
                axis = axis / np.linalg.norm(axis)
                K = np.array([[0, -axis[2], axis[1]],
                            [axis[2], 0, -axis[0]],
                            [-axis[1], axis[0], 0]])
                return np.eye(3) + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * (K @ K)

            def add_pitch_roll_on_sphere(camera_pose, center, radius, pitch_deg=0.0, roll_deg=0.0):
                """
                Apply pitch/roll perturbations to a BEV camera pose, 
                moving its position on the sphere surface and keeping it looking at the center.

                Args:
                    camera_pose (np.ndarray): (4,4) extrinsic matrix of the camera
                    center (np.ndarray): (3,) center of the sphere
                    radius (float): sphere radius
                    pitch_deg (float): pitch rotation in degrees (around right axis)
                    roll_deg (float): roll rotation in degrees (around forward axis)

                Returns:
                    new_pose (np.ndarray): (4,4) updated camera pose
                """
                # Extract current camera position
                cam_pos = camera_pose[:3, 3]

                # Compute forward axis (look-at direction)
                forward = center - cam_pos
                forward /= np.linalg.norm(forward)

                # Build basis (right, up, forward)
                world_up = np.array([0, 0, 1], dtype=np.float32)  # fallback reference
                right = np.cross(forward, world_up)
                if np.linalg.norm(right) < 1e-6:  # handle degenerate case
                    right = np.array([1, 0, 0], dtype=np.float32)
                right /= np.linalg.norm(right)
                up = np.cross(right, forward)
                up /= np.linalg.norm(up)

                # --- Apply pitch (around right axis) ---
                R_pitch = rotation_matrix(right, pitch_deg)
                cam_pos = center - (R_pitch @ forward) * radius

                # Recompute forward after pitch
                forward = center - cam_pos
                forward /= np.linalg.norm(forward)
                
                # Right (x)
                world_down = np.array([0, -1, 0], dtype=np.float32)  # Y-down
                right = -np.cross(forward, world_down)
                right /= np.linalg.norm(right)

                # Down (y)
                down = np.cross(forward, right)
                down /= np.linalg.norm(down)

                # --- Apply roll (around forward axis) ---
                # R_roll = rotation_matrix(forward, roll_deg)
                # up = R_roll @ up
                # right = np.cross(forward, up)
                # right /= np.linalg.norm(right)
                # up = np.cross(right, forward)

                # --- Build new rotation matrix ---
                R_new = np.stack([right, down, forward], axis=1)
                
                # --- Fix mirroring if needed ---
                if np.linalg.det(R_new) < 0:
                    R_new[:, 0] *= -1  # flip right axis

                # --- Rebuild extrinsic ---
                new_pose = np.eye(4)
                new_pose[:3, :3] = R_new
                new_pose[:3, 3] = cam_pos

                return new_pose
            
            camera_pose = add_pitch_roll_on_sphere(
                camera_pose,
                center=new_camera_center,
                radius=6.0,
                pitch_deg=pitch,
                roll_deg=roll)
        
        if noise :
            BEV_camera.update_camera_pose(camera_pose)
        else :
            BEV_camera.update_camera_pose(camera_pose)
            
        render_pkg_BEV_orthographic= render(BEV_camera, gaussians, BEVPipeline(), background, orthographic=True)
        result_rgb, result_depth = render_pkg_BEV_orthographic["render"], render_pkg_BEV_orthographic["depth"]

        depth_numpy = result_depth.squeeze().cpu().detach().numpy()
        depth_image = Image.fromarray(depth_numpy.astype(np.float32))
        
        result_numpy = result_rgb.cpu().detach().numpy()
        result_numpy = result_numpy.transpose(1, 2, 0)
        print("result_numpy: ", np.max(result_numpy))

        density = False
        if result_numpy.dtype == np.float32 or result_numpy.dtype == np.float64:
            if density:
                result_numpy = normalize_to_unit_range(result_numpy) # for density forward / mapclosure only
            else:
                result_numpy = np.clip(result_numpy, 0, 1)
        
        # Saving the render data :
        os.makedirs(dataset.model_path+"/renders_noise/", exist_ok=True)
        if noise :
            depth_save_path = dataset.model_path +"/renders_noise/BEV_image_ortho_V2_depth_argmax.tiff"
            depth_image.save(depth_save_path)
            if density:
                plt.imsave(dataset.model_path +"/renders_noise/BEV_image_ortho_density_V2.png", result_numpy)
            else:
                plt.imsave(dataset.model_path +"/renders_noise/BEV_image_ortho_V2.png", result_numpy)
            np.save(dataset.model_path +"/renders_noise/camera_center_pose_and_rot_no_noise.npy", np.hstack((camera_center_world_coords, rotation)))
            np.save(dataset.model_path +"/renders_noise/camera_extrinsic_real.npy", camera_pose)
            np.save(dataset.model_path + "/renders_noise/mean_camera_pose_GT.npy", new_camera_center)
        
        # visualize_camera_poses_and_point_with_pcd(camera_pose, camera_pose, point_position_2=new_camera_center, pcd_points=pcd)
        
        return result_numpy, depth_numpy, GT_camera_pose, scene