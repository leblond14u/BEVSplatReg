import numpy as np
import matplotlib.pyplot as plt
from skimage import io
import torch

def compute_fov(focal_length, dimension):
    return 2 * np.arctan(dimension / (2 * focal_length))

def compute_sampling_points(lidar_fov_horizontal, lidar_fov_vertical, lidar_horizontal_res, lidar_vertical_res):
    horizontal_angles = np.arange(-lidar_fov_horizontal / 2, lidar_fov_horizontal / 2, lidar_horizontal_res)
    vertical_angles = np.arange(-lidar_fov_vertical / 2, lidar_fov_vertical / 2, lidar_vertical_res)
    
    sampling_points = []
    for v_angle in vertical_angles:
        for h_angle in horizontal_angles:
            sampling_points.append((h_angle, v_angle))
    return sampling_points

def map_to_image(sampling_points, image_fov_horizontal, image_fov_vertical, image_width, image_height, c_x, c_y):
    mapped_points = []
    for h_angle, v_angle in sampling_points:
        x = (h_angle + image_fov_horizontal / 2) / image_fov_horizontal * image_width + c_x - image_width / 2
        y = (v_angle + image_fov_vertical / 2) / image_fov_vertical * image_height + c_y - image_height / 2
        
        if 0 <= x < image_width and 0 <= y < image_height:
            mapped_points.append((x, y))
    return mapped_points

def create_LiDAR_mask(image, device='cuda'):
    # LiDAR specifications - VLP64 specs
    lidar_fov_horizontal = np.deg2rad(360)   
    lidar_fov_vertical = np.deg2rad(40)  
    lidar_horizontal_res = np.deg2rad(0.2)  
    lidar_vertical_res = np.deg2rad(0.625)

    # Camera intrinsics for the image - ICL-NUIM intrinsics
    image_height, image_width = image.shape[1:3]  # Assuming image has shape (1, H, W)
    f_x = 525
    f_y = 525
    c_x = 319.5
    c_y = 239.5 
    image_fov_horizontal = compute_fov(f_x, image_width)
    image_fov_vertical = compute_fov(f_y, image_height)

    # Generate LiDAR sampling points
    sampling_points = compute_sampling_points(lidar_fov_horizontal, lidar_fov_vertical, lidar_horizontal_res, lidar_vertical_res)

    # Map LiDAR sampling points to image coordinate system
    mapped_points = map_to_image(sampling_points, image_fov_horizontal, image_fov_vertical, image_width, image_height, c_x, c_y)

    # Convert floating point coordinates to integer pixel indices
    sampled_x_int = torch.tensor([p[0] for p in mapped_points], dtype=torch.int64, device=device)
    sampled_y_int = torch.tensor([p[1] for p in mapped_points], dtype=torch.int64, device=device)

    # Clip the indices to be within valid range
    sampled_x_int = torch.clamp(sampled_x_int, 0, image_width - 1)
    sampled_y_int = torch.clamp(sampled_y_int, 0, image_height - 1)

    # Create a mask of the same size as the image, initialized to 0
    mask = torch.zeros((image_height, image_width), dtype=torch.float32, device=device)

    # Set the pixels touched by LiDAR points to 1
    mask[sampled_y_int, sampled_x_int] = 1

    # Expand dimensions to match the image tensor shape (1, H, W)
    mask = mask.unsqueeze(0)

    return mask