import sys
sys.path.append('/home/hleblond/Bureau/PhD/GLOBE')

from submodules.LightGlue.lightglue import LightGlue, SuperPoint, DISK
from submodules.LightGlue.lightglue.utils import load_image, rbd, numpy_image_to_torch
from submodules.LightGlue.lightglue import viz2d


from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import cv2 as cv2
from PIL import Image
import matplotlib.pyplot as plt
import os
import open3d as o3d
from scipy.spatial import cKDTree, ConvexHull
from scipy.ndimage import gaussian_filter
from matplotlib.path import Path
import random
from plyfile import PlyData

from gaussian_matcher.utils import *

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)  # Seed NumPy random operations
cv2.setRNGSeed(42)  # Seed OpenCV random operations

def compute_z_height_from_depth(output_0, output_1, affine_estimation):
    """
    Computes mean Z height (depth offset) between two depth maps in the overlapping region
    defined by a convex hull over aligned keypoints.

    Parameters:
        output_0 (str): Path to depth map 0.
        output_1 (str): Path to depth map 1.
        keypoints_0 (np.ndarray): Nx2 array of (x, y) keypoints from image 0.
        keypoints_1 (np.ndarray): Nx2 array of (x, y) keypoints from image 1.
        affine_estimation (np.ndarray): 2x3 or 3x3 affine transform from image 1 to image 0.

    Returns:
        float: Mean Z offset (depth_0 - depth_1 aligned) in the convex overlap region.
    """
    import numpy as np
    import cv2
    import matplotlib.pyplot as plt

    # 1 - Load the depth maps (keep float32)
    depth_0 = load_depth_image(output_0)
    depth_1 = load_depth_image(output_1)
    depth_0[~np.isfinite(depth_0)] = 0
    depth_1[~np.isfinite(depth_1)] = 0
    

    if depth_0 is None or depth_1 is None:
        raise ValueError("Could not load one of the depth images. Check file paths.")

    # 2 - Pad images to same square size
    depth_0_padded, depth_1_padded = pad_images_to_square_numpy(depth_0, depth_1)

    # 3 - Compute masks (non-zero depth)
    mask_0 = (depth_0_padded.astype(np.uint8) > 0).astype(np.uint8) * 255
    mask_1 = (depth_1_padded.astype(np.uint8) > 0).astype(np.uint8) * 255

    # 4 - Warp depth and mask of image 1
    h, w = depth_0_padded.shape[:2]
    warped_depth_1 = cv2.warpAffine(depth_1_padded, affine_estimation, (w, h), flags=cv2.INTER_LINEAR)
    warped_mask_1 = cv2.warpAffine(mask_1, affine_estimation, (w, h), flags=cv2.INTER_NEAREST)

    # 5 - Compute overlap mask
    overlap_mask = cv2.bitwise_and(mask_0, warped_mask_1)
    valid_overlap_mask = (depth_0_padded > 0) & (warped_depth_1 > 0) & (overlap_mask > 0)
    
    depth_overlapped_0 = depth_0_padded[valid_overlap_mask]
    depth_overlapped_1 = warped_depth_1[valid_overlap_mask]

    # 6 - Visualization prep
    depth0_vis = cv2.normalize(depth_0_padded.astype(np.uint8), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    warped_vis = cv2.normalize(warped_depth_1.astype(np.uint8), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    color0 = cv2.applyColorMap(depth0_vis, cv2.COLORMAP_JET)
    color1 = cv2.applyColorMap(warped_vis, cv2.COLORMAP_JET)

    # Blend images
    overlap_img = cv2.addWeighted(color0, 0.5, color1, 0.5, 0)

    # 7 - Show visualization
    # plt.figure(figsize=(12, 6))

    # # Overlap visualization
    # plt.subplot(1, 2, 1)
    # plt.title("Overlapping Depth Images (Affine-aligned, Padded)")
    # plt.imshow(cv2.cvtColor(overlap_img, cv2.COLOR_BGR2RGB))
    # plt.axis('off')

    # # Overlap mask
    # plt.subplot(1, 2, 2)
    # plt.title("Overlap Mask (Non-zero Intersection)")
    # plt.imshow(overlap_mask, cmap='gray')
    # plt.axis('off')

    # plt.tight_layout()
    # plt.show()

    delta_z = depth_overlapped_0 - depth_overlapped_1
    median_z = np.median(delta_z)
    # print("median z: ", median_z)
    # print("mean z: ", mean_z)
    
    # # 7 - Show histogram of delta Z values
    # plt.figure(figsize=(8, 4))
    # plt.hist(delta_z, bins=10000, color='blue', alpha=0.7)
    
    # # Plot vertical lines for mean and median
    # plt.axvline(mean_z, color='red', linestyle='dashed', linewidth=1.5, label=f'Mean: {mean_z:.2f}')
    # plt.axvline(median_z, color='green', linestyle='dashed', linewidth=1.5, label=f'Median: {median_z:.2f}')
    
    # # Add legend and labels
    # plt.title("Histogram of Depth Differences (Z0 - Z1 aligned)")
    # plt.xlabel("Delta Z (meters)")
    # plt.ylabel("Pixel Count")
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()
    
    return median_z