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

    
def compute_Rz_Txy_transform(output1, output2, show_res=False, pixel_res=0.005, rgb_only=False, noise=0):
    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    matcher = LightGlue(features='superpoint').eval().to(device)

    # Load RGB images
    img_path_a, img_path_b = get_BEV_img_from_GS_output_name(output1, output2, noise=noise)
    image0 = load_image(img_path_a)
    image1 = load_image(img_path_b)

    _, center0 = add_center_marker(image0)
    _, center1 = add_center_marker(image1)

    image0, image1 = pad_images_to_square_tensor(image0, image1)

    # --- Match RGB ---
    feats0_rgb = extractor.extract(image0.to(device))
    feats1_rgb = extractor.extract(image1.to(device))
    matches_rgb = matcher({"image0": feats0_rgb, "image1": feats1_rgb})
    feats0_rgb, feats1_rgb, matches_rgb = [rbd(x) for x in [feats0_rgb, feats1_rgb, matches_rgb]]


    def get_matched_kpts(feats0, feats1, matches):
        kpts0, kpts1, m = feats0["keypoints"], feats1["keypoints"], matches["matches"]
        valid = (m[..., 0] != -1) & (m[..., 1] != -1)
        m_kpts0 = kpts0[m[valid, 0]]
        m_kpts1 = kpts1[m[valid, 1]]
        return m_kpts0, m_kpts1

    m_kpts0_rgb, m_kpts1_rgb = get_matched_kpts(feats0_rgb, feats1_rgb, matches_rgb)

    if rgb_only:
        m_kpts0 = m_kpts0_rgb
        m_kpts1 = m_kpts1_rgb
    else:
        # Load density images
        img_density_path_a, img_density_path_b = get_BEV_density_img_from_GS_output_name(output1, output2, noise=noise)
        density0 = load_image(img_density_path_a)
        density1 = load_image(img_density_path_b)

        # Match density
        feats0_density = extractor.extract(density0.to(device))
        feats1_density = extractor.extract(density1.to(device))
        matches_density = matcher({"image0": feats0_density, "image1": feats1_density})
        feats0_density, feats1_density, matches_density = [rbd(x) for x in [feats0_density, feats1_density, matches_density]]
        
        m_kpts0_density, m_kpts1_density = get_matched_kpts(feats0_density, feats1_density, matches_density)

        # Merge matched keypoints
        m_kpts0 = torch.cat([m_kpts0_rgb, m_kpts0_density], dim=0)
        m_kpts1 = torch.cat([m_kpts1_rgb, m_kpts1_density], dim=0)

    # Convert to numpy
    m_kpts0_np = m_kpts0.cpu().numpy()
    m_kpts1_np = m_kpts1.cpu().numpy()

    if m_kpts0_np.shape[0] == 0 or m_kpts1_np.shape[0] == 0:
        raise ValueError("No matched keypoints found.")

    if show_res:
        # Visualization for matches
        axes = viz2d.plot_images([image0, image1])
        viz2d.plot_matches(m_kpts0, m_kpts1, color="lime", lw=0.2)
        viz2d.add_text(0, f'SP+LG : Stop after {matches_rgb["stop"]} layers')

        # Prune visualization
        kpc0, kpc1 = viz2d.cm_prune(matches_rgb["prune0"]), viz2d.cm_prune(matches_rgb["prune1"])
        viz2d.plot_images([image0, image1])
        viz2d.plot_keypoints([m_kpts0, m_kpts1], colors=[kpc0, kpc1], ps=6)
        plt.show()
        
    m_kpts0_np = m_kpts0.cpu().numpy() if isinstance(m_kpts0, torch.Tensor) else m_kpts0
    m_kpts1_np = m_kpts1.cpu().numpy() if isinstance(m_kpts1, torch.Tensor) else m_kpts1

    
    # Estimate the affine transformation with RANSAC
    M_0_1, inliers = cv2.estimateAffinePartial2D(m_kpts0_np, m_kpts1_np, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M_0_1 is None:
        identity_affine = np.array([[1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0]], dtype=np.float32)
        return 10, np.array([10,10]), 0, identity_affine
    
    M = cv2.invertAffineTransform(M_0_1)
    
    image1_center_homogeneous = np.array([center1[0], center1[1], 1])
    image1_center_in_image_0 = M @ image1_center_homogeneous
    T_estimated = (image1_center_in_image_0 - center0) * pixel_res
    scale_x, scale_y = extract_scaling_from_2x3_affine(M)
    rotation = M[:, :2]/scale_x
    rotation_angle = np.arccos(rotation[0, 0])
    R_est = np.rad2deg(rotation_angle)

    nb_inliers_matcher, nb_inlier_ransac_aff =  len(inliers), sum(inliers)

    if show_res:
        _, height, width = image1.shape

        # Convert PyTorch tensors to NumPy arrays (if needed)
        image0_np = image0.cpu().numpy().transpose(1, 2, 0)  # Convert to (H, W, C) format
        image1_np = image1.cpu().numpy().transpose(1, 2, 0)  # Convert to (H, W, C) format
        
        # image0_np_padded, image1_np_padded = pad_image_to_match(image0_np, image1_np)
        
        # M_image, _ = cv2.estimateAffinePartial2D(m_kpts0_np, m_kpts1_np, method=cv2.RANSAC, ransacReprojThreshold=3)
        # M_inv_image = cv2.invertAffineTransform(M)
        # M_inv_image[:,2] /= 0.005
        
        # create_visuals_paper(image0, image1, m_kpts0_np, m_kpts1_np, inliers)
    
        aligned_image1 = cv2.warpAffine(image1_np, M, (width, height))

        # Plot the aligned image and the target image side-by-side
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title("Target image")
        plt.imshow(image0_np)
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.title("Aligned Image1")
        plt.imshow(aligned_image1)
        plt.axis("off")
        plt.show()

        # Parameters
        alpha = 0.4  # Set alpha for opacity (0 = fully image1, 1 = fully aligned_image0)

        # Ensure both images are in (H, W, C) format and same size
        # If not, resize `aligned_image0` to match `image1_np`
        
        aligned_image1_resized = cv2.resize(aligned_image1, (image0_np.shape[1], image0_np.shape[0]))

        # Blend the images with opacity
        blended_image = cv2.addWeighted(aligned_image1_resized, 1, image0_np, 1 - alpha, 0)

        # # Display the blended result
        viz2d.plot_images([blended_image])
        plt.show()
        
    return R_est, T_estimated, nb_inliers_matcher, M

def compute_Rz_Txy_transform_from_tensors(
    rendered_rgb_A,
    rendered_rgb_B,
    rendered_density_A=None,
    rendered_density_B=None,
    show_res=False,
    pixel_res=0.005,
    rgb_only=False,
    noise=0,
):
    torch.set_grad_enabled(False)
    device = rendered_rgb_A.device

    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    matcher = LightGlue(features="superpoint").eval().to(device)

    # --- Ensure correct shapes ---
    def normalize_image_tensor(img):
        # Expect [C, H, W]
        if img.dim() != 3:
            raise ValueError("Image tensor must be [C, H, W]")
        return img.float().clamp(0, 1)

    image0 = normalize_image_tensor(rendered_rgb_A)
    image1 = normalize_image_tensor(rendered_rgb_B)

    _, center0 = add_center_marker(image0)
    _, center1 = add_center_marker(image1)

    image0, image1 = pad_images_to_square_tensor(image0, image1)

    # --- Match RGB ---
    feats0_rgb = extractor.extract(image0)
    feats1_rgb = extractor.extract(image1)
    matches_rgb = matcher({"image0": feats0_rgb, "image1": feats1_rgb})
    feats0_rgb, feats1_rgb, matches_rgb = [rbd(x) for x in (feats0_rgb, feats1_rgb, matches_rgb)]

    def get_matched_kpts(feats0, feats1, matches):
        kpts0, kpts1, m = feats0["keypoints"], feats1["keypoints"], matches["matches"]
        valid = (m[..., 0] != -1) & (m[..., 1] != -1)
        return kpts0[m[valid, 0]], kpts1[m[valid, 1]]

    m_kpts0_rgb, m_kpts1_rgb = get_matched_kpts(feats0_rgb, feats1_rgb, matches_rgb)

    if rgb_only or rendered_density_A is None or rendered_density_B is None:
        m_kpts0 = m_kpts0_rgb
        m_kpts1 = m_kpts1_rgb
    else:
        # --- Prepare density images ---
        def prep_density(d):
            if d.dim() == 3 and d.shape[0] == 1:
                d = d[0]
            if d.dim() != 2:
                raise ValueError("Density must be [H, W] or [1, H, W]")
            d = d.unsqueeze(0).repeat(3, 1, 1)  # fake RGB
            return d.float().clamp(0, 1)

        density0 = prep_density(rendered_density_A)
        density1 = prep_density(rendered_density_B)

        density0, density1 = pad_images_to_square_tensor(density0, density1)

        feats0_d = extractor.extract(density0.to(device))
        feats1_d = extractor.extract(density1.to(device))
        matches_d = matcher({"image0": feats0_d, "image1": feats1_d})
        feats0_d, feats1_d, matches_d = [rbd(x) for x in (feats0_d, feats1_d, matches_d)]

        m_kpts0_d, m_kpts1_d = get_matched_kpts(feats0_d, feats1_d, matches_d)

        m_kpts0 = torch.cat([m_kpts0_rgb, m_kpts0_d], dim=0)
        m_kpts1 = torch.cat([m_kpts1_rgb, m_kpts1_d], dim=0)

    if m_kpts0.numel() == 0:
        raise ValueError("No matched keypoints found.")

    m_kpts0_np = m_kpts0.cpu().numpy()
    m_kpts1_np = m_kpts1.cpu().numpy()

    # --- Estimate affine ---
    M_0_1, inliers = cv2.estimateAffinePartial2D(
        m_kpts0_np,
        m_kpts1_np,
        method=cv2.RANSAC,
        ransacReprojThreshold=3,
    )

    if M_0_1 is None:
        identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        return 10, np.array([10, 10]), 0, identity

    M = cv2.invertAffineTransform(M_0_1)

    image1_center_h = np.array([center1[0], center1[1], 1.0])
    image1_center_in_0 = M @ image1_center_h
    T_estimated = (image1_center_in_0 - center0) * pixel_res

    scale_x, scale_y = extract_scaling_from_2x3_affine(M)
    R = M[:, :2] / scale_x
    R_est = np.rad2deg(np.arccos(np.clip(R[0, 0], -1.0, 1.0)))

    nb_inliers = int(inliers.sum()) if inliers is not None else 0

    if show_res:
        image0_np = image0.cpu().numpy().transpose(1, 2, 0)
        image1_np = image1.cpu().numpy().transpose(1, 2, 0)
        h, w = image0_np.shape[:2]

        aligned_image1 = cv2.warpAffine(image1_np, M, (w, h))

        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title("Target (A)")
        plt.imshow(image0_np)
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.title("Aligned B")
        plt.imshow(aligned_image1)
        plt.axis("off")
        plt.show()

    return R_est, T_estimated, nb_inliers, M



def compute_Rz_Txy_transform_MapClosure_ORB(output1, output2, show_res=False, pixel_res=0.005):
    # Load images
    img_path_a, img_path_b = get_BEV_density_img_from_GS_output_name(output1, output2)
    image0 = load_image(img_path_a)  # Assuming this returns numpy image HWC, uint8 or float in [0..1]
    image1 = load_image(img_path_b)

    # If images are tensors or float images, convert to uint8 BGR for ORB
    def prepare_image_for_orb(image):
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()
            if image.ndim == 3 and image.shape[0] in (1, 3):  # CHW format
                image = np.transpose(image, (1, 2, 0))  # to HWC
            if image.shape[2] == 1:
                image = image[:, :, 0]  # Squeeze channel
            image = (image * 255).clip(0, 255).astype(np.uint8)
        elif isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                image = (image * 255).clip(0, 255).astype(np.uint8)
        else:
            raise ValueError("Unsupported image type for ORB")

        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        return image

    img0_gray = prepare_image_for_orb(image0)
    img1_gray = prepare_image_for_orb(image1)

    # Add center markers (optional, depends if you use centers later)
    _, center0 = add_center_marker(image0)
    _, center1 = add_center_marker(image1)

    # Pad images to square if necessary (keep your existing function)
    image0, image1 = pad_images_to_square_tensor(image0, image1)
    img0_gray = prepare_image_for_orb(image0)
    img1_gray = prepare_image_for_orb(image1)

    # Initialize ORB detector
    orb = cv2.ORB_create(nfeatures=2048)

    # Detect keypoints and descriptors
    kpts0, des0 = orb.detectAndCompute(img0_gray, None)
    kpts1, des1 = orb.detectAndCompute(img1_gray, None)

    if des0 is None or des1 is None or len(kpts0) == 0 or len(kpts1) == 0:
        raise ValueError("No keypoints/descriptors found in one or both images.")

    # Match descriptors using BFMatcher with Hamming distance (ORB uses binary descriptors)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des0, des1)

    if len(matches) == 0:
        raise ValueError("No matches found between images.")

    # Sort matches by distance (best matches first)
    matches = sorted(matches, key=lambda x: x.distance)

    # Extract matched keypoints coordinates
    m_kpts0 = np.array([kpts0[m.queryIdx].pt for m in matches], dtype=np.float32)
    m_kpts1 = np.array([kpts1[m.trainIdx].pt for m in matches], dtype=np.float32)

    # Estimate affine transformation with RANSAC
    M_0_1, inliers = cv2.estimateAffinePartial2D(m_kpts0, m_kpts1, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M_0_1 is None:
        identity_affine = np.array([[1.0, 0.0, 0.0],
                                    [0.0, 1.0, 0.0]], dtype=np.float32)
        return 10, np.array([10, 10]), 0, identity_affine

    M = cv2.invertAffineTransform(M_0_1)

    image1_center_homogeneous = np.array([center1[0], center1[1], 1])
    image1_center_in_image_0 = M @ image1_center_homogeneous
    T_estimated = (image1_center_in_image_0 - center0) * pixel_res

    scale_x, scale_y = extract_scaling_from_2x3_affine(M)
    rotation = M[:, :2] / scale_x
    rotation_angle = np.arccos(rotation[0, 0])
    R_est = np.rad2deg(rotation_angle)

    nb_inliers_matcher = len(matches)
    nb_inlier_ransac_aff = sum(inliers) if inliers is not None else 0

    if show_res:
        height, width = img0_gray.shape[:2]

        # Warp image1 to image0 coordinate frame using estimated transform
        aligned_image1 = cv2.warpAffine(image1, M, (width, height))

        # Plot the aligned image and the target image side-by-side
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title("Target image")
        plt.imshow(image0)
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.title("Aligned Image1")
        plt.imshow(aligned_image1)
        plt.axis("off")
        plt.show()

        # Blend the images with some opacity
        alpha = 0.4
        aligned_image1_resized = cv2.resize(aligned_image1, (image0.shape[1], image0.shape[0]))
        blended_image = cv2.addWeighted(aligned_image1_resized, 1, image0, 1 - alpha, 0)

        plt.figure()
        plt.title("Blended image")
        plt.imshow(blended_image)
        plt.axis("off")
        plt.show()

    return R_est, T_estimated, nb_inliers_matcher, M


def extract_scaling_from_2x3_affine(matrix):
    """
    Extracts the scaling factors (sx, sy) from a 2x3 affine transformation matrix.

    Parameters:
    - matrix: (numpy array) 2x3 affine transformation matrix.

    Returns:
    - (sx, sy): Scaling factors along X and Y.
    """
    matrix = np.array(matrix)  # Ensure it's a NumPy array

    if matrix.shape != (2, 3):
        raise ValueError("Expected a 2x3 affine transformation matrix.")

    # Compute scaling factors as the Euclidean norm of the first two columns
    sx = np.linalg.norm(matrix[:, 0])  # Norm of first column
    sy = np.linalg.norm(matrix[:, 1])  # Norm of second column

    return sx, sy



