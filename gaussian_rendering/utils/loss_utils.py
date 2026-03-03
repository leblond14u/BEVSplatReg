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

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
import numpy as np

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def mean_squared_error(depth_true, depth_pred):
    return F.mse_loss(depth_true, depth_pred)

def mean_absolute_error(depth_true, depth_pred):
    return F.l1_loss(depth_true, depth_pred)

def huber_loss(depth_true, depth_pred, delta=1.0):
    return F.smooth_l1_loss(depth_true, depth_pred, delta)

def berhu_loss(y_true, y_pred, c=0.2):
    absolute_diff = np.abs(y_true - y_pred)
    delta = c * np.max(absolute_diff)
    # Compute the BerHu loss element-wise
    loss = np.where(absolute_diff <= delta, absolute_diff, (absolute_diff**2 + delta**2) / (2 * delta))
    # Calculate the mean loss
    mean_loss = np.mean(loss)
    return mean_loss

from scipy.ndimage import sobel
def sobel_edge_loss(y_true, y_pred):
    # Compute Sobel edges for both true and predicted images
    edges_true = sobel(y_true)
    edges_pred = sobel(y_pred)
    # Compute the absolute difference between Sobel edges
    abs_diff = np.abs(edges_true - edges_pred)
    # Calculate the mean loss
    mean_loss = np.mean(abs_diff)
    return mean_loss

def berhu_loss(y_true, y_pred, delta=0.2):
    # Calculate absolute differences
    abs_diff = torch.abs(y_true - y_pred)
    # Calculate delta
    delta_tensor = torch.tensor(delta, device=y_true.device, dtype=y_true.dtype)
    # Define mask for small errors
    mask_small = abs_diff <= delta_tensor
    # Huber loss for small errors
    huber_small = 0.5 * (abs_diff[mask_small] ** 2)
    # Huber loss for large errors
    huber_large = delta_tensor * (abs_diff[~mask_small] - 0.5 * delta_tensor)
    # Combine small and large errors
    berhu_loss = torch.cat((huber_small, huber_large))
    # Calculate mean loss
    mean_loss = torch.mean(berhu_loss)
    return mean_loss

def inverse_depth_loss(depth_true, depth_pred):
    epsilon = 1e-6  # Small constant to avoid division by zero
    return F.mse_loss(1.0 / (depth_true + epsilon), 1.0 / (depth_pred + epsilon))

def log_cosh_loss(depth_true, depth_pred):
    error = depth_true - depth_pred
    return torch.mean(torch.log(torch.cosh(error)))