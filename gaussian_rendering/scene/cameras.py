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
from torch import nn
import numpy as np
from gaussian_rendering.utils.graphics_utils import getWorld2View2, getProjectionMatrix, getWorld2View2_torch
from sklearn.neighbors import NearestNeighbors

class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, uid, image=None, gt_alpha_mask=None,
                 image_name=None,  depth_image=None, depth_image_name=None,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda"
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id

        self.R = R
        self.T = T

        self.FoVx = FoVx
        self.FoVy = FoVy
        
        # self.image_name = image_name
        # self.depth_image_name = depth_image_name
        # self.depth_image = depth_image
        
        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        # self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
        self.image_width = 0
        self.image_height = 0

        # if self.depth_image is not None:

        #     self.original_depth_image = torch.div(self.depth_image,1000).to(self.data_device)
        #     self.depth_image_width = self.original_depth_image.shape[2]
        #     self.depth_image_height = self.original_depth_image.shape[1]

        # # print(self.original_image.shape)
        # # print(self.original_depth_image.shape)

        # if gt_alpha_mask is not None:
        #     self.original_image *= gt_alpha_mask.to(self.data_device)
        # else:
        #     self.original_image *= torch.ones((1, self.image_height, self.image_width), device=self.data_device)
        
        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale
        
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
    
    def get_full_proj_transform(self, orthographic=False):
      if not orthographic:
          return self.full_proj_transform
      else:
          tanfovx, tanfovy, projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy, orthographic=True)
          full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(projection_matrix.transpose(0,1).cuda().unsqueeze(0))).squeeze(0)
          return tanfovx, tanfovy, full_proj_transform
      
    
    def update_camera_pose(self, new_pose_c2w):
        self.zfar = 100.0
        self.znear = 0.01
        self.c2w_R = new_pose_c2w[:3, :3]
        self.c2w_T = new_pose_c2w[:3, 3]
        # self.pose = torch.linalg.inv(new_pose_c2w)

        self.R = self.c2w_R    # camera rotation matrix (w2c)
        self.T = -self.c2w_R.T @ new_pose_c2w[:3, 3]  # camera translation (w2c)

        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T, np.array([0,0,0]), 1.0)).transpose(0, 1).cuda()
        # Projection
        self.full_proj_transform = self.world_view_transform @ self.projection_matrix
        # Camera center
        self.camera_center = torch.linalg.inv(self.world_view_transform)[:3, 3]
        
        
    def update_camera_pose_torch(self, new_pose_c2w):
        self.zfar = 100.0
        self.znear = 0.01
        self.c2w_R = new_pose_c2w[:3, :3]
        self.c2w_T = new_pose_c2w[:3, 3]
        # self.pose = torch.linalg.inv(new_pose_c2w)

        self.R = self.c2w_R.T     # camera rotation matrix (w2c)
        self.T = -self.c2w_R.T @ new_pose_c2w[:3, 3]  # camera translation (w2c)

        
        # Compute world-to-view transformation and projection matrix
        translate = torch.zeros(3, device=self.R.device, dtype=self.R.dtype)
        scale = torch.tensor(1.0, device=self.R.device, dtype=self.R.dtype)

        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        # Keep it fully PyTorch; no torch.tensor wrapping!
        self.world_view_transform = getWorld2View2_torch(self.R, self.T, translate, scale).transpose(0, 1).to(self.R.device)
        # Projection
        self.full_proj_transform = self.world_view_transform @ self.projection_matrix
        # Camera center
        self.camera_center = torch.linalg.inv(self.world_view_transform)[:3, 3]

class CameraPipeline:
    convert_SHs_python = False
    compute_cov3D_python = False
    debug = False
    # antialiasing = False

class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height    
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]

class BEV_render_cam:
    def __init__(self, R, T, FoVx, FoVy, W, H, use_image_properties=False, scale_x=0.01, scale_y=0.01):
        # FIXME - The near and far params are the only params that influence the camera render height in orthographic BEV mode. So changing the pose height of the camera doesn't change anything.
        # TODO - change the height with znear/zfar in the compute_TUMRGBD_camera_pose method to change the height of the render.
        # it is doing so because I'm not fixing my camera params to get a constant scaling. 
        # TODO - code a method to get the scaling FIXED in the projection matrix and the params such as FOV, image size etc. automatically computed
        self.use_image_properties = use_image_properties
        self.scale_x, self.scale_y = scale_x, scale_y
        
        self.zfar = 100.0
        self.znear = 0.01
        
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=FoVx, fovY=FoVy, orthographic=False).transpose(0,1).cuda()
        
        self.image_width = W
        self.image_height = H
        self.FoVx = FoVx
        self.FoVy = FoVy
        
        self.R = R
        self.T = T
        self.c2w_R = None
        self.c2w_T = None
        
        if R is not None and T is not None:
            self.world_view_transform = torch.tensor(getWorld2View2(R, T, np.array([0,0,0]), 1.0)).transpose(0, 1).cuda()
            self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
            self.camera_center = self.world_view_transform.inverse()[3, :3]

    def get_full_proj_transform(self, orthographic=False):
        if not orthographic:
            return self.full_proj_transform
        elif orthographic and not self.use_image_properties:
            tanfovx, tanfovy, self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy, orthographic=True)
            self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.transpose(0,1).cuda().unsqueeze(0))).squeeze(0)
            # print(self.world_view_transform)
            # print(self.projection_matrix)
            # print(self.full_proj_transform)
            return tanfovx, tanfovy, self.full_proj_transform
        else:
            # print("OK -----")
            tanfovx, tanfovy, self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, 
                                                                           image_width=self.image_width, image_height=self.image_height, 
                                                                           scale_x=self.scale_x, scale_y=self.scale_y, 
                                                                           orthographic=True, use_image_properties=self.use_image_properties)
            self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.transpose(0,1).cuda().unsqueeze(0))).squeeze(0)
            # print(self.world_view_transform)
            # print(self.projection_matrix)
            # print(self.full_proj_transform)
            return tanfovx, tanfovy, self.full_proj_transform
      
    def compute_pose(self, gaussian_cloud_centroids):
        # FIXME - TODO - fix the method to work with KISS ICP poses 
        """
        Compute the camera pose based on the Gaussian cloud.

        Parameters:
            gaussian_cloud (torch.Tensor): Tensor containing Gaussian centers.

        Returns:
            torch.Tensor: Transformation matrix representing the camera pose.
        """
        gaussian_centers = gaussian_cloud_centroids  # Get the x, y, z coordinates
        centroid = torch.mean(gaussian_centers, dim=0)

        pose = torch.eye(4)  # Initialize a 4x4 identity matrix
        pose[:3, 3] = torch.tensor([centroid[0], centroid[1], centroid[2] + 100.0]) 
        R = torch.tensor([[1, 0, 0],
                          [0, 1, 0],
                          [0, 0, -1]])  # This makes the camera look down
        pose[:3, :3] = R  # Update the rotation part
        
        self.cam_pose_to_colmap_pose(pose.numpy())
        
    def compute_pose_kitti_virtual(self, path_center):
        """
        Compute the camera pose based on the Gaussian cloud, for Bird's-Eye View (BEV) rendering.
        
        Parameters:
            gaussian_cloud_centroids (torch.Tensor): Tensor containing Gaussian centers.

        Returns:
            torch.Tensor: Transformation matrix representing the camera pose.
        """

        # clean_downsampled_numpy_pcd = self.downsample_and_clean_point_cloud_numpy(gaussian_cloud_centroids, sample_fraction=0.01, num_neighbors=6, std_dev_multiplier=1.0)
        # gaussian_centroids = torch.tensor(clean_downsampled_numpy_pcd)  # Get the x, y, z coordinates
        
        # min_coords = torch.min(gaussian_centroids, dim=0).values
        # max_coords = torch.max(gaussian_centroids, dim=0).values
        
        pose = torch.eye(4)  # Initialize a 4x4 identity matrix
                
        # Calculate the center of the bounding box
        path_center = path_center * [1, 1, -1] # TODO - Why do I have to inverse the z coord ? Because I'm taking y = -z afterwards in the colmap rotation
        center = torch.from_numpy(path_center).float()
        pose[:3, 3] = center
        pose[1, 3] += 400 
        
        # Rotation for BEV: 90-degree rotation around X-axis to look down along Y-axis (COLMAP coordinate system).
        R_BEV = torch.tensor([[1,  0,  0],   # X-axis remains the same
                              [0,  0, -1],   # Z becomes Y
                              [0,  1,  0]])  # Y becomes -Z

        pose[:3, :3] = R_BEV  # Update the rotation part with BEV rotation
        
        pose = np.linalg.inv(pose.numpy())  # Convert to NumPy array
        self.R =  pose[:3, :3] # Rotation matrix for the camera
        self.T =  pose[:3,  3] # Translation vector for the camera
        
        # Compute world-to-view transformation and projection matrix
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T, np.array([0,0,0]), 1.0)).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        
        # Camera center is the translation part (inverse of the world view matrix)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        # print("camera_center",self.camera_center)
        
    
    def compute_pose_kitti_360(self, path_center):
        """
        Compute the camera pose based on the Gaussian cloud, for Bird's-Eye View (BEV) rendering.
        
        Parameters:
            gaussian_cloud_centroids (torch.Tensor): Tensor containing Gaussian centers.

        Returns:
            torch.Tensor: Transformation matrix representing the camera pose.
        """
        pose = torch.eye(4)  # Initialize a 4x4 identity matrix
        
        # clean_downsampled_numpy_pcd = self.downsample_and_clean_point_cloud_numpy(gaussian_cloud_centroids, sample_fraction=0.01, num_neighbors=6, std_dev_multiplier=1.0)
        # gaussian_centroids = torch.tensor(clean_downsampled_numpy_pcd)  # Get the x, y, z coordinates
        
        # min_coords = torch.min(gaussian_centroids, dim=0).values
        # max_coords = torch.max(gaussian_centroids, dim=0).values

        # Calculate the center of the bounding box
        pose[:3, 3] = torch.from_numpy(path_center).float()
        pose[2, 3] += 200
        # print(pose[:3, 3])
        # Rotation matrix to look down the Z-axis in COLMAP's coordinate system.
        R_BEV_z = torch.tensor([
            [1,  0,  0],
            [0,  1,  0],  
            [0,  0, -1]   
        ])     

        pose[:3, :3] = R_BEV_z  # Update the rotation part with BEV rotation

        pose = np.linalg.inv(pose.numpy())  # Convert to NumPy array
        self.R = pose[:3, :3]  # Rotation matrix for the camera
        self.T = pose[:3, 3]   # Translation vector for the camera
        
        
        # Compute world-to-view transformation and projection matrix
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T, np.array([0,0,0]), 1.0)).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        
        # Camera center is the translation part (inverse of the world view matrix)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
    
    def compute_pose_TUMRGBD(self, path_center):
        """
        Compute the camera pose based on the Gaussian cloud, for Bird's-Eye View (BEV) rendering.
        
        Parameters:
            gaussian_cloud_centroids (torch.Tensor): Tensor containing Gaussian centers.

        Returns:
            torch.Tensor: Transformation matrix representing the camera pose.
        """
        
        pose = torch.eye(4)  # Initialize a 4x4 identity matrix
        
        # clean_downsampled_numpy_pcd = self.downsample_and_clean_point_cloud_numpy(gaussian_cloud_centroids, sample_fraction=0.01, num_neighbors=6, std_dev_multiplier=1.0)
        # gaussian_centroids = torch.tensor(clean_downsampled_numpy_pcd)  # Get the x, y, z coordinates
        
        # min_coords = torch.min(gaussian_centroids, dim=0).values
        # max_coords = torch.max(gaussian_centroids, dim=0).values

        # Calculate the center of the bounding box
        # NOTE - TUM
        # for offices: added_height = 2 self.zfar = pose[2, 3]
        # for hangar : added_height = 7 self.zfar = pose[2, 3]
        # for hangar desks : added_height = 3
        # ScanNET 
        # added_height = 6
        
        added_height = 6
        pose[:3, 3] = torch.from_numpy(path_center).float()
        self.zfar = pose[2, 3]
        pose[2, 3] += added_height
        
        self.znear = 0.01
        
        # print(pose[:3, 3])
        # Rotation matrix to look down the Z-axis in COLMAP's coordinate system.
        R_BEV_z = torch.tensor([
            [1,  0,  0],
            [0,  1,  0],  
            [0,  0, -1]   
        ])     

        pose[:3, :3] = R_BEV_z  # Update the rotation part with BEV rotation
        
        self.c2w_R = R_BEV_z
        self.c2w_T = pose[:3, 3]
        
        pose = np.linalg.inv(pose.numpy())  # Convert to NumPy array
        self.R = pose[:3, :3]  # Rotation matrix for the camera
        self.T = pose[:3, 3]   # Translation vector for the camera
        
        
        # Compute world-to-view transformation and projection matrix
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T, np.array([0,0,0]), 1.0)).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        
        # Camera center is the translation part (inverse of the world view matrix)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
    
    def update_camera_pose(self, new_pose_c2w):
        self.zfar = new_pose_c2w[2, 3]
        self.znear = 0.01
        self.c2w_R = new_pose_c2w[:3, :3]
        self.c2w_T = new_pose_c2w[:3, 3]
        # print(" C2W T : ", self.c2w_T)
        pose = np.linalg.inv(new_pose_c2w)  # Convert to NumPy array
        self.R = pose[:3, :3].T  # Rotation matrix for the camera
        self.T = pose[:3, 3]   # Translation vector for the camera
        # print(" W2C T : ", self.T)
        # self.T = np.array([2.6327634, 2.2434254, 1.452714 ])
        
        # Compute world-to-view transformation and projection matrix
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T, np.array([0,0,0]), 1.0)).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        
        # Camera center is the translation part (inverse of the world view matrix)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        # print("world_view_transform",self.world_view_transform.inverse())
        # print("camera_center",self.camera_center)
        
    
    def cam_pose_to_colmap_pose(self, cam_pose):
        # FIXME - TODO - fix the method to work with KISS ICP poses 
        
        # NOTE - COLMAP coord system convertion and GS inversion 
        # Define the rotation matrix for -90° around the Y-axis
        R_y_neg_90 = np.array([
            [0, 0, -1],
            [0, 1, 0],
            [1, 0, 0]
        ])
        
        # Define the rotation matrix for 90° around the X-axis
        R_x_neg_90 = np.array([
            [1, 0, 0],
            [0, 0, 1],
            [0, -1, 0]
        ])
        
        # Apply the rotation matrices
        R_temp = R_y_neg_90 @ cam_pose[:3,:3]
        colmap_pose_R = R_x_neg_90 @ R_temp
         
        curr_pose_R = colmap_pose_R
        curr_pose_T = cam_pose[:3, 3]
        
        curr_pose_R = curr_pose_R.T
        curr_pose_T = -curr_pose_R.dot(curr_pose_T)
        
        # The camera are used transposed by the 3DGS process
        curr_pose_R = curr_pose_R.T
        
        self.R = curr_pose_R
        self.T = curr_pose_T
        
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T, np.array([0,0,0]), 1.0)).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        
    def downsample_and_clean_point_cloud_numpy(self, points, sample_fraction=0.01, num_neighbors=6, std_dev_multiplier=1.5):
        """
        Downsample the point cloud by randomly selecting a fraction of points from a PyTorch tensor.

        Parameters:
            points (torch.Tensor): The original point cloud points as a tensor.
            sample_fraction (float): Fraction of points to keep (0 < sample_fraction <= 1).

        Returns:
            torch.Tensor: Downsampled point cloud points.
        """
        # Randomly select indices to downsample
        num_points = points.shape[0]
        num_sampled_points = int(num_points * sample_fraction)
        sampled_indices = np.random.choice(num_points, num_sampled_points, replace=False)
        points = points[sampled_indices]
        
        # Clean the rest
        nbrs = NearestNeighbors(n_neighbors=num_neighbors + 1, algorithm='auto').fit(points)
        distances, _ = nbrs.kneighbors(points)

        # Compute the mean distance to the neighbors (excluding the point itself at distance[0])
        mean_distances = np.mean(distances[:, 1:], axis=1)
        global_mean = np.mean(mean_distances)
        global_std = np.std(mean_distances)
        
        # Define a threshold for outliers
        threshold = global_mean + std_dev_multiplier * global_std
        
        # Filter out points whose mean neighbor distance is greater than the threshold
        inlier_mask = mean_distances < threshold
        filtered_points = points[inlier_mask]
        
        return filtered_points
        
    
class BEVPipeline:
    convert_SHs_python = False
    compute_cov3D_python = False
    debug = False
        
        
        

