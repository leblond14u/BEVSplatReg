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
import random
import json
from gaussian_rendering.utils.system_utils import searchForMaxIteration
from gaussian_rendering.scene.dataset_readers import sceneLoadTypeCallbacks
from gaussian_rendering.scene.gaussian_model import GaussianModel
from gaussian_rendering.arguments import ModelParams
from gaussian_rendering.utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from gaussian_rendering.scene.gaussian_model import BasicPointCloud
import numpy as np

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, depth_supervision, init_from_depth, ICLNUIM=False, load_iteration=None, shuffle=False, resolution_scales=[1.0]): 
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        if depth_supervision == False:
            print("Depth supervision set to False")
        else : 
            print("Depth supervision set to True")

       
        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval, depth_supervision=depth_supervision, init_from_depth=init_from_depth)
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval, depth_supervision=depth_supervision)
        else:
            print(args.source_path)
            assert False, "Could not recognize scene type!"
        

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        # if shuffle:
        #     random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
        #     random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]
        self.init_pointcloud = scene_info.point_cloud

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            # print(self.train_cameras[resolution_scale][0].original_depth_image)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
        else:     
            self.gaussians.create_from_pcd(self.init_pointcloud, self.cameras_extent)
    def get_gaussians_centroids(self):
        return self.gaussians._xyz
    
    def get_C2W_camera_path(self):
        path_list = []
        train_cams = list(self.train_cameras.values())

        for camera in train_cams[0]:
            transform_mat = np.eye(4, 4)
            transform_mat[:3, :3] = camera.R.T
            transform_mat[:3, 3] = - camera.R @ camera.T
            path_list.append(transform_mat)
        
        # Extract translation vectors (the last column of each 4x4 matrix, ignoring homogeneous coordinate)
        translations = np.array([transform[:3, 3] for transform in path_list])
        
        # Compute the mean of each coordinate (x, y, z)
        camera_path_center = np.mean(translations, axis=0)  # Returns a 3D vector [x, y, z]
        
        return path_list, camera_path_center
    
    def set_C2W_camera_path(self, c2w_list):
        """
        Update self.train_cameras with new extrinsics from a list of camera-to-world (C2W) matrices.
        
        :param c2w_list: list of (4,4) numpy arrays representing C2W matrices
        :return: None (updates cameras in-place)
        """
        train_cams = list(self.train_cameras.values())

        assert len(c2w_list) == len(train_cams[0]), \
            f"Expected {len(train_cams[0])} C2W matrices, got {len(c2w_list)}"

        for camera, c2w in zip(train_cams[0], c2w_list):
            R_c2w = c2w[:3, :3]
            t_c2w = c2w[:3, 3]

            # Convert C2W to world-to-camera
            R_w2c = R_c2w.T
            t_w2c = -R_w2c @ t_c2w

            camera.R = R_w2c
            camera.T = t_w2c
        
            
    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
    
    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
