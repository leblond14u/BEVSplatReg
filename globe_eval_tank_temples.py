import os
import contextlib
import sys

import random  # For random.seed
import torch  # For torch.manual_seed
import numpy as np  # For np.random.seed
import cv2  # For cv2.setRNGSeed

from scipy.spatial.transform import Rotation as R
from argparse import Namespace

from gaussian_matcher.globe_matching_Rz_Txy import compute_Rz_Txy_transform_from_tensors
from gaussian_matcher.globe_matching_Tz import compute_z_height_from_depth
from gaussian_rendering.render_BEV import render_BEV_globe
from utils import *

import time

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)
cv2.setRNGSeed(42)

# CONSTANTS 
SCALE = 0.005
SCALE_X_BEV, SCALE_Y_BEV = SCALE, SCALE

EVAL = True # Set to True to test the code with the ground truth data
scenes = ["Barn", "Caterpillar", "Courthouse", "Family", "Francis", "Horse", "Ignatius", "Lighthouse", "Palace", "Playground", "Temple", "Train", "Truck"]

if __name__=="__main__":
    for overlap in [20]: # , 40, 60
        print(f"---- Start of evaluation on the ovelap {overlap} ----")
        DATASET_PATH = f"/home/hleblond/Bureau/DATASET_DATA/DATASETS_DATA/tank_and_temples/Z_aligned/GS_processed/{overlap}_percent/"

        RTE_list = []  # List to store Relative Translation Errors for each pair
        RRE_list = []  # List to store rotations for each pair
        time_list = []  # List to store elapsed times for each pair
        memory_list= []
        
        for i in range(len(scenes)): # replace with len(GS_METADATA_A) to process all pairs
            dataset_path_A = DATASET_PATH+ scenes[i] + "/scene_A"
            dataset_path_B = DATASET_PATH+ scenes[i] + "/scene_B_transformed"
            gs_A = f"/home/hleblond/Bureau/PhD/GLOBE_final/input_data/{overlap}_percent/{scenes[i]}_A"
            gs_B = f"/home/hleblond/Bureau/PhD/GLOBE_final/input_data/{overlap}_percent/{scenes[i]}_B"

            # 1 - create the BEV renderings for both scenes
            start = time.time()
        
            with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f):
                render_rgb_BEV_A, render_density_BEV_A, render_depth_BEV_A, BEV_camera_pose_A, scene_A = render_BEV_globe(gs_A, dataset_path_A, SCALE_X_BEV, SCALE_Y_BEV, rotation=0, noise=False, noise_amount_degree=0, save_imgs=False) # here make a loop on the GS outputs ?
                render_rgb_BEV_B, render_density_BEV_B, render_depth_BEV_B, BEV_camera_pose_B, scene_B = render_BEV_globe(gs_B, dataset_path_B, SCALE_X_BEV, SCALE_Y_BEV, rotation=0, noise=False, noise_amount_degree=0, save_imgs=False) # Also maybe get the random rotation for the second image before ?
          
            # 2 - Estimate Rz | Tx,y from the renders
            Rz, Txy, nb_inliers, M = compute_Rz_Txy_transform_from_tensors(render_rgb_BEV_A, render_rgb_BEV_B, rendered_density_A=render_density_BEV_A, rendered_density_B=render_density_BEV_B, show_res=False, pixel_res=SCALE)
          
            # 3 - Estimate Tz from the depth renders and the estimated Rz, Txy
            Tz = compute_z_height_from_depth(gs_A, gs_B, M)
            Txyz = np.array([Txy[0], Txy[1], Tz])  # Combine the translations into a single vector

            elapsed_time = time.time() - start
            time_list.append(elapsed_time)
            
            max_memory = torch.cuda.max_memory_allocated()  # in bytes
            memory_list.append(max_memory / 1024**2)
            print(f"Max GPU memory used: {max_memory / 1024**2:.2f} MB")
            torch.cuda.reset_peak_memory_stats()
            
            if EVAL : 
                # GT_Transform = load_GT_matrix_from_cfg_file(gs_B + "/cfg_args")
                GT_Transform = load_GT_matrix_from_dataset_path(dataset_path_B)  # Load the GT transformation matrix
                GT_rotation = rotation_matrix_to_euler_degrees(GT_Transform[:3, :3], order='zyx')[0]  # Assuming GT_Transform is a 4x4 matrix
                GT_translation = GT_Transform[:3, 3]
            
                original_pose_B = np.linalg.inv(GT_Transform) @ BEV_camera_pose_B  # Get the ground truth translation for camera B
                
                GT_translation_A_to_B = (np.linalg.inv(BEV_camera_pose_A) @ original_pose_B)[:3, 3] # A to B GT translation
                
                T_A_to_B_est = np.eye(4)
                T_A_to_B_est[:3, 3] = Txyz
                print(scenes[i])
               
                B_estimated_pose = np.eye(4)
                B_estimated_pose[:3, 3] = (BEV_camera_pose_A @ T_A_to_B_est)[:3, 3] # get the estimated pose of the camera B
                B_estimated_pose[:3, :3] = R.from_euler('z', Rz, degrees=True).as_matrix()  # Apply the estimated rotation and correcting the Z pointing downward
                B_estimated_pose = fix_estimated_pose(B_estimated_pose)  # Fix the estimated pose
              
                T_estimated =  BEV_camera_pose_B @ np.linalg.inv(B_estimated_pose) 
                T_translation_est = T_estimated[:3, 3]
             
                RTE = np.linalg.norm(T_translation_est - GT_translation)/ np.linalg.norm(GT_translation)
                
                R_actual = R.from_euler('z', GT_rotation, degrees=True)
                R_est = R.from_euler('z', Rz, degrees=True)
                R_err = R_actual.inv() * R_est
                axis_angle = R_err.as_rotvec()  # Axis-angle representation (in radians)
                RRE = np.abs(axis_angle * 180 / np.pi)[2]  # Convert to degrees
                
                RTE_list.append(RTE)
                RRE_list.append(RRE)
                print(RTE, RRE)

        print("time:", np.mean(time_list))
        print("Mean memory footprint :", np.mean(memory_list))
        success_ratio, outlier_indices, mean_rot_success, median_rot_success, mean_trans_success, median_trans_success = compute_success_and_robust_metrics(RRE_list, RTE_list)
        print("\n")
        print("Error rotation : ", RRE_list)
        print("Error translation : ", RTE_list)
        print("Mean error rot : ", mean_rot_success)
        print("Mean error trans : ", mean_trans_success)
        print("Success ratio : ", success_ratio)

                                
                

            
        
        
        
