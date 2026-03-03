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

import sys
sys.path.append('/home/hleblond/Bureau/PhD/GLOBE')

import torch
import numpy as np
from gaussian_rendering.utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
import random
from gaussian_rendering.utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from gaussian_rendering.utils.sh_utils import RGB2SH, SH2RGB
from simple_knn._C import distCUDA2
from gaussian_rendering.utils.graphics_utils import BasicPointCloud
from gaussian_rendering.utils.general_utils import strip_symmetric, build_scaling_rotation


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()
        
        # Add semantic class ID to the gaussian model
        # self.class_id = torch.empty(0)
        # self.class_colors = {
        #     0: [[210, 0, 200], [152,251,152]],           # Terrain
        #     1: [[90, 200, 255], [70,130,180]],           # Sky
        #     2: [[0, 199, 0], [107,142, 35]],             # Tree
        #     3: [[90, 240, 0], ],                         # Vegetation
        #     4: [[140, 140, 140], [70, 70, 70]],          # Building
        #     5: [[100, 60, 100], [128, 64,128]],          # Road with multiple shades                          
        #     6: [[250, 100, 255], [180,165,180]],         # GuardRail
        #     7: [[255, 255, 0], [220,220,  0]],           # TrafficSign
        #     8: [[200, 200, 0], [250,170, 30]],           # TrafficLight
        #     9: [[255, 130, 0], [153,153,153]],           # Pole
        #     10: [[80, 80, 80]],                          # Misc
        #     11: [[160, 60, 60], [ 0,  0, 70]],           # Truck
        #     12: [[255, 127, 80], [ 0,  0,142]],          # Car
        #     13: [[0, 139, 139], [0,  0, 90]],            # Van
        #     14: [[0, 0, 0]],                             # Undefined
        # }

    
    # def extract_gaussians_by_class_id(self, class_id: int):
    #     """
    #     Extracts Gaussians with a specific class ID.

    #     Args:
    #         class_id (int): The class ID to filter the Gaussians.

    #     Returns:
    #         tuple: A tuple containing the filtered Gaussian parameters.
    #             This could include positions, features, scales, rotations, and opacities.
    #     """
    #     # Assuming self._class_ids holds the class IDs for each Gaussian
    #     if not hasattr(self, '_class_ids'):
    #         raise AttributeError("Class IDs not initialized. Please ensure class IDs are set in create_from_pcd.")
        
    #     # Create a mask for the specified class ID
    #     mask = (self._class_ids == class_id).squeeze()  # Ensure mask is 1D
        
    #     # Check if mask is 1D
    #     if mask.dim() != 1:
    #         raise ValueError(f"Mask must be 1D but got shape: {mask.shape}")

    #     # Extract the parameters of the Gaussians that match the class ID
    #     positions = self._xyz[mask]  # Assuming this holds the positions of the Gaussians
    #     features = self._features_dc[mask]  # Adjust based on your actual feature storage
    #     scales = self._scaling[mask]  # Adjust as needed
    #     rotations = self._rotation[mask]  # Adjust as needed
    #     opacities = self._opacity[mask]  # Adjust as needed

    #     return positions, features, scales, rotations, opacities
    
    def filter_GS_by_size(self):
        """
        Modifies the GS by suppressing the 5% of the biggest gaussians.
        First attempt to clear the big foggy gaussians out of the cloud.
        """
        magnitudes = torch.norm(self._scaling, dim=1)
        threshold = torch.quantile(magnitudes, 0.95)
        valid_points_mask = magnitudes < threshold
        return valid_points_mask
    
    def get_xyz_copy(self):
        """
        Returns a copy of the _xyz tensor as a NumPy array.

        Returns:
            numpy.ndarray: A copy of the _xyz tensor in NumPy format.
        """
        # Copy the _xyz tensor to ensure no in-place modifications
        xyz_copy = self._xyz.clone()  # Use clone to copy
        
        # Convert to CPU if the tensor is on GPU (since NumPy only supports CPU tensors)
        if xyz_copy.is_cuda:
            xyz_copy = xyz_copy.cpu()
        
        xyz_copy = xyz_copy.detach()
        
        return xyz_copy

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])
        
        # Initialize a tensor for class IDs
        class_ids = torch.zeros(fused_point_cloud.shape[0], dtype=torch.long, device='cuda')
        # Use the original colors from the point cloud
        original_colors = np.asarray(pcd.colors)
        # Assign class IDs based on the original point colors
        for class_id, colors in self.class_colors.items():
            for color in colors:
                # Convert the color to a NumPy array (normalized to [0, 1] range for comparison)
                color_array = np.array(color) / 255  # RGB format
                # Find points that are close to this color with a tolerance
                mask = np.all(np.isclose(original_colors, color_array, atol=1e-5), axis=-1)
                # Convert to a torch tensor mask
                mask_tensor = torch.tensor(mask, dtype=torch.bool, device='cuda')
                # Assign the class_id where the mask is True
                class_ids[mask_tensor] = class_id


        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000002)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        
        # Store class_ids as a parameter
        self._class_ids = nn.Parameter(class_ids.unsqueeze(1).float(), requires_grad=False)
        print("Shape of class IDs:", self._class_ids.shape)

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
        

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask 
        
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self._class_ids = self._class_ids[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_class_ids):
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        # Reshape new_class_ids to be 2D if necessary
        if new_class_ids.dim() == 1:
            new_class_ids = new_class_ids.unsqueeze(1)  # Convert to shape [N, 1]

        # Ensure self._class_ids and new_class_ids have the same number of dimensions
        self._class_ids = torch.cat((self._class_ids, new_class_ids), dim=0)  # Ensure the new_class_ids are a column vector

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                            torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        # Handle class IDs
        selected_class_ids = self._class_ids[selected_pts_mask].squeeze()  # Convert to 1D
        new_class_ids = selected_class_ids.repeat(N)  # Repeat for N new points

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_class_ids)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = selected_pts_mask & (torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent)
        # print(f"class id tensor shape : {self._class_ids.shape}")
        # print(f"xyz tensor shape : {self._xyz.shape}")
        # print(f"mask tensor shape : {selected_pts_mask.shape}")
        new_class_ids = self._class_ids[selected_pts_mask]  # Ensure it's 1D
        
        # Proceed to extract other tensors
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_class_ids)



    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
            
        # self.valid_size_mask = self.filter_GS_by_size()
        # print("Masks shapes :",prune_mask.shape, self.valid_size_mask.shape)
        # prune_mask = torch.logical_or(prune_mask, ~self.valid_size_mask)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def densify_from_pcd(self, new_pcd_path, R, T, device, zero_init = True, num_points_to_sample=1000):
        # FIXME - Two points to improve : 
        # 1 - Do we need to save a pcd first ? Using save_ply() or is there a more optimized solution ? 
        #   No, we can directly use the gaussians self._xyz, we only need to detatch the tensor from gpu and reatach it
        # 2 - What is the most optimized way of adding new pts ? 
        #   Just concatenating the new points to the _xyz attributes
        #   2.1 - What do we do with the other attributes ?
        #       We can either put random already existent values or put everything at 0
        #       We can select the option with the zero_init param

        def transform_point_cloud(point_cloud, translation_matrix, rotation_matrix):
            # Homogeneous transformation matrix
            transformation_matrix = np.eye(4)
            transformation_matrix[:3, :3] = rotation_matrix
            transformation_matrix[:3, 3] = translation_matrix

            # Convert to homogeneous coordinates
            homogeneous_coords = np.column_stack((point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2], np.ones(len(point_cloud))))

            # Apply transformation
            transformed_coords = np.dot(homogeneous_coords, transformation_matrix.T)

            # Update the point cloud with the transformed coordinates
            transformed_point_cloud = transformed_coords[:, :3]

            return transformed_point_cloud
        
        def create_sh_features(colors):
            
            fused_color = RGB2SH(torch.tensor(np.asarray(colors)).float().cuda())
            features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
            features[:, :3, 0 ] = fused_color
            features[:, 3:, 1:] = 0.0

            new_features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
            new_features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))

            return new_features_dc, new_features_rest
        
        plydata = PlyData.read(new_pcd_path)

        x = np.asarray(plydata.elements[0]["x"])
        y = np.asarray(plydata.elements[0]["y"])
        z = np.asarray(plydata.elements[0]["z"])
        r = np.asarray(plydata.elements[0]["red"])
        g = np.asarray(plydata.elements[0]["green"])
        b = np.asarray(plydata.elements[0]["blue"])
        
        total_points = len(x)
        random_indices = random.sample(range(total_points), num_points_to_sample)
        new_x = x[random_indices]
        new_y = y[random_indices]
        new_z = z[random_indices]
        new_r = r[random_indices]
        new_g = g[random_indices]
        new_b = b[random_indices]

        new_pcd = np.stack((new_x, new_y, new_z), axis=1)
        new_pcd_colors = np.stack((new_r, new_g, new_b), axis=1)
        new_features_dc, new_features_rest = create_sh_features(new_pcd_colors)

        new_pcd = transform_point_cloud(new_pcd, T, R)
        new_pcd = torch.tensor(new_pcd, dtype=torch.float32, device=device)
        
        num_points = len(new_pcd)
        print(f"nombre de points du nuage :{num_points}")

        # Init with zero tensors matching the length of points added
        if zero_init :
            #NOTE - feature_dc and rest have a [num_gaussians, 1, 3] and [num_gaussians, 15, 3] shapes compared to [num_gaussians, args] for the others
           
            # I replaced the zero tensors with based colors on the SH features 

            # feature_dc_dims = (num_points, self._features_dc.shape[1], self._features_dc.shape[2])
            # feature_rest_dims = (num_points, self._features_rest.shape[1], self._features_rest.shape[2])
            # print(feature_dc_dims)
            # print(feature_rest_dims)
            # zero_feature_dc = torch.zeros(feature_dc_dims, device=device)
            # zero_features_rest = torch.zeros(feature_rest_dims, device=device)
            #zero_opacity = torch.zeros((num_points, len(self._opacity[0])), device=device)

            # intialize with correct base color values 
            zero_feature_dc = new_features_dc
            zero_feature_rest = new_features_rest
            # initialize with rather opaque opacity as the points "should" be placed of the surfaces
            zero_opacity = torch.empty(num_points, len(self._opacity[0])).fill_(100).cuda(device=device)
            zero_scaling = torch.zeros((num_points, len(self._scaling[0])), device=device)
            zero_rotation = torch.zeros((num_points, len(self._rotation[0])), device=device)
            self.densification_postfix(new_pcd, zero_feature_dc, zero_feature_rest, zero_opacity, zero_scaling, zero_rotation)
       
        # Init with random already existant tensors matching the length of points added (NOT RECOMMANDED)
        else :
            existing_data_length = len(self._features_dc)
            random_indices = random.choices(range(existing_data_length), k=num_points)
            random_feature_dc = self._features_dc[random_indices]
            random_features_rest = self._features_rest[random_indices]
            random_opacity = self._opacity[random_indices]
            random_scaling = self._scaling[random_indices]
            random_rotation = self._rotation[random_indices]
            self.densification_postfix(new_pcd, random_feature_dc, random_features_rest, random_opacity, random_scaling, random_rotation)

        return 0

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1