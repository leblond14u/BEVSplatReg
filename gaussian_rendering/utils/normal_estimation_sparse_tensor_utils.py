import torch

def gradient_v2(depth):
    # Convert depth to float and add batch and channel dimensions
    device = depth.device
    depth = depth.unsqueeze(0).unsqueeze(0)  # Shape: [1, 1, H, W]

    # Define kernels (2x2 kernels)
    kernely = torch.tensor([[-1, 0], [1, 0]], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)  # Shape: [1, 1, 2, 2]
    kernelx = torch.tensor([[-1, 1], [0, 0]], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)  # Shape: [1, 1, 2, 2]

    # Calculate padding to maintain the same output size
    padding = (1, 1)  # (left, right, top, bottom)

    # Perform convolutions with padding to keep the dimensions
    edges_x = torch.nn.functional.conv2d(depth, kernelx, padding=padding).squeeze()  # Shape: [H, W]
    edges_y = torch.nn.functional.conv2d(depth, kernely, padding=padding).squeeze()  # Shape: [H, W]

    def crop_tensor(tensor, target_h, target_w):
        # Define the target size
        target_height = target_h
        target_width = target_w

        # Crop the tensor
        start_y = (tensor.size(0) - target_height) // 2
        start_x = (tensor.size(1) - target_width) // 2

        cropped_tensor = tensor[start_y:start_y + target_height, start_x:start_x + target_width]

        # print(cropped_tensor.shape)  # Should print torch.Size([64, 313]) or torch.Size([target_height, target_width]) depending on the dataset and lidar sim
        return cropped_tensor
    edges_x = crop_tensor(edges_x, depth.shape[2], depth.shape[3])
    edges_y = crop_tensor(edges_y, depth.shape[2], depth.shape[3])

    return edges_y, edges_x

def get_surface_normal_by_depth(depth, K=None):
    """
    depth: (h, w) of float, the unit of depth is meter
    K: (3, 3) of float, the depth camera's intrinsic
    """
    device = depth.device
    K = torch.tensor([[1, 0], [0, 1]], dtype=torch.float32, device=device) if K is None else K
    fx, fy = K[0][0], K[1][1]

    dz_dv, dz_du = gradient_v2(depth)  # u, v mean the pixel coordinate in the image
    
    du_dx = fx / depth  # x is xyz of camera coordinate
    dv_dy = fy / depth

    dz_dx = dz_du * du_dx
    dz_dy = dz_dv * dv_dy

    normal_cross = torch.stack((-dz_dx, -dz_dy, torch.ones_like(depth)), dim=2)
    normal_unit = normal_cross / torch.norm(normal_cross, dim=2, keepdim=True)
    normal_unit[~torch.isfinite(normal_unit).all(2)] = torch.tensor([-1, -1, -1], dtype=torch.float32, device=device)
    
    return normal_unit

def estimate_normals_sparse(dense_sparse_depth, lidar_mask):
    # Convert the input to a tensor
    device = dense_sparse_depth.device
    masked_image = dense_sparse_depth.squeeze(0)
    image_height, image_width = masked_image.shape

    # Define camera intrinsic parameters
    scale_x = 313 / 640
    scale_y = 64 / 392
    f_x_lidar = 525 * scale_x
    f_y_lidar = 525 * scale_y
    c_x_lidar = 319.5 * scale_x
    c_y_lidar = 239.5 * scale_y
    K = torch.tensor([[f_x_lidar, 0, c_x_lidar], [0, f_y_lidar, c_y_lidar], [0, 0, 1]], dtype=torch.float32, device=device)

    # Create mask for non-zero depth values
    # print("lidar mask shape :", lidar_mask.shape)
    # print("mask image shape :", masked_image.shape)
    non_zero_mask = lidar_mask.squeeze(0)
    non_zero_rows = torch.any(non_zero_mask, dim=1)
    non_zero_cols = torch.any(non_zero_mask, dim=0)
    filtered_image = masked_image[non_zero_rows, :]
    filtered_image = filtered_image[:, non_zero_cols]

    depth = filtered_image
    # print(filtered_image.shape)
    
    # Get surface normals
    normals = get_surface_normal_by_depth(depth, K)

    # Visualize normals
    vis_normal = lambda normal: ((normal + 1) / 2 * 255).byte().flip(-1)
    normals_visualized = vis_normal(normals)

    # Create a tensor of zeros with the original shape
    reconstructed_image = torch.zeros((image_height, image_width, 3), dtype=torch.float32, device=device)

    # Find indices of non-zero rows and columns
    row_indices = torch.nonzero(non_zero_rows).squeeze()
    col_indices = torch.nonzero(non_zero_cols).squeeze()

    # Create a meshgrid for indexing
    row_grid, col_grid = torch.meshgrid(row_indices, col_indices, indexing='ij')

    # Ensure indices are in the right format for indexing
    row_grid = row_grid.long()
    col_grid = col_grid.long()

    # Convert normals_visualized to float32 for compatibility
    normals_visualized = normals_visualized.to(dtype=torch.float32)

    # Index into the reconstructed image
    reconstructed_image[row_grid, col_grid] = normals_visualized

    return normals_visualized, reconstructed_image