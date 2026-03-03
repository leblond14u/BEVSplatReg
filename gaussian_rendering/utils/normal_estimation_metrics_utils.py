import cv2
import numpy as np
import cv2
from PIL import Image
import torch

## custom gradient in normals
def gradient_v2(depth):
    depth[depth == 0] = np.nan
    depth[depth == 0] = np.nan

    kernely = np.array([[-1,0],[1,0]]).astype(np.float64)
    kernelx = np.array([[-1,1],[0,0]]).astype(np.float64)
    edges_x = cv2.filter2D(depth,cv2.CV_64F,kernelx)
    edges_y = cv2.filter2D(depth,cv2.CV_64F,kernely)
    return edges_y, edges_x

def get_surface_normal_by_depth(depth, K=None):
    """
    depth: (h, w) of float, the unit of depth is meter
    K: (3, 3) of float, the depth camere's intrinsic
    """
    K = [[1, 0], [0, 1]] if K is None else K
    fx, fy = K[0][0], K[1][1]

    dz_dv, dz_du = gradient_v2(depth)  # u, v mean the pixel coordinate in the image
    # u*depth = fx*x + cx --> du/dx = fx / depth
    du_dx = fx / depth  # x is xyz of camera coordinate
    dv_dy = fy / depth

    dz_dx = dz_du * du_dx
    dz_dy = dz_dv * dv_dy
    # cross-product (1,0,dz_dx)X(0,1,dz_dy) = (-dz_dx, -dz_dy, 1)
    normal_cross = np.dstack((-dz_dx, -dz_dy, np.ones_like(depth)))
    # normalize to unit vector
    normal_unit = normal_cross / np.linalg.norm(normal_cross, axis=2, keepdims=True)
    # set default normal to [0, 0, 1]
    normal_unit[~np.isfinite(normal_unit).all(2)] = [-1, -1, -1]
    return normal_unit

def get_normal_map_by_point_cloud(depth, K):
    height, width = depth.shape

    def normalization(data):
        mo_chang = np.sqrt(
            np.multiply(data[:, :, 0], data[:, :, 0])
            + np.multiply(data[:, :, 1], data[:, :, 1])
            + np.multiply(data[:, :, 2], data[:, :, 2])
        )
        mo_chang = np.dstack((mo_chang, mo_chang, mo_chang))
        return data / mo_chang

    x, y = np.meshgrid(np.arange(0, width), np.arange(0, height))
    x = x.reshape([-1])
    y = y.reshape([-1])
    xyz = np.vstack((x, y, np.ones_like(x)))
    pts_3d = np.dot(np.linalg.inv(K), xyz * depth.reshape([-1]))
    pts_3d_world = pts_3d.reshape((3, height, width))
    f = (
        pts_3d_world[:, 1 : height - 1, 2:width]
        - pts_3d_world[:, 1 : height - 1, 1 : width - 1]
    )
    t = (
        pts_3d_world[:, 2:height, 1 : width - 1]
        - pts_3d_world[:, 1 : height - 1, 1 : width - 1]
    )
    normal_map = np.cross(f, t, axisa=0, axisb=0)
    normal_map = normalization(normal_map)
    return normal_map

vis_normal = lambda normal: np.uint8((normal + 1) / 2 * 255)[..., ::-1]



def estimate_normals(depth_image):

    image = depth_image

    # Camera intrinsics for the image - ICL-NUIM intrinsics
    image_height, image_width = image.shape[:2]
    f_x = 525
    f_y = 525
    c_x = 319.5
    c_y = 239.5

    ###### Infer te normals

    depth = image
    K = np.array([[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]])

    normal = get_surface_normal_by_depth(depth, K)    #  spend time: 60ms

    return normal