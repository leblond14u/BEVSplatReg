import open3d as o3d
import numpy as np

def create_segment_between_poses(pose1, pose2, color=(0, 1, 0)):
    """
    Create a line segment between two poses.
    """
    points = np.vstack((pose1[:3, 3], pose2[:3, 3]))
    line = o3d.geometry.LineSet()
    line.points = o3d.utility.Vector3dVector(points)
    line.lines = o3d.utility.Vector2iVector([[0, 1]])
    line.colors = o3d.utility.Vector3dVector([color])

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    axis.rotate(pose1[:3, :3])
    axis.translate(pose1[:3, 3])
    return line, axis

def print_point_cloud(points=None, colors=None, transformed_list_gt=None, transformed_list_colmap=None, original_path_colmap=None, original_path_GT=None, toggle_axis=True):
    # entire pointcloud and associated colors 
    if points is not None:
        full_pcd = np.vstack(points)
        if colors is not None :
            full_colors = np.vstack(colors)
        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(full_pcd)
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(full_colors)
        
        # Create a coordinate frame at the origin
        mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.6, origin=[0, 0, 0])

        # Combine the point cloud and sphere geometries
        geometries = [pcd, mesh_frame]
    else:
        geometries = []

    if transformed_list_gt is not None:
        for i in range(len(transformed_list_gt) - 1):
            segment, axis = create_segment_between_poses(transformed_list_gt[i], transformed_list_gt[i+1], color=(0,1,0))
            geometries.append(segment)
            if i%8 == 0:
                geometries.append(axis)
    
    if transformed_list_colmap is not None:
        for i in range(len(transformed_list_colmap) - 1):
            segment, axis  = create_segment_between_poses(transformed_list_colmap[i], transformed_list_colmap[i+1], color=(1,0,0))
            geometries.append(segment)
            if i%8 == 0:
                geometries.append(axis)
    
    if original_path_colmap is not None:
        for i in range(len(original_path_colmap) - 1):
            segment, axis  = create_segment_between_poses(original_path_colmap[i], original_path_colmap[i+1], color=(0,0,1))
            geometries.append(segment)
            if i%8 == 0 and toggle_axis:
                geometries.append(axis)

    if original_path_GT is not None:
        for i in range(len(original_path_GT) - 1):
            segment, axis  = create_segment_between_poses(original_path_GT[i], original_path_GT[i+1], color=(1,0,1))
            geometries.append(segment)
            if i%8 == 0 and toggle_axis:
                geometries.append(axis)

    # Visualize the point cloud with the sphere
    o3d.visualization.draw_geometries(geometries)

def use_viewpoint_stack(viewpoint_stack):
    camera_path = []
    for camera in viewpoint_stack:
        transform_mat = np.eye(4)
        R = camera.R
        T = camera.T
        transform_mat[:3,:3] = R
        transform_mat[:3,3] = T
        camera_path.append(transform_mat)
    return camera_path

def get_pcd_from_path(dataset, GT=False):
    pcd_path = dataset.source_path+"/sparse/0/"
    if GT==False:
        pcd_name = "points3D.ply"
    else : 
        pcd_name = "GTpoints3D.ply"
    pcd = o3d.io.read_point_cloud(pcd_path+pcd_name) 
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    return points, colors

def visualize_path(viewpoint_stack, dataset, opt):
    points, colors = get_pcd_from_path(dataset, opt.ICLNUIM)
    path = use_viewpoint_stack(viewpoint_stack)
    path_C2W = [np.linalg.inv(pose) for pose in path]
    print_point_cloud(points=[points], colors=[colors], transformed_list_colmap=path, original_path_GT=path_C2W)