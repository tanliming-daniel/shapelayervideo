import os
import tqdm
import time
import math
from scipy.spatial import Delaunay

import meshio
import numpy as np
from scipy.spatial import distance as cdist
from scipy.interpolate import griddata

from operator import itemgetter

import cv2
import PIL.Image
import matplotlib.pyplot as plt

import torch
import torch.optim as optim
import torch.nn as nn
loss_func = nn.MSELoss()

import torch.nn.functional as F
def vis_initial_colors(image_shape, vertices, indexes, colors, output_file='./test_images/vis_initial_colors.png'):
    vis_result = np.zeros(image_shape)
    for i in range(indexes.shape[0]):
        x, y, _ = vertices[indexes[i]]
        x, y = int(x), int(y)
        vis_result[y, x] = colors[i].cpu()
    PIL.Image.fromarray((vis_result*255).astype(np.uint8)).save(output_file)

# Add epsilon constant at the top of the file
BARYCENTRIC_EPSILON = 1e-8

def compute_bary_vertices(vertices, points):
    """
    Calculate barycentric coordinates for points with respect to triangles using PyTorch tensors.
    
    Args:
        vertices: Triangle vertex coordinates, shape (N, 3, 3)
        points: Points to check, shape (N, 2)
        
    Returns:
        Three tensors, each of shape (N,), representing barycentric coordinates
    """
    # Ensure inputs are PyTorch tensors on the right device
    if not isinstance(vertices, torch.Tensor):
        vertices = torch.tensor(vertices, device='cuda')
    if not isinstance(points, torch.Tensor):
        points = torch.tensor(points, device='cuda')
        
    A = vertices[:, 0]  # First vertex
    B = vertices[:, 1]  # Second vertex
    C = vertices[:, 2]  # Third vertex
    
    # Calculate barycentric coordinates using the same area-based method as util.py
    # Total triangle area calculation
    denominator = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
    
    # Add epsilon to avoid division by zero
    denominator = torch.where(torch.abs(denominator) < BARYCENTRIC_EPSILON,
                            torch.ones_like(denominator) * BARYCENTRIC_EPSILON,
                            denominator)
    
    # Lambda1 (ratio of subtriangle area to total area)
    lambda1 = ((B[:, 1] - C[:, 1]) * (points[:, 0] - C[:, 0]) + 
              (C[:, 0] - B[:, 0]) * (points[:, 1] - C[:, 1])) / denominator
    
    # Lambda2 (ratio of subtriangle area to total area)
    lambda2 = ((C[:, 1] - A[:, 1]) * (points[:, 0] - C[:, 0]) + 
              (A[:, 0] - C[:, 0]) * (points[:, 1] - C[:, 1])) / denominator
    
    # Lambda3 (remaining area ratio)
    lambda3 = 1.0 - lambda1 - lambda2
    
    # Check for invalid coordinates
    invalid_coords = torch.isnan(lambda1) | torch.isnan(lambda2) | torch.isnan(lambda3)
    default_value = 1.0 / 3.0  # Equal weights for invalid cases
    
    lambda1 = torch.where(invalid_coords, torch.full_like(lambda1, default_value), lambda1)
    lambda2 = torch.where(invalid_coords, torch.full_like(lambda2, default_value), lambda2)
    lambda3 = torch.where(invalid_coords, torch.full_like(lambda3, default_value), lambda3)
    
    return lambda1, lambda2, lambda3

def compute_bary_triangles(triangles, points):
    """
    Calculate barycentric coordinates for points with respect to triangles using PyTorch tensors.
    Process in batches to reduce memory usage.
    
    Args:
        triangles: Triangle vertex coordinates, shape (M, 3, 3)
        points: Points to check, shape (N, 2)
        
    Returns:
        Three tensors of shape (N, M) representing barycentric coordinates
    """
    # Ensure inputs are PyTorch tensors on the right device
    if not isinstance(triangles, torch.Tensor):
        triangles = torch.tensor(triangles, device=points.device)
    if not isinstance(points, torch.Tensor):
        points = torch.tensor(points, device=triangles.device)
    
    # Get dimensions
    num_points = points.shape[0]
    num_triangles = triangles.shape[0]
    
    # Process in batches to reduce memory usage
    batch_size = 5000  # Adjust based on available memory
    
    # Pre-allocate output tensors
    lambda1 = torch.zeros((num_points, num_triangles), device=points.device)
    lambda2 = torch.zeros((num_points, num_triangles), device=points.device)
    lambda3 = torch.zeros((num_points, num_triangles), device=points.device)
    
    # Extract triangle vertices
    A = triangles[:, 0]  # First vertex
    B = triangles[:, 1]  # Second vertex
    C = triangles[:, 2]  # Third vertex
    
    # Calculate denominator (triangle area related) - only depends on triangles
    denominator = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
    
    # Add epsilon to avoid division by zero
    denominator = torch.where(torch.abs(denominator) < BARYCENTRIC_EPSILON,
                            torch.ones_like(denominator) * BARYCENTRIC_EPSILON,
                            denominator)
    
    # Process points in batches
    for i in range(0, num_points, batch_size):
        end_idx = min(i + batch_size, num_points)
        batch_points = points[i:end_idx]
        
        # Calculate lambda1 for this batch
        batch_lambda1 = ((B[:, 1] - C[:, 1]) * (batch_points[:, None, 0] - C[:, 0]) + 
                      (C[:, 0] - B[:, 0]) * (batch_points[:, None, 1] - C[:, 1])) / denominator
        
        # Calculate lambda2 for this batch
        batch_lambda2 = ((C[:, 1] - A[:, 1]) * (batch_points[:, None, 0] - C[:, 0]) + 
                      (A[:, 0] - C[:, 0]) * (batch_points[:, None, 1] - C[:, 1])) / denominator
        
        # Calculate lambda3 for this batch
        batch_lambda3 = 1.0 - batch_lambda1 - batch_lambda2
        
        # Check for invalid coordinates
        invalid_coords = torch.isnan(batch_lambda1) | torch.isnan(batch_lambda2) | torch.isnan(batch_lambda3)
        default_value = 1.0 / 3.0  # Equal weights for invalid cases
        
        # Handle invalid values
        batch_lambda1 = torch.where(invalid_coords, torch.full_like(batch_lambda1, default_value), batch_lambda1)
        batch_lambda2 = torch.where(invalid_coords, torch.full_like(batch_lambda2, default_value), batch_lambda2)
        batch_lambda3 = torch.where(invalid_coords, torch.full_like(batch_lambda3, default_value), batch_lambda3)
        
        # Store results
        lambda1[i:end_idx] = batch_lambda1
        lambda2[i:end_idx] = batch_lambda2
        lambda3[i:end_idx] = batch_lambda3
        
        # Free memory
        del batch_lambda1, batch_lambda2, batch_lambda3, invalid_coords

    
    return lambda1, lambda2, lambda3

def extract_triangle_indices(inside_matrix):
    """
    Extract triangle indices for each pixel using PyTorch tensors.
    
    Args:
        inside_matrix: Boolean tensor of shape (N, M), indicating if point N is in triangle M
        
    Returns:
        Tensor of shape (N,) containing indices of triangles for each point (-1 if not in any triangle)
    """
    # Ensure input is a PyTorch tensor
    if not isinstance(inside_matrix, torch.Tensor):
        inside_matrix = torch.tensor(inside_matrix, device='cuda')
    
    # Find first True in each row, or -1 if no True exists
    return torch.where(inside_matrix.any(dim=1), inside_matrix.argmax(dim=1), torch.tensor(-1, device='cuda'))

def map_to_initcolorX(point_idx, mapper):
    """
    Map indices to colors using PyTorch operations.
    
    Args:
        point_idx: Tensor of indices to map
        mapper: Dictionary mapping indices to colors
        
    Returns:
        Tensor containing mapped values, with -1 for unmapped indices
    """
    if not isinstance(point_idx, torch.Tensor):
        point_idx = torch.tensor(point_idx, device='cuda')
        
    # Create a tensor filled with -1 as default value
    result = torch.full_like(point_idx, -1, dtype=torch.long, device='cuda')
    
    # Create mapping tensors
    keys = torch.tensor(list(mapper.keys()), device='cuda')
    values = torch.tensor(list(mapper.values()), device='cuda')
    
    # For each key-value pair, update matching indices
    for k, v in zip(keys, values):
        result[point_idx == k] = v
        
    return result

def get_triangles_in_mask(mask, triangle_elements, vertices):
    """
    Find triangles within a mask using PyTorch operations.
    
    Args:
        mask: Boolean tensor of shape (H, W)
        triangle_elements: Triangle indices tensor
        vertices: Vertex coordinates tensor
        
    Returns:
        Tensor containing indices of valid triangles
    """
    # Convert inputs to PyTorch tensors on GPU
    if not isinstance(mask, torch.Tensor):
        mask = torch.tensor(mask, device='cuda')
    if not isinstance(triangle_elements, torch.Tensor):
        triangle_elements = torch.tensor(triangle_elements, device='cuda')
    if not isinstance(vertices, torch.Tensor):
        vertices = torch.tensor(vertices, device='cuda')
        
    # Get triangle coordinates
    triangle_coords = vertices[triangle_elements]
    
    # Convert coordinates to integers
    x_coords = triangle_coords[:, :, 0].long()
    y_coords = triangle_coords[:, :, 1].long()
    
    # Create boundary condition masks
    x_valid = (x_coords >= 0) & (x_coords < mask.shape[1])
    y_valid = (y_coords >= 0) & (y_coords < mask.shape[0])
    
    # Check if all points are within bounds
    points_in_bounds = torch.all(x_valid & y_valid, dim=1)
    
    # For triangles within bounds, check mask values at vertex locations
    valid_triangles = []
    for i in range(len(triangle_elements)):
        if points_in_bounds[i]:
            # Get mask values at triangle vertices
            mask_values = mask[y_coords[i], x_coords[i]]
            # Check if all vertices have mask value 0 (matches util.py logic)
            if torch.sum(mask_values == 0) == 3:
                valid_triangles.append(i)
                
    return triangle_elements[valid_triangles] if valid_triangles else torch.tensor([], device='cuda', dtype=triangle_elements.dtype)

def _save_mask(filepath, mask):
    """Helper function to save mask as 3-channel image"""
    vis_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    vis_mask[mask.astype(bool)] = [255, 255, 255]
    cv2.imwrite(filepath, vis_mask)

def mesh_processX(vertices, mask, rgb, coord_c, coord_i, h, w, start_vertice, start_feature, out_dir, mask_filter, if_dilate=False, visibles=None, retriangle=False, debug_point=None, debug=False,frame_idx=None, layer_idx=None):
    """
    Process the deformed vertices with visibility handling. First filters by visibility, then performs triangulation.
    Args:
        ...
        debug: If True, generate detailed visualization output
    """
    # if if_dilate:
    #     _save_mask(os.path.join(out_dir, 'dilated_mask.png'), mask)
    #     print(f"Dilated mask saved to {os.path.join(out_dir, 'dilated_mask.png')}")
    # else:
    #     _save_mask(os.path.join(out_dir,'foreward_mask.png'),mask)
    #     print(f"Foreward mask saved to {os.path.join(out_dir, 'foreward_mask.png')}")
    
    # First filter vertices based on visibility if provided
    if visibles is not None:
        # Get indices of visible vertices
        visible_indices = torch.nonzero(torch.tensor(visibles)).squeeze()
        # Filter vertices
        vertices_filtered = vertices[visible_indices]
    else:
        vertices_filtered = vertices
        visible_indices = torch.arange(len(vertices))        
        
    
    # Then perform triangulation if requested
    if retriangle:
        delaunay = Delaunay(vertices_filtered.cpu().numpy()[:, :2])
        # Map triangle indices back to original vertex indices
        triangles = delaunay.simplices
        in_mask_triangles_all = torch.tensor([[visible_indices[i] for i in tri] for tri in triangles], device='cpu')
        del triangles , delaunay , vertices_filtered  # Free memory
    # 对 in_mask_triangles_all 进行可视化
    # 可视化三角形叠加在原始图像上，便于调试
    import matplotlib.pyplot as plt
    
    in_mask_triangles_all_vertices = vertices[in_mask_triangles_all]
    in_mask_triangles_all_vertices[:,:,0] /= w
    in_mask_triangles_all_vertices[:,:,1] /= h

    coord_inmask = coord_c[mask.flatten()==0]
        
    rgb_inmask = rgb[mask.flatten()==0]
    
    coord_inmask = torch.as_tensor(coord_inmask).cuda()

    lambda1, lambda2, lambda3 = compute_bary_triangles(in_mask_triangles_all_vertices, coord_inmask)
    batch_size = 10000
    num_points = lambda1.shape[0]
    
    pixel_triangle_indices = torch.full((num_points,), -1, dtype=torch.long, device='cuda')
    
    # Process in batches
    for i in range(0, num_points, batch_size):
        end_idx = min(i + batch_size, num_points)
        batch_lambda1 = lambda1[i:end_idx]
        batch_lambda2 = lambda2[i:end_idx]
        batch_lambda3 = lambda3[i:end_idx]
        
        # Compute valid triangles for this batch
        batch_point_triangle_matrix = (batch_lambda1 >= 0) & (batch_lambda2 >= 0) & (batch_lambda3 >= 0)
        
        # Find first valid triangle for each point (if any)
        batch_valid_points = batch_point_triangle_matrix.any(dim=1)
        valid_indices = torch.nonzero(batch_valid_points).squeeze(1)
        
        if valid_indices.numel() > 0:
            # Only process points that have valid triangles
            batch_indices = batch_point_triangle_matrix[valid_indices].float().argmax(dim=1)
            pixel_triangle_indices[i + valid_indices] = batch_indices
        
        # Free memory
        del batch_lambda1, batch_lambda2, batch_lambda3, batch_point_triangle_matrix
        torch.cuda.empty_cache()
    invalid_pixel_indices = torch.nonzero(pixel_triangle_indices == -1).squeeze(1)  # Ensure 1D
    
    # Handle empty or single invalid pixel cases
    if invalid_pixel_indices.numel() == 0:
        coord_inmask_invalid = torch.zeros((0, 2), device='cuda')
    else:
        coord_inmask_invalid = coord_inmask[invalid_pixel_indices]
        if coord_inmask_invalid.dim() == 1:  # Single point case
            coord_inmask_invalid = coord_inmask_invalid.unsqueeze(0)  # Make it (1, 2)
    
    in_mask_indices = torch.unique(torch.tensor(in_mask_triangles_all).cuda())
    in_mask_vertices = vertices[in_mask_indices]
    
    # Normalize vertices
    in_mask_vertices[:, 0] /= w
    in_mask_vertices[:, 1] /= h

    feature_index_mapper = {}

    triangles_tensor = in_mask_triangles_all_vertices
    in_mask_triangles_centers = torch.mean(triangles_tensor, dim=1)

    # Process invalid pixels only if we have any
    if coord_inmask_invalid.numel() > 0:
        # Calculate distances using broadcasting
        distances = torch.norm(coord_inmask_invalid[:, None, :] - in_mask_triangles_centers[None, :, :2], dim=2)
        nearest_vertex_indices = torch.argmin(distances, dim=1)
    else:
        nearest_vertex_indices = torch.tensor([], device='cuda', dtype=torch.long)

    # Process barycentric coordinates
    barycentric_coords = torch.zeros((pixel_triangle_indices.shape[0], 3), dtype=torch.float32, device='cuda')
    valid_indices = pixel_triangle_indices != -1
    
    
    
    if torch.any(valid_indices):
        barycentric_coords[valid_indices, 0] = lambda1[torch.arange(len(pixel_triangle_indices), device='cuda')[valid_indices], pixel_triangle_indices[valid_indices]]
        barycentric_coords[valid_indices, 1] = lambda2[torch.arange(len(pixel_triangle_indices), device='cuda')[valid_indices], pixel_triangle_indices[valid_indices]]
        barycentric_coords[valid_indices, 2] = lambda3[torch.arange(len(pixel_triangle_indices), device='cuda')[valid_indices], pixel_triangle_indices[valid_indices]]

    if invalid_pixel_indices.numel() > 0:
        selected_triangles = triangles_tensor[nearest_vertex_indices]
        lambda1_invalid, lambda2_invalid, lambda3_invalid = compute_bary_vertices(selected_triangles, coord_inmask_invalid)
        
        
        barycentric_coords[invalid_pixel_indices, 0] = lambda1_invalid
        barycentric_coords[invalid_pixel_indices, 1] = lambda2_invalid
        barycentric_coords[invalid_pixel_indices, 2] = lambda3_invalid


    triangles_all_tensor = torch.tensor(in_mask_triangles_all, dtype=torch.long).cuda()
    pixel_vertices = torch.zeros((pixel_triangle_indices.shape[0], 3), dtype=torch.long, device='cuda')
    in_mask_triangles_all=None
    
    if torch.any(valid_indices):
        valid_idx_list = torch.nonzero(valid_indices).squeeze(1)
        for i in range(0, valid_idx_list.size(0), batch_size):
            end_idx = min(i + batch_size, valid_idx_list.size(0))
            batch_indices = valid_idx_list[i:end_idx]
            # Process this batch
            pixel_vertices[batch_indices] = triangles_all_tensor[pixel_triangle_indices[batch_indices].long()] + start_vertice
            # Free memory
            del batch_indices
                
    if invalid_pixel_indices.numel() > 0 and nearest_vertex_indices.numel() > 0:
        pixel_vertices[invalid_pixel_indices] = triangles_all_tensor[nearest_vertex_indices] + start_vertice
    

    num_features = 0
    num_vertices = vertices.shape[0]
    
    # Create pixel_vertice_coords in batches to reduce memory usage
    batch_size_coords = min(batch_size, 5000)  # Use smaller batch size for coordinates
    total_points = pixel_vertices.shape[0]
    
    # Create empty list to store batches
    pixel_vertice_coords_list = []
    
    for i in range(0, total_points, batch_size_coords):
        end_idx = min(i + batch_size_coords, total_points)
        batch_size_current = end_idx - i
        
        # Initialize this batch tensor
        batch_coords_tensor = torch.zeros((batch_size_current, 3, 3), dtype=torch.float32, device='cuda')
        
        # Get batch vertices and their coordinates
        batch_vertices = pixel_vertices[i:end_idx] - start_vertice
        
        # Get vertex coordinates
        batch_coords = vertices[batch_vertices]
        batch_coords_tensor[:, :, :2] = batch_coords[:, :, :2]  # XY coords
        
        # Normalize coordinates and add time dimension
        batch_coords_tensor[:, :, 0] /= w
        batch_coords_tensor[:, :, 1] /= h
        batch_coords_tensor[:, :, 2] = frame_idx  # Set the time dimension
        
        # Add to list
        pixel_vertice_coords_list.append(batch_coords_tensor)
        
        # Free memory
        del batch_vertices, batch_coords, batch_coords_tensor
        torch.cuda.empty_cache()
    
    # Concatenate all batches
    try:
        pixel_vertice_coords = torch.cat(pixel_vertice_coords_list, dim=0)
    except RuntimeError:
        # If concatenation fails due to OOM, process in even smaller chunks
        del pixel_vertice_coords_list
        torch.cuda.empty_cache()
        
        # Create and process in even smaller batches
        pixel_vertice_coords = torch.zeros((total_points, 3, 3), dtype=torch.float32, device='cpu')  # Store on CPU first
        for i in range(0, total_points, batch_size_coords):
            end_idx = min(i + batch_size_coords, total_points)
            batch_vertices = pixel_vertices[i:end_idx] - start_vertice
            batch_coords = vertices[batch_vertices].cpu()  # Move to CPU
            
            pixel_vertice_coords[i:end_idx, :, :2] = batch_coords[:, :, :2]
            pixel_vertice_coords[i:end_idx, :, 0] /= w
            pixel_vertice_coords[i:end_idx, :, 1] /= h
            pixel_vertice_coords[i:end_idx, :, 2] = frame_idx
            
            del batch_vertices, batch_coords
            torch.cuda.empty_cache()
        
        # Move back to GPU in chunks if needed for subsequent processing
        pixel_vertice_coords = pixel_vertice_coords.cuda()

    optimized_indices = None
    none_optimized_indices = None
    
    triangles_in_src_mask = None
    triangles_in_src_mask_vertices = None

    # if special_points is not None and special_vertices_mapper is not None:
    # # 对每个special point检查并替换对应的索引
    #     for special_idx in special_points:
    #         mask = pixel_vertices == special_idx
    #         if torch.any(mask):
    #             pixel_vertices[mask] = special_vertices_mapper[special_idx]

    return vertices, rgb_inmask, mask, in_mask_vertices, in_mask_triangles_all, coord_inmask, pixel_vertices, pixel_vertice_coords, barycentric_coords, feature_index_mapper, num_features, num_vertices, optimized_indices, none_optimized_indices, triangles_in_src_mask, triangles_in_src_mask_vertices

def load_glb(glb_file):
    import trimesh
    scene = trimesh.load(glb_file)
    
    all_vertices = []
    for name, mesh in scene.geometry.items():
        print(f"Mesh Name: {name}, Vertices: {mesh.vertices.shape}")
        all_vertices.append(mesh.vertices)
        
    all_vertices = np.vstack(all_vertices)  # 合并为一个 NumPy 数组
    print("Total vertices shape:", all_vertices.shape)
    return all_vertices

def optim_cam(mesh, target_tensor):
    import torch
    import kaolin as kal

    # 初始化随机相机参数
    camera_position = torch.tensor([[0, 0, -3]], requires_grad=True, device="cuda")
    camera_rotation = torch.eye(3, requires_grad=True, device="cuda")

    # 设定优化变量（相机 & 纹理）
    texture_params = mesh.materials["your_texture"].diffuse_map.requires_grad_(True)
    optimizer = torch.optim.Adam([camera_position, camera_rotation, texture_params], lr=0.01)

    for i in range(500):
        # 生成相机变换矩阵
        camera_transform = torch.cat([camera_rotation, camera_position.T], dim=1)
        
        # 渲染
        rendered_image = kal.renderer.render(mesh, camera_transform)

        # 计算误差
        loss = torch.nn.functional.mse_loss(rendered_image, target_tensor)

        # 反向传播优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 50 == 0:
            print(f"Step {i}, Loss: {loss.item()}")
    
    return camera_position, camera_rotation

def mesh_processX_delete(vertices,  mask, rgb, coord_c, coord_i, h, w, start_vertice, start_feature, out_dir, mask_filter, if_dilate=False, visibles=None, retriangle=False, debug_point=None, debug=False,frame_idx=None, layer_idx=None):
    """
    Process vertices for background rendering in foreground deletion scenario.
    Main differences from mesh_processX:
    1. Uses the full image's RGB and coordinate data
    2. Allows background vertices in mask to participate in triangulation
    """
    # First filter vertices based on visibility if provided
    # if visibles is not None:
    #     # Get indices of visible vertices
    #     visible_indices = torch.nonzero(torch.tensor(visibles)).squeeze()
    #     # Filter vertices
    #     vertices_filtered = vertices[visible_indices]
    #     if debug:
    #         vertices_filtered_np = vertices_filtered.cpu().numpy()
    #         plt.figure(figsize=(15, 10))
    #         ax = plt.gca()
    #         ax.set_aspect('equal')
    #         plt.scatter(vertices_filtered_np[:, 0], vertices_filtered_np[:, 1], c='r', s=15)
    #         plt.title('Visible Vertices Visualization')
    #         plt.xlabel('X (normalized)')
    #         plt.ylabel('Y (normalized)')
    #         plt.gca().invert_yaxis()
    #         plt.legend()
    #         gt_img = torch.reshape(rgb, (h, w, 3))
    #         gt_img = gt_img.cpu().numpy()
    #         plt.imshow(gt_img)
    #         os.makedirs(out_dir, exist_ok=True)
    #         plt.savefig(os.path.join(out_dir, 'visible_vertices_vis.png'))
    #         plt.close()
    # else:
    vertices_filtered = vertices
    visible_indices = torch.arange(len(vertices))

    # Then perform triangulation if requested
    if retriangle:
        # Perform Delaunay triangulation on filtered vertices
        # Note: We don't filter based on mask here
        delaunay = Delaunay(vertices_filtered.cpu().numpy()[:, :2])
        triangles = delaunay.simplices
        in_mask_triangles_all = torch.tensor([[visible_indices[i] for i in tri] for tri in triangles], device='cpu')

    # Get triangle vertices
    in_mask_triangles_all_vertices = vertices[in_mask_triangles_all]
    in_mask_triangles_all_vertices[:,:,0] /= w
    in_mask_triangles_all_vertices[:,:,1] /= h

    # Use all coordinates and RGB data
    coord_inmask = coord_c
    rgb_inmask = rgb
    
    # Move coord_inmask to CUDA
    coord_inmask = torch.as_tensor(coord_inmask).cuda()

    # Compute barycentric coordinates
    lambda1, lambda2, lambda3 = compute_bary_triangles(in_mask_triangles_all_vertices, coord_inmask)
    batch_size = 10000
    num_points = lambda1.shape[0]
    
    pixel_triangle_indices = torch.full((num_points,), -1, dtype=torch.long, device='cuda')
    
    # Process in batches
    for i in range(0, num_points, batch_size):
        end_idx = min(i + batch_size, num_points)
        batch_lambda1 = lambda1[i:end_idx]
        batch_lambda2 = lambda2[i:end_idx]
        batch_lambda3 = lambda3[i:end_idx]
        
        # Compute valid triangles for this batch
        batch_point_triangle_matrix = (batch_lambda1 >= 0) & (batch_lambda2 >= 0) & (batch_lambda3 >= 0)
        
        # Find first valid triangle for each point (if any)
        batch_valid_points = batch_point_triangle_matrix.any(dim=1)
        valid_indices = torch.nonzero(batch_valid_points).squeeze(1)
        
        if valid_indices.numel() > 0:
            # Only process points that have valid triangles
            batch_indices = batch_point_triangle_matrix[valid_indices].float().argmax(dim=1)
            pixel_triangle_indices[i + valid_indices] = batch_indices
        
        # Free memory
        del batch_lambda1, batch_lambda2, batch_lambda3, batch_point_triangle_matrix
        torch.cuda.empty_cache()
    
    invalid_pixel_indices = torch.nonzero(pixel_triangle_indices == -1).squeeze(1)
    
    # Handle empty or single invalid pixel cases
    if invalid_pixel_indices.numel() == 0:
        coord_inmask_invalid = torch.zeros((0, 2), device='cuda')
    else:
        coord_inmask_invalid = coord_inmask[invalid_pixel_indices]
        if coord_inmask_invalid.dim() == 1:
            coord_inmask_invalid = coord_inmask_invalid.unsqueeze(0)
    
    in_mask_indices = torch.unique(torch.tensor(in_mask_triangles_all).cuda())
    in_mask_vertices = vertices[in_mask_indices]
    
    # Normalize vertices
    in_mask_vertices[:, 0] /= w
    in_mask_vertices[:, 1] /= h

    feature_index_mapper = {}

    triangles_tensor = in_mask_triangles_all_vertices
    in_mask_triangles_centers = torch.mean(triangles_tensor, dim=1)

    # Process invalid pixels
    if coord_inmask_invalid.numel() > 0:
        distances = torch.norm(coord_inmask_invalid[:, None, :] - in_mask_triangles_centers[None, :, :2], dim=2)
        nearest_vertex_indices = torch.argmin(distances, dim=1)
    else:
        nearest_vertex_indices = torch.tensor([], device='cuda', dtype=torch.long)

    # Process barycentric coordinates
    barycentric_coords = torch.zeros((pixel_triangle_indices.shape[0], 3), dtype=torch.float32, device='cuda')
    valid_indices = pixel_triangle_indices != -1
    
    if torch.any(valid_indices):
        barycentric_coords[valid_indices, 0] = lambda1[torch.arange(len(pixel_triangle_indices), device='cuda')[valid_indices], pixel_triangle_indices[valid_indices]]
        barycentric_coords[valid_indices, 1] = lambda2[torch.arange(len(pixel_triangle_indices), device='cuda')[valid_indices], pixel_triangle_indices[valid_indices]]
        barycentric_coords[valid_indices, 2] = lambda3[torch.arange(len(pixel_triangle_indices), device='cuda')[valid_indices], pixel_triangle_indices[valid_indices]]

    if invalid_pixel_indices.numel() > 0:
        selected_triangles = triangles_tensor[nearest_vertex_indices]
        lambda1_invalid, lambda2_invalid, lambda3_invalid = compute_bary_vertices(selected_triangles, coord_inmask_invalid)
        
        barycentric_coords[invalid_pixel_indices, 0] = lambda1_invalid
        barycentric_coords[invalid_pixel_indices, 1] = lambda2_invalid
        barycentric_coords[invalid_pixel_indices, 2] = lambda3_invalid

    # Process vertices
    triangles_all_tensor = torch.tensor(in_mask_triangles_all, dtype=torch.long).cuda()
    pixel_vertices = torch.zeros((pixel_triangle_indices.shape[0], 3), dtype=torch.long, device='cuda')
    
    if torch.any(valid_indices):
        valid_idx_list = torch.nonzero(valid_indices).squeeze(1)
        for i in range(0, valid_idx_list.size(0), batch_size):
            end_idx = min(i + batch_size, valid_idx_list.size(0))
            batch_indices = valid_idx_list[i:end_idx]
            # Process this batch
            pixel_vertices[batch_indices] = triangles_all_tensor[pixel_triangle_indices[batch_indices].long()] + start_vertice
    
    if invalid_pixel_indices.numel() > 0 and nearest_vertex_indices.numel() > 0:
        pixel_vertices[invalid_pixel_indices] = triangles_all_tensor[nearest_vertex_indices.long()] + start_vertice


    num_features = 0
    num_vertices = vertices.shape[0]
    
    # Initialize pixel_vertice_coords tensor
    pixel_vertice_coords = torch.zeros((pixel_vertices.shape[0], 3, 3), dtype=torch.float32, device='cuda')
    
    # Process in batches to reduce memory usage
    for i in range(0, pixel_vertices.shape[0], batch_size):
        end_idx = min(i + batch_size, pixel_vertices.shape[0])
        # Get batch vertices and their coordinates
        batch_vertices = pixel_vertices[i:end_idx] - start_vertice
        # Get vertex coordinates and normalize in one step
        batch_coords = vertices[batch_vertices]
        pixel_vertice_coords[i:end_idx, :, :2] = batch_coords[:, :, :2]  # XY coords
        # Free memory
        del batch_vertices, batch_coords
    
    # Normalize coordinates and add time dimension in one operation
    pixel_vertice_coords[:, :, 0] /= w
    pixel_vertice_coords[:, :, 1] /= h
    pixel_vertice_coords[:, :, 2] = frame_idx  # Set the time dimension directly


    optimized_indices = torch.unique(pixel_vertices)
    none_optimized_indices = torch.unique(torch.tensor([x for x in in_mask_indices.cpu().numpy() if x not in optimized_indices.cpu().numpy()]).cuda())
    
    triangles_in_src_mask = in_mask_triangles_all  # For deletion, we keep all triangles
    triangles_in_src_mask_vertices = vertices[triangles_in_src_mask]

    # if debug:
    #     os.makedirs(out_dir, exist_ok=True)
    #     debug_dir = os.path.join(out_dir, "debug")
    #     os.makedirs(debug_dir, exist_ok=True)
        
    #     plt.figure(figsize=(15, 10))
    #     ax = plt.gca()
    #     ax.set_aspect('equal')

    #     # Draw all triangles
    #     for tri in in_mask_triangles_all:
    #         verts = vertices[tri][:, :2].cpu()
    #         plt.plot([verts[0][0], verts[1][0], verts[2][0], verts[0][0]], 
    #                 [verts[0][1], verts[1][1], verts[2][1], verts[0][1]], 'b-', alpha=0.2)

    #     if invalid_pixel_indices.numel() > 0:
    #         plt.scatter(coord_inmask[invalid_pixel_indices, 0].cpu() * w,
    #                   coord_inmask[invalid_pixel_indices, 1].cpu() * h,
    #                   c='red', s=10, alpha=0.5, label='Invalid pixels')

    #     # Debug specific point if provided
    #     if debug_point is not None:
    #         coord_debug = torch.tensor([debug_point[0]/w, debug_point[1]/h], device='cuda')
    #         distances = torch.norm(coord_inmask - coord_debug, dim=1)
    #         nearest_idx = torch.argmin(distances)
    #         tri_belongs = pixel_triangle_indices[nearest_idx]
            
    #         if tri_belongs != -1:
    #             tri_verts = vertices[in_mask_triangles_all[tri_belongs]][:, :2].cpu()
    #             plt.fill(tri_verts[:, 0], tri_verts[:, 1], alpha=0.5, color='red',
    #                     label=f'Debug Triangle {tri_belongs}')

    #         plt.scatter(debug_point[0], debug_point[1], color='green', s=100,
    #                  label=f'Debug Point {debug_point}')
            
    #     plt.gca().invert_yaxis()
    #     plt.title(f'Triangle Assignment Visualization (Deletion)\nValid: {torch.sum(valid_indices)}, Invalid: {invalid_pixel_indices.numel()}')
    #     plt.legend()
        
        # # Save visualization
        # frame_idx = out_dir.split('frame_')[1].split('_')[0]
        # layer_idx = out_dir.split('layer_')[1]
        # debug_name = f'pixel_assignment_delete_frame{frame_idx}_layer{layer_idx}.png'
        
        # gt_img = torch.reshape(rgb, (h, w, 3))
        # gt_img = gt_img.cpu().numpy()
        
        # plt.imshow(gt_img)
        # plt.savefig(os.path.join(debug_dir, debug_name))
        # plt.close()

    return vertices, rgb_inmask, mask, in_mask_vertices, in_mask_triangles_all, coord_inmask, pixel_vertices, pixel_vertice_coords, barycentric_coords, feature_index_mapper, num_features, num_vertices, optimized_indices, none_optimized_indices, triangles_in_src_mask, triangles_in_src_mask_vertices
