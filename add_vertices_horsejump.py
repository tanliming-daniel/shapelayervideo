import os
import sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
import mediapy as media

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "co-tracker"))

from cotracker.predictor import CoTrackerPredictor
from PIL import Image
from tqdm import tqdm
import time
import subprocess
import math

__CUBIC_KERNEL_FACTOR = 15 / (7 * math.pi)


def parse_points(points_str):
    pairs = [p.strip() for p in points_str.split(';') if p.strip()]
    points = []
    for pair in pairs:
        x_str, y_str = pair.split(',')
        points.append([float(x_str), float(y_str)])
    return np.array(points, dtype=np.float32)


def parse_int_list(values_str):
    return [int(v.strip()) for v in values_str.split(',') if v.strip()]

def cubic_kernel(h, r, scale):
    """
    h: support radius; 1-d value
    r: distance from the center of the support; 1-d
    """
    
    k = __CUBIC_KERNEL_FACTOR / (h/scale)**2
    q = r / h
    res = 0.0
    
    if q <= 2.0:
        if q <= 1:
            q2 = q * q
            q3 = q2 * q
            res = k * (2/3 - q2 + q3/2)
        else:
            res = k * (2 - q)**3 / 6
    return res
    
def find_low_density_regions(vertices, shape, min_radius):
    """
    逐个添加点，每次添加后更新密度图
    
    Args:
        vertices: 现有顶点位置，可以是空数组
        shape: 图像尺寸
        min_radius: 最小采样距离
        
    Returns:
        new_positions: 新添加的点位置
        dist_map: 距离变换图
    """
    new_positions = []
    # 处理空输入的情况
    if len(vertices) == 0:
        current_vertices = np.empty((0, 2))  # 创建一个空的2D数组
    else:
        current_vertices = vertices.copy()
        if len(current_vertices.shape) == 1:
            current_vertices = current_vertices.reshape(-1, 2)  # 确保是2D数组
    
    while True:
        # 创建距离变换图
        vertices_map = np.zeros(shape, dtype=np.uint8)
        vertices_int = current_vertices.astype(int)
        mask = (vertices_int[:, 0] >= 0) & (vertices_int[:, 0] < shape[1]) & \
               (vertices_int[:, 1] >= 0) & (vertices_int[:, 1] < shape[0])
        vertices_int = vertices_int[mask]
        vertices_map[vertices_int[:, 1], vertices_int[:, 0]] = 1
        dist_map = cv2.distanceTransform(1 - vertices_map, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        
        # 找到距离大于阈值的区域，并限制x坐标范围
        threshold = min_radius
        high_dist_mask = dist_map > threshold
        
        # 只使用高密度mask
        valid_regions = high_dist_mask
        
        # 在有效区域中找最大值点
        max_dist = np.max(dist_map * valid_regions)
        if max_dist <= threshold:  # 如果没有满足条件的点，停止添加
            break
            
        # 找到距离最大的点
        y, x = np.where((dist_map == max_dist) & valid_regions)
        if len(x) == 0:
            break
            
        # 选择第一个最大值点
        new_position = np.array([[x[0], y[0]]], dtype=np.float32)
        new_positions.append(new_position[0])
        
        # 更新当前点集
        current_vertices = np.vstack([current_vertices, new_position])
    
    if len(new_positions) > 0:
        return np.stack(new_positions), dist_map
    return np.array([]), dist_map

def process_frame_vertices(frame_idx, new_positions, h, w, video_segments, layer_idx):
    """处理单帧的加点逻辑
    
    Args:
        frame_idx: 当前处理的帧序号
        new_positions: 新点位置列表
        h, w: 图像高度和宽度
        video_segments: 分割结果
        layer_idx: 层索引
    Returns:
        filtered_positions: 筛选后的新点位置
    """
    # 获取当前帧的mask
    frame_mask = video_segments[frame_idx][1].astype(bool)
    
    # 对mask进行膨胀处理
    kernel = np.ones((8,8), np.uint8)
    dilated_mask = cv2.dilate(frame_mask.astype(np.uint8), kernel, iterations=2)
    
    # 根据layer_idx使用不同的筛选规则
    filtered_positions = []
    for pos in new_positions:
        x, y = int(round(pos[0])), int(round(pos[1]))
        if x < w and y < h:  # 确保点在图像范围内
            if layer_idx == 0:
                # layer 0：点不在dilated_mask内
                if not dilated_mask[y, x]:
                    filtered_positions.append(pos)
            else:
                # layer 1：点在原始mask内(不使用膨胀)
                if frame_mask[y, x]:
                    filtered_positions.append(pos)
    
    return np.array(filtered_positions) if filtered_positions else np.array([])

def process_vertices(vertices_list, visible_list, frames, model, device, video_segments, args, query_frames_list=None):
    """
    处理vertices:检测低密度区域,添加新points并用CoTracker追踪

    Args:
        vertices_list: list of tensors, 每个tensor包含一个layer的vertices轨迹
        visible_list: list of tensors, 每个tensor包含一个layer的visible信息
        frames: torch.Tensor [1,T,C,H,W], 视频帧
        model: CoTracker模型
        device: torch.device
        video_segments: dict, 每一帧的前景mask信息
        args: 参数
        query_frames_list: list of list，每层独立的query帧列表，如[[10,20],[30,40]]

    Returns:
        original_vertices_list: 原始vertices的轨迹
        new_vertices_list: 新添加vertices的轨迹
        original_visible_list: 原始vertices的可见性
        new_visible_list: 新添加vertices的可见性
        special_points_indices: layer0中所有点（原始+新增）在mask里且曾经invisible的点的索引，新增点索引从原始点数量开始
    """
    num_frames = frames.shape[1]  # [1,T,C,H,W]
    h, w = args.img_h, args.img_w

    # 对每个layer分别处理
    original_vertices_list = []
    new_vertices_list = []
    original_visible_list = []
    new_visible_list = []

    for layer_idx, (vertices_tracks, visible) in enumerate(zip(vertices_list, visible_list)):
        if layer_idx in [0, 1]:  # 处理第0层和第1层
            original_vertices = vertices_tracks.clone()
            original_visible = visible.clone()

            all_new_tracks = []
            all_new_visible = []

            if layer_idx == 0:
                min_radius = args.min_radius
            else:
                min_radius = 14
            # 获取当前层的 query_frames
            if query_frames_list is not None:
                layer_query_frames = query_frames_list[layer_idx]
            else:
                layer_query_frames = [num_frames-1]

            for query_frame in layer_query_frames:
                frame_vertices = vertices_tracks[query_frame, :, :2].cpu().numpy()
                frame_visible = visible[query_frame, :].cpu().numpy()
                frame_visible_vertices = frame_vertices[frame_visible]

                new_positions, _ = find_low_density_regions(
                    frame_visible_vertices, (h, w), min_radius=min_radius
                )

                filtered_positions = process_frame_vertices(
                    query_frame, new_positions, h, w, video_segments, layer_idx
                )

                if len(filtered_positions) > 0:
                    plt.figure(figsize=(15, 10))
                    plt.imshow(frames[0, query_frame].permute(1, 2, 0).cpu().numpy() / 255.0)
                    plt.scatter(filtered_positions[:, 0], filtered_positions[:, 1], c='red', s=100, label='SPH points')
                    plt.title(f'New Vertices - Frame {query_frame}')
                    plt.legend()
                    plt.axis('off')
                    plt.tight_layout()
                    plt.savefig(os.path.join(args.output_dir, f"new_vertices_layer{layer_idx}_frame{query_frame}.png"))
                    plt.close()

                    new_query_points = torch.zeros((1, len(filtered_positions), 3), device=device)
                    new_query_points[0, :, 0] = query_frame
                    new_query_points[0, :, 1:] = torch.tensor(filtered_positions).to(device)

                    initial_tracks, initial_visible = inference(frames, new_query_points, query_frame, model)

                    visibility = -100 if layer_idx == 0 else 0.3
                    initial_visible = initial_visible > visibility

                    all_new_tracks.append(initial_tracks)
                    all_new_visible.append(initial_visible)

                    vertices_tracks = torch.cat([vertices_tracks, initial_tracks], dim=1)
                    visible = torch.cat([visible, initial_visible], dim=1)

            if all_new_tracks:
                new_tracks_tensor = torch.cat(all_new_tracks, dim=1)
                new_visible_tensor = torch.cat(all_new_visible, dim=1)
            else:
                new_tracks_tensor = torch.zeros((num_frames, 0, 2)).float().to(device)
                new_visible_tensor = torch.zeros((num_frames, 0), dtype=bool).to(device)

            for frame_idx in range(num_frames):
                plt.figure(figsize=(15, 10))
                plt.imshow(frames[0, frame_idx].permute(1, 2, 0).cpu().numpy() / 255.0)
                # 原始点
                orig_points = original_vertices[frame_idx, :, :2].cpu().numpy()
                orig_visible = original_visible[frame_idx, :].cpu().numpy()
                plt.scatter(orig_points[orig_visible, 0], orig_points[orig_visible, 1],
                            c='green', s=10, alpha=0.5, label='Original Vertices')
                # 新增点
                frame_points = new_tracks_tensor[frame_idx, :, :2].cpu().numpy()
                visible_points = new_visible_tensor[frame_idx, :].cpu().numpy()
                plt.scatter(frame_points[visible_points, 0], frame_points[visible_points, 1],
                            c='red', s=10, alpha=0.5, label='New Vertices')
                plt.scatter(frame_points[~visible_points, 0], frame_points[~visible_points, 1],
                            c='blue', s=10, alpha=0.5, label='Invisible New Vertices')
                plt.title(f'All Vertices (Frame {frame_idx})')
                plt.legend()
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(args.output_dir, f"all_vertices_layer{layer_idx}_final_frame{frame_idx:04d}.png"))
                plt.close()
            output_video = os.path.join(args.output_dir, f'new_vertices_all_layer{layer_idx}_visualization.mp4')
            ffmpeg_cmd = [
                'ffmpeg',
                '-y',
                '-framerate', '12',
                '-pix_fmt', 'yuv420p',
                '-i', os.path.join(args.output_dir, f'all_vertices_layer{layer_idx}_final_frame%04d.png'),
                output_video
            ]
            subprocess.run(ffmpeg_cmd)

            original_vertices_list.append(original_vertices)
            original_visible_list.append(original_visible)
            new_vertices_list.append(new_tracks_tensor)
            new_visible_list.append(new_visible_tensor)

        else:
            print(f"Skipping layer {layer_idx}, saving original vertices only...")
            original_vertices_list.append(vertices_tracks)
            original_visible_list.append(visible)
            new_vertices_list.append(torch.zeros((num_frames,0, 2)).float().to(device))
            new_visible_list.append(torch.zeros((num_frames,0), dtype=bool).to(device))
            continue

    original_vertices_list = [v.cpu().numpy() for v in original_vertices_list]
    new_vertices_list = [v.cpu().numpy() for v in new_vertices_list]
    original_visible_list = [v.cpu().numpy() for v in original_visible_list]
    new_visible_list = [v.cpu().numpy() for v in new_visible_list]

   

    return original_vertices_list, new_vertices_list, original_visible_list, new_visible_list


def find_valid_neighbors(point, all_points, foreground_mask, visible_mask, h, frame_shape):
    """查找符合条件的邻近点
    
    Args:
        point: 目标点坐标 [x, y]
        all_points: 所有点的坐标 [N, 2]
        foreground_mask: 前景mask [H, W]
        visible_mask: 点的可见性 [N]
        h: 搜索半径
        frame_shape: 视频帧尺寸 [H, W]
    
    Returns:
        valid_neighbors: 符合条件的邻近点索引列表
    """
    from sklearn.neighbors import KDTree
    
    # 构建KD树
    tree = KDTree(all_points)
    indices, distances = tree.query_radius([point], r=h, return_distance=True)
    
    valid_neighbors = []
    valid_distances = []
    h, w = frame_shape
            
    for idx, dist in zip(indices, distances):
        neighbor = all_points[idx]
        
        # 将坐标转换为整数用于mask索引
        x = int(round(neighbor[0]))
        y = int(round(neighbor[1]))
        
        # 确保坐标在图像范围内
        if 0 <= x < w and 0 <= y < h:
            # 检查两个条件：
            # 1. 点不在前景mask中
            # 2. 点是visible的
            if not foreground_mask[y, x] and visible_mask[idx]:
                valid_neighbors.append(idx)
                valid_distances.append(dist)
                
    return valid_neighbors, valid_distances

def estimate_trajectory_with_valid_neighbors(point, all_points, all_trajectories, 
                                          foreground_mask, visible_mask, h_kd, h_sph, frame_shape):
    """使用符合条件的邻近点估计轨迹
    
    Args:
        point: 目标点坐标 [x, y]
        all_points: 所有点的坐标 [N, 2]
        all_trajectories: 所有点的轨迹 [N, 2]
        foreground_mask: 前景mask [H, W]
        visible_mask: 点的可见性 [N]
        h_kd: KD树搜索半径
        h_sph: SPH支持半径
        frame_shape: 视频帧尺寸 [H, W]
        
    Returns:
        estimated_pos: 估计的位置 [x, y] 或 None
    """
    from sklearn.neighbors import KDTree
    h, w = frame_shape
    
    # 预先筛选符合条件的点
    valid_mask = np.zeros(len(all_points), dtype=bool)
    for i, p in enumerate(all_points):
        x = int(round(p[0]))
        y = int(round(p[1]))
        if (0 <= x < w and 0 <= y < h and 
            not foreground_mask[y, x] and visible_mask[i]):
            valid_mask[i] = True
    
    # 只使用符合条件的点构建KD树
    valid_points = all_points[valid_mask]
    valid_trajectories = all_trajectories[valid_mask]
    
    if len(valid_points) == 0:
        return None
        
    # 构建KD树并搜索邻近点
    tree = KDTree(valid_points)
    indices, distances = tree.query_radius([point], r=h_kd, return_distance=True)
    indices = indices[0]
    distances = distances[0]
    
    if len(indices) == 0:
        return None
        
    # 计算权重和估计位置
    estimated_pos = np.zeros_like(valid_trajectories[0])
    all_weights = []
    
    for idx, dist in zip(indices, distances):
        weight = cubic_kernel(h_sph, dist, scale=min(h,w)/2)
        estimated_pos += weight * valid_trajectories[idx]
        all_weights.append(weight)

    if len(all_weights) > 0:
        total_weight = sum(all_weights)
        estimated_pos /= total_weight
        return estimated_pos
    else:
        return None

def inference(frames, query_points, query_frame,model):
    """使用CoTracker模型追踪点
    
    Args:
        frames: 视频帧 tensor (1,T,3,H,W)
        query_points: 需要追踪的点 tensor (B,N,3) 格式为(t,x,y)
        model: CoTracker模型
        
    Returns:
        tracks: 追踪结果 (N,T,2)
        visibility: 可见性 mask (N,T)
    """
    tracks, visibility = model(
        frames,
        queries=query_points,  # (B,N,3) format where each point is (t,x,y)
        backward_tracking=True,  # Enable tracking in both directions
        grid_query_frame=query_frame,  # Since we're using queries, this only affects internal grid
    )
    
    return tracks[0], visibility[0]  # Remove batch dimension


def visualize_triangles(vertices, in_mask_triangles, epoch, args, frame_idx, visible_list=None, frames_tensor=None):
    """可视化三角形网格并叠加在GT帧上

    与其他脚本中实现一致：优先使用 `gt_frames` 或 `frames_tensor` 作为背景，支持 per-layer 的三角数据（None 表示该层无三角形）。
    """
    global min_x_global, min_y_global

    # 兼容单层和多层输入
    if not isinstance(vertices, list):
        vertices = [vertices]
        in_mask_triangles = [in_mask_triangles]

    # 尝试获取背景帧（GT帧）
    gt_img = None
    if frames_tensor is not None:
        try:
            gt_img = frames_tensor[0, frame_idx].permute(1, 2, 0).cpu().numpy() / 255.0
        except Exception:
            gt_img = None
    else:
        if 'gt_frames' in globals():
            try:
                gt_img = gt_frames[frame_idx]
            except Exception:
                gt_img = None
        elif 'frames' in globals():
            try:
                gt_img = frames[0, frame_idx].permute(1, 2, 0).cpu().numpy() / 255.0
            except Exception:
                gt_img = None

    # 确保全局最小偏移存在，否则计算为0
    if 'min_x_global' not in globals() or 'min_y_global' not in globals():
        # 尝试从第一个层的顶点计算最小坐标
        try:
            first_verts = vertices[0].cpu().numpy()
            min_x = float(np.min(first_verts[:, 0])) if first_verts.size else 0.0
            min_y = float(np.min(first_verts[:, 1])) if first_verts.size else 0.0
        except Exception:
            min_x, min_y = 0.0, 0.0
        min_x_global = min_x
        min_y_global = min_y

    layer_idx = 0
    for verts_data, tri_data in zip(vertices, in_mask_triangles):
        figure, ax = plt.subplots(figsize=(10, 6))
        verts = verts_data.cpu()

        # 绘制背景（如果可用）
        if gt_img is not None:
            ax.imshow(gt_img)
        else:
            ax.set_facecolor((0.1, 0.1, 0.1))

        ax.axes.set_aspect("equal")
        # 根据是否有背景帧决定是否应用全局偏移
        if gt_img is not None:
            x_plot = verts[:, 0]
            y_plot = verts[:, 1]
        else:
            x_plot = verts[:, 0] + min_x_global
            y_plot = verts[:, 1] + min_y_global

        try:
            # 将边颜色设置为白色以提高对比
            ax.triplot(x_plot, y_plot, tri_data, color='white', linewidth=1.2, alpha=0.8)
        except Exception:
            pass

        if visible_list is not None and layer_idx < len(visible_list):
            try:
                visibility = visible_list[layer_idx][frame_idx, :].cpu()
                visible_mask = visibility == True
                invisible_mask = ~visible_mask

                if visible_mask.sum() > 0:
                    ax.scatter(x_plot[visible_mask], y_plot[visible_mask],
                               c='lime', s=4.0, alpha=1.0,
                               edgecolors='black', linewidth=0.5,
                               label='Visible')

                if invisible_mask.sum() > 0:
                    ax.scatter(x_plot[invisible_mask], y_plot[invisible_mask],
                               c='red', s=3.0, alpha=0.7,
                               edgecolors='black', linewidth=0.5,
                               label='Invisible')

                if visible_mask.sum() > 0 and invisible_mask.sum() > 0:
                    ax.legend(loc='upper right', fontsize=8)
            except Exception:
                ax.scatter(x_plot, y_plot,
                          c='cyan', s=3.5, alpha=0.9,
                          edgecolors='black', linewidth=0.5)
        else:
            ax.scatter(x_plot, y_plot,
                      c='cyan', s=3.5, alpha=0.9,
                      edgecolors='black', linewidth=0.5)

        plt.axis("off")
        output_dir = os.path.join(args.output_dir, f"triangles{epoch}layer{layer_idx}")
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.join(output_dir, f"frame{frame_idx:04d}.png")
        plt.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)
        plt.close()
        layer_idx += 1


def visualize_masks(frames_tensor, video_segments, frame_indices, args, obj_id=1):
    """可视化多帧的 mask（原始、膨胀、腐蚀），并保存到 output_dir/mask_viz

    frames_tensor: torch tensor (1,T,C,H,W)
    video_segments: dict mapping frame_idx -> {obj_id: mask}
    frame_indices: iterable of integers
    args: 包含输出目录、kernel 大小、iterations 等
    obj_id: 要可视化的目标 id（默认 1）
    """
    os.makedirs(os.path.join(args.output_dir, 'mask_viz'), exist_ok=True)
    k = args.mask_kernel_size if hasattr(args, 'mask_kernel_size') else 4
    iterations = args.mask_iterations if hasattr(args, 'mask_iterations') else 2
    kernel = np.ones((k, k), np.uint8)

    for frame_idx in frame_indices:
        try:
            frame_idx = int(frame_idx)
        except Exception:
            continue
        if frame_idx not in video_segments:
            print(f"Frame {frame_idx} not found in video_segments, skipping")
            continue

        if obj_id not in video_segments[frame_idx]:
            # 如果没有指定 obj_id，则尝试取第一个对象
            keys = list(video_segments[frame_idx].keys())
            if not keys:
                print(f"No objects for frame {frame_idx}, skipping")
                continue
            obj = keys[0]
        else:
            obj = obj_id

        mask = video_segments[frame_idx][obj].astype(np.uint8)
        dilated = cv2.dilate(mask, kernel, iterations=iterations)
        eroded = cv2.erode(mask, kernel, iterations=iterations)

        # 获取原始图像 (归一化)
        try:
            img = frames_tensor[0, frame_idx].permute(1, 2, 0).cpu().numpy() / 255.0
        except Exception:
            img = None

        # 绘图
        fig, axs = plt.subplots(1, 4, figsize=(20, 6))
        if img is not None:
            axs[0].imshow(img)
            axs[0].set_title(f"Frame {frame_idx} (RGB)")
        else:
            axs[0].imshow(np.zeros((args.img_h, args.img_w)), cmap='gray')
            axs[0].set_title(f"Frame {frame_idx} (no image)")

        axs[1].imshow(mask, cmap='gray')
        axs[1].set_title('Original Mask')
        axs[2].imshow(dilated, cmap='gray')
        axs[2].set_title(f'Dilated (k={k}, it={iterations})')
        axs[3].imshow(eroded, cmap='gray')
        axs[3].set_title(f'Eroded (k={k}, it={iterations})')

        for ax in axs:
            ax.axis('off')

        plt.tight_layout()
        out_file = os.path.join(args.output_dir, 'mask_viz', f'mask_frame{frame_idx:04d}.png')
        plt.savefig(out_file)
        plt.close()

        # 保存单独的 mask 图像：原始、膨胀、腐蚀
        try:
            out_orig = os.path.join(args.output_dir, 'mask_viz', f'mask_frame{frame_idx:04d}_mask.png')
            out_dil = os.path.join(args.output_dir, 'mask_viz', f'mask_frame{frame_idx:04d}_dilated.png')
            out_ero = os.path.join(args.output_dir, 'mask_viz', f'mask_frame{frame_idx:04d}_eroded.png')
            Image.fromarray((mask * 255).astype(np.uint8)).save(out_orig)
            Image.fromarray((dilated * 255).astype(np.uint8)).save(out_dil)
            Image.fromarray((eroded * 255).astype(np.uint8)).save(out_ero)
        except Exception:
            pass


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_path', type=str, default='./data/horsejump-low')
    parser.add_argument('--img_h', type=int, default=480)
    parser.add_argument('--img_w', type=int, default=854)
    parser.add_argument('--output_dir', type=str, default="./tracks",
                      help='Output directory for visualization and tracking results')
    parser.add_argument('--min_radius', type=int, default=30,
                      help='Minimum sampling radius for detecting low density regions')
    parser.add_argument('--mask_viz_frames', type=str, default='0,5,10',
                      help='Comma-separated frame indices to visualize masks (e.g. "0,5,10"). Empty string disables')
    parser.add_argument('--mask_kernel_size', type=int, default=5,
                      help='Kernel size for mask morphology (odd integer)')
    parser.add_argument('--mask_iterations', type=int, default=2,
                      help='Number of iterations for dilation/erosion')
    parser.add_argument('--sam2_config', type=str, default='configs/sam2.1/sam2.1_hiera_l.yaml',
                      help='SAM2 config name used by build_sam2_video_predictor')
    parser.add_argument('--sam2_checkpoint', type=str, default='./tools/sam2/checkpoints/sam2.1_hiera_large.pt',
                      help='Path to SAM2 checkpoint')
    parser.add_argument('--cotracker_checkpoint', type=str, default='./co-tracker/checkpoints/baseline_offline.pth',
                      help='Path to CoTracker checkpoint')
    parser.add_argument('--prompt_points', type=str,
                      default='300,280;250,300;280,250;300,200;310,220',
                      help='Semicolon-separated x,y positive points on first frame')
    parser.add_argument('--query_frames_layer0', type=str, default='7,12,21,29',
                      help='Comma-separated query frame indices for background layer')
    parser.add_argument('--query_frames_layer1', type=str, default='29,22,11',
                      help='Comma-separated query frame indices for foreground layer')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.device = device
    
    # 加载SAM2模型并获取视频分割结果
    from tools.sam2.sam2.build_sam import build_sam2_video_predictor
    import glob

    predictor = build_sam2_video_predictor(
        args.sam2_config,
        args.sam2_checkpoint,
        device=device
    )

    inference_state = predictor.init_state(video_path=args.video_path)

    
    # 添加点击点以获取前景对象
    ann_frame_idx = 0  # 第一帧
    ann_obj_id = 1  # 目标对象ID
    points = parse_points(args.prompt_points)

    labels = np.ones(len(points), dtype=np.int32)
    _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=ann_frame_idx,
        obj_id=ann_obj_id,
        points=points,
        labels=labels,
    )

    # 生成整个视频的分割结果
    print("Generating video segmentation...")
    video_segments = {}
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
        # 调整mask到目标尺寸
        video_segments[out_frame_idx] = {
            out_obj_id: cv2.resize(
                (out_mask_logits[i] > 0.0).cpu().numpy().squeeze().astype(np.float32), 
                (args.img_w, args.img_h), 
                interpolation=cv2.INTER_LINEAR
            ) > 0.5
            for i, out_obj_id in enumerate(out_obj_ids)
        }
    print("Video segmentation complete.")
    
    # 创建输出目录
    time_ = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    video_name = os.path.splitext(os.path.basename(args.video_path))[0]
    if args.output_dir == "./tracks":
        args.output_dir = os.path.join(args.output_dir, time_ + video_name)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载视频帧（从JPG目录）
    jpg_files = sorted(glob.glob(os.path.join(args.video_path, '*.jpg')))
    if not jpg_files:
        raise ValueError(f"No JPG files found in directory: {args.video_path}")
    
    video = []
    for jpg_file in tqdm(jpg_files, desc="Loading frames"):
        frame = cv2.imread(jpg_file)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (args.img_w, args.img_h), interpolation=cv2.INTER_LINEAR)
        video.append(frame)
    
    video = np.stack(video)
    frames = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float()
    frames = frames.to(device)  # [1,T,C,H,W]

    # 如果设置了要可视化的帧，则进行 mask 膨胀/腐蚀可视化
    try:
        mask_frame_list = [int(x) for x in args.mask_viz_frames.split(',') if x.strip()!=''] if getattr(args, 'mask_viz_frames', '') else []
    except Exception:
        mask_frame_list = []
    if mask_frame_list:
        visualize_masks(frames, video_segments, mask_frame_list, args, obj_id=1)

    # 加载本地CoTracker模型
    model = CoTrackerPredictor(
        checkpoint=args.cotracker_checkpoint,
        v2=False,  # 使用CoTracker++
        offline=True,  # 使用offline模式
        window_len=60  # offline模式下的window_len
    )
    model = model.to(device).eval()
    
    # 生成初始顶点
    initial_vertices_list = []
    # 第一层生成点 - 在膨胀mask外区域
    new_positions, _ = find_low_density_regions(np.array([]), (args.img_h, args.img_w), min_radius=args.min_radius)
    first_frame_mask = video_segments[0][1].astype(bool)
    kernel = np.ones((5,5), np.uint8)
    dilated_mask = cv2.dilate(first_frame_mask.astype(np.uint8), kernel, iterations=2)
    filtered_positions = []
    for pos in new_positions:
        x, y = int(round(pos[0])), int(round(pos[1]))
        if not dilated_mask[y, x]:  # 在膨胀mask外的点
            filtered_positions.append(pos)
    initial_vertices_list.append(np.array(filtered_positions) if filtered_positions else np.array([]))

    
    new_positions, _ = find_low_density_regions(np.array([]), (args.img_h, args.img_w), min_radius=14)
    filtered_positions = []
    for pos in new_positions:
        x, y = int(round(pos[0])), int(round(pos[1]))
        if first_frame_mask[y, x]:  # 在腐蚀后的mask内的点
            filtered_positions.append(pos)
    
    # 可视化腐蚀后的mask和膨胀mask
    plt.figure(figsize=(15, 10))
    plt.imshow(dilated_mask, cmap='gray')
    if filtered_positions:
        filtered_positions_np = np.array(filtered_positions)
        plt.scatter(filtered_positions_np[:, 0], filtered_positions_np[:, 1], c='red', s=10, alpha=0.5)
    plt.title('Dilated Mask with Initial Vertices - Layer 1')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'dilated_mask_with_vertices_layer1.png'))
    
    # 可视化腐蚀后的mask
    plt.figure(figsize=(15, 10))
    plt.imshow(first_frame_mask, cmap='gray')
    if filtered_positions:
        filtered_positions_np = np.array(filtered_positions)
        plt.scatter(filtered_positions_np[:, 0], filtered_positions_np[:, 1], c='red', s=10, alpha=0.5)
    plt.title('Eroded Mask with Initial Vertices - Layer 1')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'eroded_mask_with_vertices_layer1.png'))
    plt.close()
    initial_vertices_list.append(np.array(filtered_positions) if filtered_positions else np.array([]))
    
    # 可视化第一帧和初始顶点
    for layer_idx, vertices in enumerate(initial_vertices_list):
        plt.figure(figsize=(15, 10))
        plt.imshow(frames[0, 0].permute(1, 2, 0).cpu().numpy() / 255.0)  # 归一化到[0,1]范围
        plt.scatter(vertices[:, 0], vertices[:, 1], c='red', s=10, alpha=0.5)
        plt.title(f'Initial Vertices - Layer {layer_idx}')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f'initial_visualization_layer{layer_idx}.png'))
        plt.close()
    
    # 使用CoTracker追踪点
    with torch.no_grad():
        vertices_tracks_list = []
        visible_list = []
        for idx,vertices in enumerate(initial_vertices_list):
            # 准备query points - 添加batch维度并使用正确的坐标顺序
            query_points = torch.zeros((1, len(vertices), 3), device=device)  # 添加batch维度
            query_points[0, :, 0] = 0  # 时间维度 (t) - 从第一帧开始追踪
            query_points[0, :, 1:] = torch.tensor(vertices)[:, :2].to(device)  # 保持原有顺序 (x,y)
            
            # 获取追踪结果
            tracks, visibility = inference(frames, query_points, 0, model)
            if idx == 0:
                visibility = visibility > -100
            else:
                visibility = visibility > 0.3
            
            vertices_tracks_list.append(tracks.detach().float())
            visible_list.append(visibility)
    
    print(f"Loaded {len(vertices_tracks_list)} layers of vertices tracks")
    
    for layer_idx, (vertices_tracks, visible) in enumerate(zip(vertices_tracks_list, visible_list)):
        for frame_idx in range(frames.shape[1]):  # [1,T,C,H,W]
            frame_vertices = vertices_tracks[frame_idx, :, :2].cpu().numpy()
            frame_visible = visible[frame_idx, :].cpu().numpy()
        
            visible_vertices = frame_vertices[frame_visible]
    #         plt.figure(figsize=(15, 10))
    #         plt.imshow(frames[0, frame_idx].permute(1, 2, 0).cpu().numpy() / 255.0)  # 归一化到[0,1]范围
    #         plt.scatter(visible_vertices[:, 0], visible_vertices[:, 1], c='red', s=10, alpha=0.5)
    #         plt.title('Visible Vertices')
    #         plt.axis('off')
    #         plt.tight_layout()
    #         plt.savefig(os.path.join(args.output_dir, f'layer{layer_idx}_frame{frame_idx:04d}_visible_vertices.png'))
    # for layer_idx in range(len(vertices_tracks_list)):
    #     output_video = os.path.join(args.output_dir, f'layer{layer_idx}_{args.visible_th}_visible_vertices_final_visualization.mp4')
    #     ffmpeg_cmd = [
    #         'ffmpeg',
    #         '-y',
    #         '-framerate', '5',
    #         '-i', os.path.join(args.output_dir, f'layer{layer_idx}_frame%04d_visible_vertices.png'),
    #         '-c:v', 'libx264',
    #         '-pix_fmt', 'yuv420p',
    #         output_video
    #     ]
    #     subprocess.run(ffmpeg_cmd)
    # 生成新的追踪结果
    
    query_frames_list = [parse_int_list(args.query_frames_layer0), parse_int_list(args.query_frames_layer1)]
        

    # 处理并保存结果
    original_vertices_list, new_vertices_list, original_visible_list, new_visible_list = process_vertices(
        vertices_tracks_list,
        visible_list,
        frames,
        model,
        device,
        video_segments,
        args,
        query_frames_list=query_frames_list
    )

    # 统一三角形可视化（在所有点更新完成后执行）
    import matplotlib.tri as mtri

    # 合并每层的原始点与新增点，得到按层的 [T, N_layer, 2] 数据与可见性 [T, N_layer]
    combined_tracks_per_layer = []
    combined_vis_per_layer = []
    for ov, nv, ovv, nvv in zip(original_vertices_list, new_vertices_list, original_visible_list, new_visible_list):
        try:
            combined_tracks_per_layer.append(np.concatenate((ov, nv), axis=1))
        except Exception:
            if ov.size == 0 and nv.size == 0:
                combined_tracks_per_layer.append(np.zeros((len(ov), 0, 2)))
            elif ov.size == 0:
                combined_tracks_per_layer.append(nv)
            else:
                combined_tracks_per_layer.append(ov)

        try:
            combined_vis_per_layer.append(np.concatenate((ovv, nvv), axis=1))
        except Exception:
            if ovv.size == 0 and nvv.size == 0:
                combined_vis_per_layer.append(np.zeros((len(ovv), 0), dtype=bool))
            elif ovv.size == 0:
                combined_vis_per_layer.append(nvv)
            else:
                combined_vis_per_layer.append(ovv)

    # 将按层的 tracks/vis 拼接为全局的点集
    combined_tracks_all = np.concatenate([layer for layer in combined_tracks_per_layer], axis=1) if combined_tracks_per_layer else np.zeros((frames.shape[1], 0, 2))
    combined_vis_all = np.concatenate([layer for layer in combined_vis_per_layer], axis=1) if combined_vis_per_layer else np.zeros((frames.shape[1], 0), dtype=bool)

    # 只对 layer 1 进行三角剖分与可视化
    layer_to_viz = 1
    frames_to_viz = [0, 5]

    if len(combined_tracks_per_layer) <= layer_to_viz:
        print(f"Layer {layer_to_viz} not available, skipping triangle visualization")
    else:
        layer_tracks = combined_tracks_per_layer[layer_to_viz]
        layer_vis = combined_vis_per_layer[layer_to_viz]

        for frame_idx in frames_to_viz:
            if frame_idx >= frames.shape[1]:
                print(f"Skipping frame {frame_idx} (out of range)")
                continue

            pts = layer_tracks[frame_idx]
            vis_mask = layer_vis[frame_idx]
            if pts.shape[0] < 3:
                print(f"Not enough points for triangulation at layer {layer_to_viz} frame {frame_idx}")
                continue

            try:
                tri = mtri.Triangulation(pts[:, 0], pts[:, 1])
                tri_data = tri.triangles
                if tri_data is None or len(tri_data) == 0:
                    print(f"No triangles computed for layer {layer_to_viz} frame {frame_idx}")
                    continue

                verts_tensor = torch.from_numpy(pts).float()
                visible_tensor = torch.from_numpy(layer_vis).bool()

                # 可视化仅这一层的三角形
                visualize_triangles([verts_tensor], [tri_data], epoch=0, args=args, frame_idx=frame_idx, visible_list=[visible_tensor], frames_tensor=frames)
                print(f"Saved layer {layer_to_viz} triangle visualization for frame {frame_idx}")
            except Exception as e:
                print(f"Failed to compute/visualize triangles for layer {layer_to_viz} frame {frame_idx}: {e}")

    # 保存结果
    save_data = {
        'original_vertices_list': original_vertices_list,
        'new_vertices_list': new_vertices_list,
        'original_visible_list': original_visible_list,
        'new_visible_list': new_visible_list,
        'args': vars(args)
    }
    np.save(os.path.join(args.output_dir, 'vertices_tracks.npy'), save_data)
    print(f"Results saved to {args.output_dir}")
