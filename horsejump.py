import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "tools", "sam2"))

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import glob
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import mediapy as media
import matplotlib.pyplot as plt
import cv2
import PIL.Image
import time
import copy
from tqdm import tqdm
from util import to_pixel_samples, make_pixel, Embedding
from utils.tools import *
import subprocess
from scipy.ndimage import  binary_fill_holes
import argparse
from util import ShapeLayerX3, ShapeLayerX_MFN  # Import ShapeLayerX from util


def parse_points(points_str):
    pairs = [p.strip() for p in points_str.split(';') if p.strip()]
    points = []
    for pair in pairs:
        x_str, y_str = pair.split(',')
        points.append([float(x_str), float(y_str)])
    return np.array(points, dtype=np.float32)


def parse_int_list(values_str):
    return [int(v.strip()) for v in values_str.split(',') if v.strip()]


def preprocess_frames(frames):
    frames = frames.float()
    frames = frames / 255 * 2 - 1
    return frames


def postprocess_occlusions(occlusions, expected_dist):
  visibles = (1 - F.sigmoid(occlusions)) * (1 - F.sigmoid(expected_dist)) > 0.5
  return visibles

def inference(frames, query_points, model):
    frames = preprocess_frames(frames)
    query_points = query_points.float()
    frames, query_points = frames[None], query_points[None]
    outputs = model(frames, query_points)
    tracks, occlusions, expected_dist = (
      outputs['tracks'][0],
      outputs['occlusion'][0],
      outputs['expected_dist'][0],
    )

    # Binarize occlusions
    visibles = postprocess_occlusions(occlusions, expected_dist)
    return tracks, visibles



def convert_select_points_to_query_points(frame, points):
    points = np.stack(points)
    query_points = np.zeros(shape=(points.shape[0], 3), dtype=np.float32)
    query_points[:, 0] = frame
    query_points[:, 1] = points[:, 1]
    query_points[:, 2] = points[:, 0]
    return query_points


def make_convex_fore(mask, erosion_size=10):
    # 形态学闭合操作（填补小孔）
    kernel = np.ones((5, 5), np.uint8)  # 选择合适的结构元素大小
    closed_mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    # 填充空洞
    filled_mask = binary_fill_holes(closed_mask).astype(np.uint8)

    # 计算凸包
    contours, _ = cv2.findContours(filled_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    convex_hull = np.zeros_like(filled_mask)

    if contours:
        cv2.drawContours(convex_hull, contours, -1, (1), thickness=cv2.FILLED)

    # **添加腐蚀操作**
    erosion_kernel = np.ones((erosion_size, erosion_size), np.uint8)
    eroded_mask = cv2.erode(convex_hull, erosion_kernel, iterations=1)

    return eroded_mask


def process_single_frame(
        frame_idx, 
        frame_deformed_vertices_list,
        device, 
        video_segment, 
        gt_frame,
        args,
        visible_list=None,
        special_points_info=None,
        special_points_mapper=None,
        eval_mode=False,
        delete_mode=False,
        is_training=False):
    """Process a single frame's deformed points for ShapeLayer input."""
    from utils.tools import mesh_processX
    import cv2
    
    h, w = args.img_h, args.img_w
    global min_x_global, min_y_global, global_h, global_w,num_frames


    rgb_inmask_list = []
    coord_inmask_list = []
    pixel_vertices_list = []
    pixel_vertice_coords_list = []
    in_mask_triangles_list = []
    barycentric_coords_list = []
    masks = []
    
    # Prepare frame data
    gt = gt_frame
    if len(gt.shape) == 2:
        gt = gt.unsqueeze(dim=-1).repeat(1,1,3)
    if gt.shape[2] == 4:
        gt = gt[:, :, :3]
    gt = (gt/255).astype(np.float32)
    gt = torch.FloatTensor(gt).permute(2, 0, 1)[None].to(device)
    coord_c, rgb = to_pixel_samples(gt.contiguous())
    coord_c = coord_c.flip(-1)
    coord_i = None
    coord_c[:, 1] = coord_c[:, 1] * (h / global_h) - (min_y_global / global_h)
    coord_c[:, 0] = coord_c[:, 0] * (w / global_w) - (min_x_global / global_w)
    base_mask = video_segment[1]
    
    start_feature = 0
    start_vertice = 0
    # Process each layer
    for layer_idx , _ in enumerate(frame_deformed_vertices_list):
        if delete_mode and layer_idx != 0:
            continue
        if_dilate = layer_idx==1

        mask=~base_mask
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(((1-mask)*255).astype(np.uint8), kernel, iterations=3) / 255
        mask = (1 - mask).astype(np.uint8)
        
        # For layer 0, use the inverse of mask; for others, use mask as is
        if layer_idx == 0:
            if is_training:
                mask = 1-mask  # Invert mask for layer 0
                # kernel = np.ones((8, 8), np.uint8)
                # mask = cv2.dilate(mask, kernel, iterations=3)
            else:
                mask = 1-mask
            

        frame_deformed_vertices = frame_deformed_vertices_list[layer_idx]
        # Save the mask for this frame and layer
        mask_dir = "./test_mask/1"
        os.makedirs(mask_dir, exist_ok=True)
        mask_path = os.path.join(mask_dir, f"mask-{frame_idx}-layer{layer_idx}.png")
        cv2.imwrite(mask_path, mask.astype(np.uint8) * 255)
        
        base_mask_path = os.path.join(mask_dir, f"base_mask-{frame_idx}.png")
        cv2.imwrite(base_mask_path, base_mask.astype(np.uint8) * 255)
        
        if layer_idx == 0:
            # 获取当前可见点的边界
                vertices = frame_deformed_vertices_list[layer_idx]
                vertices_visibility = visible_list[layer_idx][frame_idx,:]
                visible_vertices = vertices[vertices_visibility]
                
                if len(visible_vertices) > 0:
                    visible_min_x = visible_vertices[:, 0].min()
                    visible_max_x = visible_vertices[:, 0].max()
                    min_y = visible_vertices[:, 1].min()
                    max_y = visible_vertices[:, 1].max()
                    
                    # 计算扩展边界
                    extend_min_x = visible_min_x -30
                    extend_max_x = visible_max_x +30
                    extend_min_y = min_y-20
                    extend_max_y = max_y+20

                    # 找到在扩展区域内的vertices
                    vertices_in_left_extend = (vertices[:, 0] >= extend_min_x) & (vertices[:, 0] < visible_min_x+2)
                    vertices_in_right_extend = (vertices[:, 0] > visible_max_x-2) & (vertices[:, 0] <= extend_max_x)
                    vertices_in_up_extend = (vertices[:, 1] >= extend_min_y) & (vertices[:, 1] < min_y+4)
                    vertices_in_down_extend = (vertices[:, 1] > max_y-4) & (vertices[:, 1] <= extend_max_y)
                    vertices_in_y_range = (vertices[:, 1] >= extend_min_y) & (vertices[:, 1] <= extend_max_y)
                    vertices_in_x_range = (vertices[:, 0] >= extend_min_x) & (vertices[:, 0] <= extend_max_x)
                    
                    # 修改扩展区域内的点的可见性
                    vertices_in_extendx = (vertices_in_left_extend | vertices_in_right_extend) & vertices_in_y_range
                    vertices_visibility[vertices_in_extendx] = True
                    vertices_in_extendy =(vertices_in_up_extend | vertices_in_down_extend) & vertices_in_x_range
                    vertices_visibility[vertices_in_extendy] = True
        else:
            vertices_visibility = visible_list[layer_idx][frame_idx,:]
        # 对于layer0，提供特殊点信息
        if layer_idx == 0 :    
            if delete_mode:
                from utils.tools import mesh_processX_delete
                processed_data = mesh_processX_delete(
                    frame_deformed_vertices,
                    mask,
                    rgb,
                    coord_c,
                    coord_i,
                    global_h, global_w,
                    start_vertice=start_vertice,
                    start_feature=start_feature,
                    out_dir=f"{args.output_dir}/masks/frame_{frame_idx}_layer_{layer_idx}",
                    mask_filter=False,
                    if_dilate=if_dilate,
                    visibles=vertices_visibility,
                    retriangle=True,
                    frame_idx=frame_idx/num_frames
                )
            else:
                processed_data = mesh_processX(
                    frame_deformed_vertices,
                    mask,
                    rgb,
                    coord_c,
                    coord_i,
                    global_h, global_w,
                    start_vertice=start_vertice,
                    start_feature=start_feature,
                    out_dir=f"{args.output_dir}/masks/frame_{frame_idx}_layer_{layer_idx}",
                    mask_filter=False,
                    if_dilate=if_dilate,
                    visibles=vertices_visibility,
                    retriangle=True,
                    frame_idx=frame_idx/num_frames)              
        else:
            processed_data = mesh_processX(
                frame_deformed_vertices,
                mask,
                rgb,
                coord_c,
                coord_i,
                global_h, global_w,
                start_vertice=start_vertice,
                start_feature=start_feature,
                out_dir=f"{args.output_dir}/masks/frame_{frame_idx}_layer_{layer_idx}",
                mask_filter=False,
                if_dilate=if_dilate,
                visibles=vertices_visibility,
                retriangle=True,
                frame_idx=frame_idx/num_frames
            )
        
        rgb_inmask_list.append(processed_data[1])
        coord_inmask_list.append(processed_data[5])
        pixel_vertices_list.append(processed_data[6])
        pixel_vertice_coords_list.append(processed_data[7])
        barycentric_coords_list.append(processed_data[8])
        in_mask_triangles_list.append(processed_data[4])
        masks.append(mask)
        start_feature =0
        start_vertice =0
        
        del processed_data

    # Get layer segment sizes
    layer_segs = [rgb.shape[0] for rgb in rgb_inmask_list]
    
    # Concatenate results and keep on GPU for immediate use
    frame_data_per_layer = []
    for i in range(len(rgb_inmask_list)):
        frame_data_per_layer.append([
            rgb_inmask_list[i],
            coord_inmask_list[i],
            pixel_vertices_list[i],
            pixel_vertice_coords_list[i],
            barycentric_coords_list[i],
            layer_segs[i],
            masks[i],
            in_mask_triangles_list[i]
        ])
    
    # Visualize coord_inmask
    # vis_inmask_coord_dir = os.path.join(args.output_dir, "vis_inmask_coord")
    # if vis_inmask_coord_dir:
    #     os.makedirs(vis_inmask_coord_dir, exist_ok=True)
    #     plt.figure(figsize=(8, 6))
    #     coord_inmask_np = frame_data[1].cpu().numpy()
    #     plt.scatter(coord_inmask_np[:, 0] * w, coord_inmask_np[:, 1] * h, s=1, c='blue', alpha=0.5)
    #     plt.title("Coord Inmask Visualization")
    #     plt.xlabel("X")
    #     plt.ylabel("Y")
    #     # plt.xlim(0, w)
    #     # plt.ylim(h, 0)  # Flip Y-axis to match image coordinates
    #     plt.axis('equal')
    #     plt.savefig(os.path.join(vis_inmask_coord_dir, f'frame_{frame_idx}.png'))
    #     plt.close()
    
    # Clean up intermediate lists and tensors
    del rgb_inmask_list, coord_inmask_list, pixel_vertices_list
    del barycentric_coords_list, coord_c, rgb, coord_i, gt

    return frame_data_per_layer


def compute_loss(pixel_colors_pred, rgb_inmask):
    """Compute loss between predicted colors and ground truth rgb_inmask."""
    loss = torch.mean((pixel_colors_pred - rgb_inmask) ** 2)
    return loss

def visualize_vertices(current_frame_vertices, frame_idx, epoch, args):
    """Visualize vertices positions for each layer."""
    h, w = args.img_h, args.img_w
    
    # 创建空白图像
    plt.figure(figsize=(12, 8))

    
    # 为每个layer的vertices使用不同颜色绘制点
    if frame_idx != -1:
        for layer_idx, vertices in enumerate(current_frame_vertices):
            vertices_cpu = vertices.cpu()  # 将tensor移到CPU
            plt.scatter(vertices_cpu[:,0], vertices_cpu[:,1], c=f'C{layer_idx}', 
                    s=10, alpha=0.5, label=f'Layer {layer_idx}')
    if frame_idx == -2:
        plt.title(f"Initial vertices positions")
    if frame_idx == -1:
        plt.title(f"vertices positions")
        vertices_cpu = current_frame_vertices.cpu()  # 将tensor移到CPU
        plt.scatter(vertices_cpu[:,0], vertices_cpu[:,1],
                s=10, alpha=0.5, label=f'Layer {-1}')

    plt.legend()
    plt.xlim(0, w)
    plt.ylim(h, 0)  # 翻转y轴以匹配图像坐标系
    plt.axis('equal')
    
    # 保存到单独的文件
    vertices_path = os.path.join(args.output_dir, f"vertice/frame{frame_idx:04d}epoch{epoch}.png")
    os.makedirs(os.path.dirname(vertices_path), exist_ok=True)
    plt.savefig(vertices_path)
    plt.close()

def visualize_results(frame_data, frame_idx, layer_idx,epoch, args, shapelayer_net):
    """Visualize prediction results for a single frame using mask-based visualization."""
    h, w = args.img_h, args.img_w
    device = args.device
    vis_image = torch.zeros((h*w, 3)).to(device)
    
    frame = torch.tensor(frame_idx / (num_frames - 1), device=device).float().view(1, 1).repeat(frame_data[layer_idx][2].shape[0], 1)
    # 使用单层数据进行预测, 并传入layer_idx参数
    layer_colors_pred = shapelayer_net(
        frame_data[layer_idx][2],  # pixel_vertices 
        frame_data[layer_idx][3],  # pixel_vertice_coords
        frame_data[layer_idx][1],  # coord_inmask
        frame_data[layer_idx][4], # barycentric_coords
        frame_idx=frame
    )
    
    # 使用mask将预测结果放到对应位置
    mask = frame_data[layer_idx][6]  # 获取当前层的mask
    vis_image[mask.flatten() == 0] = layer_colors_pred
    
    del layer_colors_pred
    # Move to CPU and convert to numpy with memory optimization
    vis_image_np = vis_image.cpu().detach().numpy().reshape(h, w, 3)
    
    # Save visualization
    results_path = os.path.join(args.output_dir, f"frame{frame_idx}result{layer_idx}/epoch{epoch}.png")

    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    plt.imsave(results_path, vis_image_np)
    if epoch==0:
        gt_frame_path = os.path.join(args.output_dir, f"frame{frame_idx}result{layer_idx}/gt.png")
        plt.imsave(gt_frame_path, gt_frames[frame_idx])

    
    del vis_image

def load_checkpoint(checkpoint_path, model):
    """Load checkpoint into model."""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

def init_shapelayerX(mapper, args):
    """Initialize ShapeLayerX network."""
    # Initialize ShapeLayerX with new format
    if args.use_mfn:
        print(f"use MFN model")
        net = ShapeLayerX_MFN(
            in_size=args.feat_dim,
            hidden_size=args.W,
            out_size=3,
            n_layers=args.D,
            n_layers_hidden=args.n_layers_hidden,
            feat_embed=args.feat_embed,
            multi_hidden=args.multi_hidden,
            use_relu=args.use_relu,
            feat_freq=args.feat_freq,
            mapper=mapper,
            input_scale=args.f_scale,
            bias=True,
            output_act=False,
        ).to(args.device)
    else:
        print(f"use ShapeLayerX model")
        net = ShapeLayerX3(
            feat_dim=args.feat_dim,
            D=args.D,
            W=args.W, 
            pos_embed=args.pos_embed,
            feat_embed=args.feat_embed,
            time_embed=args.time_embed,
            time_freq =args.time_freq,
            feat_freq=args.feat_freq,
            pos_freq=args.pos_freq,
            mapper=mapper
        ).to(args.device)
    
    # Load checkpoint if specified
    if hasattr(args, 'checkpoint_path') and args.checkpoint_path:
        net = load_checkpoint(args.checkpoint_path, net)
        print(f"Loaded checkpoint from {args.checkpoint_path}")
    
    return net

def save_checkpoints(shapelayer_net,epoch,args,model_type=''):
    """Save network checkpoints."""
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    save_path = os.path.join(args.checkpoint_dir, f"shapelayer_{model_type}_{epoch}.pth")

    torch.save({
        'model_state_dict': shapelayer_net.state_dict(),
        'epoch': epoch,
        'args': args.__dict__
    }, save_path)
    print(f"Saved {model_type} model checkpoint to {save_path}")

    
def visualize_triangles(vertices, in_mask_triangles, epoch, args, frame_idx, visible_list=None):
    # 如果只有一个layer，就直接处理它
    global min_x_global, min_y_global
    if not isinstance(vertices, list):
        vertices = [vertices]
        in_mask_triangles = [in_mask_triangles]
    
    layer_idx = 0
    for verts_data, tri_data in zip(vertices, in_mask_triangles):
        # 创建图像并设置大小
        figure, ax = plt.subplots(figsize=(10, 6))
        verts = verts_data.cpu()
        
        # 添加gt帧作为背景
        ax.imshow(gt_frames[frame_idx])
        
        # 绘制三角形网格并叠加在gt帧上 - 使用更深颜色和更粗的线条
        ax.axes.set_aspect("equal")
        size = [args.img_w, args.img_h]
        ax.triplot(verts[:, 0]+min_x_global, verts[:, 1]+min_y_global, tri_data, "r-", linewidth=1.2, alpha=0.8)
        
        # 如果有可见性信息，区分可见点和不可见点
        if visible_list is not None and layer_idx < len(visible_list):
            # 获取当前层当前帧的可见性信息
            visibility = visible_list[layer_idx][frame_idx, :].cpu()
            
            # 可见点和不可见点的坐标
            visible_mask = visibility == True
            invisible_mask = ~visible_mask
            
            # 绘制可见点
            if visible_mask.sum() > 0:
                ax.scatter(verts[visible_mask, 0]+min_x_global, 
                          verts[visible_mask, 1]+min_y_global, 
                          c='lime', s=4.0, alpha=1.0, 
                          edgecolors='black', linewidth=0.5,
                          label='Visible')
            
            # 绘制不可见点
            if invisible_mask.sum() > 0:
                ax.scatter(verts[invisible_mask, 0]+min_x_global, 
                          verts[invisible_mask, 1]+min_y_global, 
                          c='red', s=3.0, alpha=0.7, 
                          edgecolors='black', linewidth=0.5,
                          label='Invisible')
                
            # 添加图例
            if visible_mask.sum() > 0 and invisible_mask.sum() > 0:
                ax.legend(loc='upper right', fontsize=8)
        else:
            # 如果没有可见性信息，使用原来的方式绘制所有点
            ax.scatter(verts[:, 0]+min_x_global, verts[:, 1]+min_y_global, 
                      c='cyan', s=3.5, alpha=0.9, 
                      edgecolors='black', linewidth=0.5)
        
        plt.axis("off")
        output_dir = os.path.join(args.output_dir, f"triangles{epoch}layer{layer_idx}")
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.join(output_dir, f"frame{frame_idx:04d}.png")
        plt.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)
        plt.close()
        layer_idx += 1

def parse_args():
    """Parse command line arguments."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Track and optimize ShapeLayer")
    
    # Input/output paths
    parser.add_argument("--video_path", type=str, default="./data/horsejump-low", help="Path to input video")
    parser.add_argument("--output_dir", type=str, default="./output", help="Path to output directory")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Path to checkpoint directory")
    parser.add_argument("--mask_dir", type=str, default="./masks", help="Path to checkpoint directory")
    parser.add_argument("--vertices_tracks_path", type=str, default="./tracks/vertices_tracks.npy", help="Path to vertices_tracks.npy from add_vertices_horsejump.py")
    
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to specific checkpoint to load")
    parser.add_argument("--sam2_config", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml", help="SAM2 config name")
    parser.add_argument("--sam2_checkpoint", type=str, default="./tools/sam2/checkpoints/sam2.1_hiera_large.pt", help="Path to SAM2 checkpoint")
    parser.add_argument("--prompt_points", type=str, default="400,300;400,200;380,200", help="Semicolon-separated x,y positive points on first frame")

    # Network parameters
    parser.add_argument("--net_width", type=int, default=16, help="Network width for deform_network")
    parser.add_argument("--defor_depth", type=int, default=3, help="Network depth for deform_network")
    parser.add_argument("--posebase_pe", type=int, default=4, help="Position encoding dimension for deform_network")
    
    parser.add_argument("--feat_dim", type=int, default=128, help="Feature dimension for ShapeLayer")
    parser.add_argument("--D", type=int, default=16, help="Network depth for ShapeLayer")
    parser.add_argument("--W", type=int, default=128, help="Network width for ShapeLayer")
    parser.add_argument("--feat_embed", action="store_true", help="Whether to use position embedding")
    parser.add_argument("--feat_freq", type=int, default=11, help="Position encoding dimension for ShapeLayer")
    parser.add_argument("--pos_embed", action="store_true", help="Whether to use position embedding")
    parser.add_argument("--pos_freq", type=int, default=8, help="Position encoding dimension for ShapeLayer")
    parser.add_argument("--delete_mode", action="store_true", help="Whether to use position embedding")
    parser.add_argument("--time_embed", action="store_true", help="Whether to use time embedding")
    parser.add_argument("--time_freq", type=int, default=4, help="Time encoding dimension for ShapeLayer")    
    # Image dimensions
    parser.add_argument('--img_h', type=int, default=480, help='Size of the input image.')  # 原来是 480
    parser.add_argument('--img_w', type=int, default=854, help='Size of the input image.')  # 原来是 854
    
    # Training parameters
    parser.add_argument("--deform_lr", type=float, default=0.001, help="Learning rate for deform_network")
    parser.add_argument("--shapelayer_lr", type=float, default=0.001, help="Learning rate for ShapeLayer")
    parser.add_argument("--num_epochs", type=int, default=1000, help="Number of training epochs")
    parser.add_argument("--background_num_epochs", type=int, default=None, help="Background MSE training epochs; defaults to --num_epochs")
    parser.add_argument("--mse_fore_epochs", type=int, default=None, help="Foreground MSE warmup epochs; defaults to --num_epochs")
    parser.add_argument("--print_freq", type=int, default=50, help="Print frequency")
    
    # MFN related parameters
    parser.add_argument("--use_mfn", action="store_true", help="Whether to use multi fourier network")
    parser.add_argument("--multi_hidden", action="store_true", help="Whether to use multi hidden network")
    parser.add_argument("--n_layers_hidden", type=int, default=2, help="Network depth for multi hidden network")
    parser.add_argument("--use_relu", action="store_true", help="Whether to use relu")
    parser.add_argument("--f_scale", type=float, default=0.1, help="multi fourier network input scale")
    parser.add_argument("--vis_freq", type=int, default=500, help="Visualization frequency")
    parser.add_argument("--save_freq", type=int, default=500, help="Checkpoint saving frequency")
    parser.add_argument("--points_per_epoch", type=int, default=100000, help="Number of points to sample per epoch")

    # SDS (Score Distillation Sampling) foreground editing
    parser.add_argument("--enable_sds_foreground", action="store_true", help="Enable SDS optimization for foreground ShapeLayer")
    parser.add_argument("--sds_prompt", type=str, default="a jumping zebra", help="Text prompt used for SDS")
    parser.add_argument("--sds_negative_prompt", type=str, default="blurry, low quality, distorted", help="Negative prompt for SDS")
    parser.add_argument("--sds_model_name", type=str, default="runwayml/stable-diffusion-v1-5", help="Diffusion model for SDS")
    parser.add_argument("--sds_num_epochs", type=int, default=500, help="Number of SDS optimization steps")
    parser.add_argument("--sds_batch_frames", type=int, default=2, help="How many frames to optimize per SDS step")
    parser.add_argument("--sds_frame_indices", type=str, default="", help="Comma-separated frame indices used in SDS; empty means all frames")
    parser.add_argument("--sds_render_size", type=int, default=256, help="Render size fed to diffusion VAE")
    parser.add_argument("--sds_guidance_scale", type=float, default=50.0, help="Classifier-free guidance scale for SDS")
    parser.add_argument("--sds_timestep_low", type=int, default=50, help="Lower timestep bound for SDS noise sampling")
    parser.add_argument("--sds_timestep_high", type=int, default=950, help="Upper timestep bound for SDS noise sampling")
    parser.add_argument("--sds_timesteps", type=int, default=1000, help="Total diffusion timesteps")
    parser.add_argument("--sds_lr", type=float, default=5e-4, help="Learning rate for SDS foreground optimizer")
    parser.add_argument("--sds_crop_foreground", action="store_true", help="Crop around foreground mask before resizing for SDS")
    parser.add_argument("--sds_crop_padding", type=int, default=16, help="Padding (pixels) when foreground crop is enabled")
    parser.add_argument("--sds_bg_value", type=float, default=1.0, help="Background color for SDS render in [0, 1]")
    parser.add_argument("--sds_anchor_weight", type=float, default=0.0, help="Weight for keeping outputs close to pre-SDS model")
    parser.add_argument("--sds_log_freq", type=int, default=20, help="SDS loss logging frequency")
    parser.add_argument("--sds_use_xformers", action="store_true", help="Enable xformers in diffusion UNet during SDS")
    parser.add_argument("--sds_del_text_encoders", action="store_true", help="Delete text encoder/tokenizer after prompt embedding")

    args = parser.parse_args()

    # Keep backward compatibility with old --num_epochs behavior.
    if args.background_num_epochs is None:
        args.background_num_epochs = args.num_epochs
    if args.mse_fore_epochs is None:
        args.mse_fore_epochs = args.num_epochs

    return args



def sample_points_from_all_frames(all_frame_data, num_points, device, layer_weights=None):
    """
    从所有帧中采样点，支持为不同层设置不同的采样权重
    
    Args:
        all_frame_data: 所有帧的数据列表
        num_points: 总共要采样的点数
        device: 设备（如 'cuda' 或 'cpu'）
        layer_weights: 每个层的采样权重列表，如[0.7, 0.3]表示前景层采样70%的点
    
    Returns:
        sampled_data: 包含采样点的字典

    """
    sampled_data = {
        'rgb_inmask': [],
        'coord_inmask': [],
        'pixel_vertices': [],
        'pixel_vertice_coords': [],
        'barycentric_coords': [],
        'frame_indices': []
    }

    # 如果没有指定layer权重，则平均分配
    if layer_weights is None:
        num_layers = len(all_frame_data[0])  # 每帧数据中的层数
        layer_weights = [1.0 / num_layers] * num_layers
    
    # 标准化权重
    layer_weights = torch.tensor(layer_weights, device=device)
    layer_weights = layer_weights / layer_weights.sum()
    
    # 计算每层要采样的点数
    points_per_layer = (num_points * layer_weights).int()
    points_per_layer[-1] += num_points - points_per_layer.sum()  # 确保总数正确
    
    for layer_idx, layer_points in enumerate(points_per_layer):
        layer_total_points = 0
        layer_points_per_frame = []
        
        # 计算该层在所有帧中的总点数
        for frame_data in all_frame_data:
            layer_frame_points = frame_data[layer_idx][0].shape[0]
            layer_total_points += layer_frame_points
            layer_points_per_frame.append(layer_frame_points)
        
        # 对该层的每一帧采样
        for frame_idx, frame_data in enumerate(all_frame_data):
            layer_data = frame_data[layer_idx]  # 获取当前层的数据
            n_to_sample = int(layer_points * (layer_points_per_frame[frame_idx] / layer_total_points))
            
            if n_to_sample == 0:
                continue
                
            num_points_in_frame = layer_data[0].shape[0]
            if n_to_sample < num_points_in_frame:
                indices = torch.randperm(num_points_in_frame, device=device)[:n_to_sample]
            else:
                indices = torch.arange(num_points_in_frame, device=device)
            
            # 添加采样的点
            sampled_data['rgb_inmask'].append(layer_data[0][indices])
            sampled_data['coord_inmask'].append(layer_data[1][indices])
            sampled_data['pixel_vertices'].append(layer_data[2][indices])
            sampled_data['pixel_vertice_coords'].append(layer_data[3][indices])
            sampled_data['barycentric_coords'].append(layer_data[4][indices])
            sampled_data['frame_indices'].append(torch.full((indices.shape[0],), frame_idx, device=device))
    
    # 合并所有采样的点
    for key in sampled_data:
        sampled_data[key] = torch.cat(sampled_data[key], dim=0)
    
    return sampled_data
        
    

def visualize_sampled_points(sampled_data, pred_colors, epoch, args):
    """
    可视化来自不同帧的采样点
    
    Args:
        sampled_data: 采样的点数据
        pred_colors: 预测的颜色
        epoch: 当前训练轮次
        args: 参数
    """
    # 创建目录
    vis_dir = os.path.join(args.output_dir, f'points_vis/epoch_{epoch}')
    os.makedirs(vis_dir, exist_ok=True)
    
    # 选择最多8个不同的帧来可视化
    unique_frames = torch.unique(sampled_data['frame_indices']).cpu().numpy()
    unique_frames = unique_frames[:min(8, len(unique_frames))]
    
    plt.figure(figsize=(12, 8))
    
    for i, frame_idx in enumerate(unique_frames):
        # 获取当前帧的点
        mask = sampled_data['frame_indices'] == frame_idx
        frame_coords = sampled_data['coord_inmask'][mask].cpu().numpy()
        frame_colors = pred_colors[mask].detach().cpu().numpy()
        
        # 创建散点图
        plt.subplot(2, 4, i+1)
        plt.scatter(
            frame_coords[:, 0] * args.img_w, 
            frame_coords[:, 1] * args.img_h, 
            c=frame_colors, 
            s=5, 
            alpha=0.7
        )
        plt.title(f'Frame {frame_idx}')
        plt.xlim(0, args.img_w)
        plt.ylim(args.img_h, 0)  # 翻转y轴以匹配图像坐标
    
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, 'sampled_points.png'))
    plt.close()

def visualize_points_distribution(sampled_data, epoch, args):
    """
    可视化采样点在不同帧之间的分布
    
    Args:
        sampled_data: 采样的点数据
        epoch: 当前训练轮次
        args: 参数
    """
    # 创建目录
    vis_dir = os.path.join(args.output_dir, f'points_vis/epoch_{epoch}')
    os.makedirs(vis_dir, exist_ok=True)
    
    # 计算每帧的点数
    frame_indices = sampled_data['frame_indices'].cpu().numpy()
    frames, counts = np.unique(frame_indices, return_counts=True)
    
    # 创建柱状图
    plt.figure(figsize=(12, 6))
    plt.bar(frames, counts, width=0.6)
    plt.title('点采样分布')
    plt.xlabel('帧索引')
    plt.ylabel('点数')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # 添加数值标签
    for i, (frame, count) in enumerate(zip(frames, counts)):
        plt.text(frame, count + 5, str(count), ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, 'points_distribution.png'))
    plt.close()

def parse_optional_int_list(values_str):
    if values_str is None or values_str.strip() == "":
        return []
    return parse_int_list(values_str)


def build_sds_frame_pool(args, num_frames):
    frame_pool = parse_optional_int_list(args.sds_frame_indices)
    if not frame_pool:
        frame_pool = list(range(num_frames))
    frame_pool = sorted({idx for idx in frame_pool if 0 <= idx < num_frames})
    if not frame_pool:
        raise ValueError("No valid frame indices for SDS. Check --sds_frame_indices.")
    return frame_pool


def _crop_with_mask(image_bchw, mask_b1hw, padding):
    coords = torch.nonzero(mask_b1hw[0, 0] > 0.5, as_tuple=False)
    if coords.numel() == 0:
        return image_bchw, mask_b1hw

    y_min = int(max(coords[:, 0].min().item() - padding, 0))
    y_max = int(min(coords[:, 0].max().item() + padding + 1, image_bchw.shape[-2]))
    x_min = int(max(coords[:, 1].min().item() - padding, 0))
    x_max = int(min(coords[:, 1].max().item() + padding + 1, image_bchw.shape[-1]))

    return image_bchw[:, :, y_min:y_max, x_min:x_max], mask_b1hw[:, :, y_min:y_max, x_min:x_max]


def render_foreground_batch_for_sds(frame_indices, all_frame_data, shapelayer_net_fore, args):
    render_list = []
    total_frames = max(len(all_frame_data) - 1, 1)

    for frame_idx in frame_indices:
        frame_data = all_frame_data[frame_idx]
        fore_data = frame_data[1]
        num_fore_pixels = fore_data[2].shape[0]

        frame_feat = None
        if args.time_embed:
            frame_value = frame_idx / total_frames
            frame_feat = torch.full((num_fore_pixels, 1), frame_value, device=args.device)

        fore_colors_pred = shapelayer_net_fore(
            fore_data[2],
            fore_data[3],
            fore_data[1],
            fore_data[4],
            frame_idx=frame_feat,
        )

        fore_mask_np = fore_data[6]
        fore_mask = torch.from_numpy((fore_mask_np == 0).astype(np.float32)).to(args.device)

        composed = torch.full((args.img_h * args.img_w, 3), float(args.sds_bg_value), device=args.device)
        composed[fore_mask.reshape(-1) > 0.5] = fore_colors_pred
        composed = composed.reshape(args.img_h, args.img_w, 3).permute(2, 0, 1).unsqueeze(0)

        mask_b1hw = fore_mask.unsqueeze(0).unsqueeze(0)
        if args.sds_crop_foreground:
            composed, mask_b1hw = _crop_with_mask(composed, mask_b1hw, args.sds_crop_padding)

        composed = composed * mask_b1hw + (1.0 - mask_b1hw) * float(args.sds_bg_value)
        if composed.shape[-1] != args.sds_render_size or composed.shape[-2] != args.sds_render_size:
            composed = F.interpolate(
                composed,
                size=(args.sds_render_size, args.sds_render_size),
                mode="bilinear",
                align_corners=False,
            )

        render_list.append(composed.squeeze(0).clamp(0.0, 1.0))

    return torch.stack(render_list, dim=0)


def run_foreground_sds_refinement(shapelayer_net_fore, all_frame_data, args):
    if not args.enable_sds_foreground:
        return
    if args.sds_num_epochs <= 0:
        return

    if args.device.type != "cuda":
        raise RuntimeError("SDS refinement currently requires CUDA.")

    from losses import SDSConfig, SDSImageLoss

    sds_cfg = SDSConfig(
        model_name=args.sds_model_name,
        caption=args.sds_prompt,
        negative_prompt=args.sds_negative_prompt,
        timesteps=args.sds_timesteps,
        guidance_scale=args.sds_guidance_scale,
        sds_timestep_low=args.sds_timestep_low,
        sds_timestep_high=args.sds_timestep_high,
        use_xformers=args.sds_use_xformers,
        del_text_encoders=args.sds_del_text_encoders,
    )

    sds_loss = SDSImageLoss(sds_cfg, args.device)
    sds_optimizer = optim.Adam(shapelayer_net_fore.parameters(), lr=args.sds_lr)
    frame_pool = build_sds_frame_pool(args, len(all_frame_data))
    log_interval = max(args.sds_log_freq, 1)

    anchor_model = None
    if args.sds_anchor_weight > 0:
        anchor_model = copy.deepcopy(shapelayer_net_fore).to(args.device)
        anchor_model.eval()
        for param in anchor_model.parameters():
            param.requires_grad_(False)

    print(
        f"Start SDS refinement: steps={args.sds_num_epochs}, prompt={args.sds_prompt}, "
        f"frames={len(frame_pool)}"
    )

    for step in tqdm.tqdm(range(args.sds_num_epochs)):
        shapelayer_net_fore.train()
        sds_optimizer.zero_grad()

        batch_size = max(1, args.sds_batch_frames)
        replace = len(frame_pool) < batch_size
        batch_indices = np.random.choice(frame_pool, size=batch_size, replace=replace).tolist()

        x_sds = render_foreground_batch_for_sds(batch_indices, all_frame_data, shapelayer_net_fore, args)
        loss_sds = sds_loss(x_sds)
        total_loss = loss_sds

        anchor_loss = torch.tensor(0.0, device=args.device)
        if anchor_model is not None:
            with torch.no_grad():
                x_anchor = render_foreground_batch_for_sds(batch_indices, all_frame_data, anchor_model, args)
            anchor_loss = F.mse_loss(x_sds, x_anchor)
            total_loss = total_loss + args.sds_anchor_weight * anchor_loss

        if not torch.isfinite(total_loss):
            print(f"Warning: Invalid SDS loss at step {step}, skipping.")
            continue

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(shapelayer_net_fore.parameters(), max_norm=1.0)
        sds_optimizer.step()

        if step % log_interval == 0 or step == args.sds_num_epochs - 1:
            print(
                f"SDS Refinement - Step {step}, total: {total_loss.item():.6f}, "
                f"sds: {loss_sds.item():.6f}, anchor: {anchor_loss.item():.6f}"
            )


if __name__ == '__main__':
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.device = device
    #debug
    args.feat_embed = True
    h,w = args.img_h, args.img_w
    # Create timestamped output directories
    time_ = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    video_name = os.path.splitext(os.path.basename(args.video_path))[0]
    video_dir = args.video_path
    
    if args.output_dir == "./output":  # If using default output dir
        args.output_dir = os.path.join('./output', time_ + video_name)
    if args.checkpoint_dir == "./checkpoints":  # If using default checkpoint dir
        args.checkpoint_dir = os.path.join(args.output_dir, 'checkpoints')
    if args.mask_dir == "./masks":  
        args.mask_dir = os.path.join(args.output_dir, 'masks')
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.mask_dir, exist_ok=True)
    
    # Save run configuration
    with open(os.path.join(args.output_dir, 'config.txt'), 'w') as f:
        for arg in vars(args):
            f.write(f'{arg}: {getattr(args, arg)}\n')


     # Load jpg frames from directory instead of video
    image_files = sorted(glob.glob(os.path.join(args.video_path, "*.jpg")))
    print(image_files)
    gt_frames = []
    for img_path in image_files:
        img = PIL.Image.open(img_path).convert("RGB")
        img = img.resize((args.img_w, args.img_h), PIL.Image.BILINEAR)
        img_np = np.array(img)
        gt_frames.append(img_np)
    gt_frames = np.stack(gt_frames, axis=0)
    # Load SAM2 predictor and get video segments
    from tools.sam2.sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(
        args.sam2_config,
        args.sam2_checkpoint,
        device=device
    )

    # Set up video segmentation
    inference_state = predictor.init_state(video_path=video_dir)
    
    ann_frame_idx = 0  # the frame index we interact with
    ann_obj_id = 1 # give a unique id to each object we interact with (it can be any integers)
    # Let's add a positive click at (x, y) = (210, 350) to get started
    points = parse_points(args.prompt_points)
    # for labels, `1` means positive click and `0` means negative click
    labels = np.ones(len(points), dtype=np.int32)
    _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=ann_frame_idx,
        obj_id=ann_obj_id,
        points=points,
        labels=labels,
    )
    # run propagation throughout the video and collect the results in a dict
    video_segments = {}  # video_segments contains the per-frame segmentation results
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
        # 将mask调整到目标尺寸
        video_segments[out_frame_idx] = {
            out_obj_id: cv2.resize(
                (out_mask_logits[i] > 0.0).cpu().numpy().squeeze().astype(np.float32), 
                (args.img_w, args.img_h), 
                interpolation=cv2.INTER_LINEAR
            ) > 0.5
            for i, out_obj_id in enumerate(out_obj_ids)
        }

    num_frames = gt_frames.shape[0]
    

    results = np.load(args.vertices_tracks_path, allow_pickle=True).item()
    original_vertices_list = results['original_vertices_list']
    new_vertices_list = results['new_vertices_list']
    original_visible_list = results['original_visible_list']
    new_visible_list = results['new_visible_list']
    # Layer 1: Combine original and new vertices
    tracks = np.concatenate((original_vertices_list[0], new_vertices_list[0]), axis=1)
    visibles = np.concatenate((original_visible_list[0], new_visible_list[0]), axis=1)
    start_vertice = 0  # First layer starts at 0
    vertices_tracks_list = []
    visible_list = []
    vertices_tracks_list.append(torch.tensor(tracks).to(device))
    visible_list.append(torch.tensor(visibles).to(device))

    # Layer 2: Use first layer's total vertices as start_vertice
    tracks = np.concatenate((original_vertices_list[1], new_vertices_list[1]), axis=1)
    visibles = np.concatenate((original_visible_list[1], new_visible_list[1]), axis=1)
    start_vertice = vertices_tracks_list[0].shape[1]  # Set start_vertice for second layer
    vertices_tracks_list.append(torch.tensor(tracks).to(device))
    visible_list.append(torch.tensor(visibles).to(device))
    
    total_vertices = sum([vertices.shape[1] for vertices in vertices_tracks_list])

    background_mapper = {i:i for i in range(start_vertice)}
    foreground_mapper = {i:i for i in range(tracks.shape[1])}

    # ====== 模仿outpainting.py的全局坐标体系转换 ======
    print("处理顶点坐标系统（模仿outpainting.py）...")
    # 计算所有layer所有帧的全局最小/最大x/y
    min_x_global = min([vertices[:,:,0].min().item() for vertices in vertices_tracks_list])
    min_y_global = min([vertices[:,:,1].min().item() for vertices in vertices_tracks_list])
    max_x_global = max([vertices[:,:,0].max().item() for vertices in vertices_tracks_list])
    max_y_global = max([vertices[:,:,1].max().item() for vertices in vertices_tracks_list])
    print(f"全局 min_x: {min_x_global}, min_y: {min_y_global}")
    print(f"全局 max_x: {max_x_global}, max_y: {max_y_global}")

    # 重新计算 h, w 以匹配 mask/vertices 的最大范围
    global_h = int(np.ceil(max_y_global - min_y_global))
    global_w = int(np.ceil(max_x_global - min_x_global))
    print(f"全局图像尺寸: {global_w}x{global_h}")

    # 所有layer统一减去全局最小值
    for i in range(len(vertices_tracks_list)):
        vertices_tracks_list[i][:,:,0] = vertices_tracks_list[i][:,:,0] - min_x_global
        vertices_tracks_list[i][:,:,1] = vertices_tracks_list[i][:,:,1] - min_y_global
        print(f"Layer {i} - 坐标已统一调整")

    
    shapelayer_net_back = ShapeLayerX3(
            feat_dim=128,
            D=8,
            W=256,
            feat_embed=True,
            time_embed=args.time_embed,
            pos_embed=True,
            pos_freq=8,
            time_freq=4,
            feat_freq=8,
            mapper=background_mapper,
            grid_size=32,
            vertices_coords=vertices_tracks_list[0][0] / torch.tensor([global_w, global_h], device=device)
        ).to(args.device)
    
    shapelayer_net_fore = ShapeLayerX3(
            feat_dim=128,
            D=8,
            W=256,
            feat_embed=True,
            time_embed=args.time_embed,
            pos_embed=True,
            pos_freq=8,
            time_freq =4,
            feat_freq=12,
            mapper=foreground_mapper,
            grid_size=8,
            vertices_coords=vertices_tracks_list[1][0]/ torch.tensor([global_w, global_h], device=device)
        ).to(args.device)
    
    # Pre-process all frames for training
    print("Pre-processing all frames...")
    all_frame_data = []
    for frame_idx in tqdm.tqdm(range(num_frames)):
        frame_deformed_vertices_list = [vertices_tracks[frame_idx,:,:] for vertices_tracks in vertices_tracks_list]
        frame_data = process_single_frame(
            frame_idx,
            frame_deformed_vertices_list,
            device,
            video_segments[frame_idx],
            gt_frames[frame_idx],
            args,
            visible_list=visible_list,
            is_training=True
        )
        all_frame_data.append(frame_data)
        torch.cuda.empty_cache()
        
    for frame_idx in range(num_frames):
        frame_data = all_frame_data[frame_idx]
        current_frame_vertices= [vertices_tracks[frame_idx,:,:] for vertices_tracks in vertices_tracks_list]
        visualize_vertices(current_frame_vertices, frame_idx, 0, args)
        # visualize_triangles(current_frame_vertices, frame_data[7], 0, args, frame_idx,visible_list=visible_list)
    # Set up optimizer
    shapelayer_optimizer_back = optim.Adam(shapelayer_net_back.parameters(), lr=0.001)
    shapelayer_optimizer_fore = optim.Adam(shapelayer_net_fore.parameters(), lr=0.001)

# 添加学习率调度器,在3000轮后将lr降为原来的0.1倍
    scheduler_back = optim.lr_scheduler.StepLR(shapelayer_optimizer_back, step_size=3000, gamma=0.2)
    scheduler_fore = optim.lr_scheduler.StepLR(shapelayer_optimizer_fore, step_size=3000, gamma=0.2)
    
   
    points_per_epoch = args.points_per_epoch  # 每轮采样的点数

    
    print(f"开始背景层 MSE 训练（{args.background_num_epochs} epochs）...")
    for epoch in tqdm.tqdm(range(args.background_num_epochs)):
        torch.set_grad_enabled(True)
        epoch_loss = 0  # 仅用于记录，不参与计算
        sampled_data = sample_points_from_all_frames(all_frame_data, points_per_epoch, device,layer_weights=[1,0])
                # 前向传播和反向传播
        shapelayer_optimizer_back.zero_grad()
            
        if args.time_embed:
            # 归一化时间到[0, 1]
            frame = sampled_data['frame_indices'][:, None].float() / (len(all_frame_data) - 1)
        else:
            # 如果不使用时间嵌入，则不需要归一化时间
            frame = None                
        # 使用采样的点进行前向传播
        pixel_colors_pred = shapelayer_net_back(
            sampled_data['pixel_vertices'],
            sampled_data['pixel_vertice_coords'],
            sampled_data['coord_inmask'],
            sampled_data['barycentric_coords'],
            frame_idx=frame
        )
        
        # 计算损失
        if not (torch.isnan(pixel_colors_pred).any() or torch.isinf(pixel_colors_pred).any()):
            loss = compute_loss(pixel_colors_pred, sampled_data['rgb_inmask'])
            
            if not (torch.isnan(loss) or torch.isinf(loss)):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(shapelayer_net_back.parameters(), max_norm=1.0)
                shapelayer_optimizer_back.step()
                
                epoch_loss = loss.item()

            else:
                print(f"Warning: Invalid loss detected in epoch {epoch}")
        else:
            print(f"Warning: Invalid predictions detected in epoch {epoch}")
        
    
        del pixel_colors_pred, sampled_data
        if 'loss' in locals():
            del loss
            
        epoch_psnr = 10 * math.log10(1 / epoch_loss)
        # 打印每轮的平均loss
        if epoch % args.print_freq == 0:
            print(f"Background Training - Epoch {epoch}, Loss: {epoch_loss:.6f}")
            print(f"Background Training - Epoch {epoch}, PSNR: {epoch_psnr:.2f} dB")


        # 保存背景网络checkpoint
        if epoch % args.save_freq == 0:
            save_checkpoints(shapelayer_net_back, epoch, args, model_type='background')

        # 可视化完整帧结果
        if epoch % args.vis_freq == 0:
            with torch.no_grad():
                for frame_idx in [0, 8]:  # 只对部分帧进行可视化
                    frame_data = all_frame_data[frame_idx]
                    current_frame_vertices = [vertices_tracks[frame_idx,:,:] for vertices_tracks in vertices_tracks_list]
                    
                    
                    visualize_results(frame_data, frame_idx, 0,epoch, args, shapelayer_net_back)
                    
                    torch.cuda.empty_cache()

        if epoch % 1000 == 0:
                # 打印当前学习率
                print(f"Current learning rate - Background: {scheduler_back.get_last_lr()[0]:.6f}, Foreground: {scheduler_fore.get_last_lr()[0]:.6f}")
                # 保存checkpoints

        # 更新学习率
        scheduler_back.step()

    print(f"开始前景层 MSE 预热训练（{args.mse_fore_epochs} epochs）...")
    for epoch in tqdm.tqdm(range(args.mse_fore_epochs)):
        torch.set_grad_enabled(True)
        epoch_loss = 0  # 仅用于记录，不参与计算
        sampled_data = sample_points_from_all_frames(all_frame_data, points_per_epoch, device,layer_weights=[0,1])
                # 前向传播和反向传播
        shapelayer_optimizer_fore.zero_grad()
            
        if args.time_embed:
            # 归一化时间到[0, 1]
            frame = sampled_data['frame_indices'][:, None].float() / (len(all_frame_data) - 1)
        else:
            # 如果不使用时间嵌入，则不需要归一化时间
            frame = None                
        # 使用采样的点进行前向传播
        pixel_colors_pred = shapelayer_net_fore(
            sampled_data['pixel_vertices'],
            sampled_data['pixel_vertice_coords'],
            sampled_data['coord_inmask'],
            sampled_data['barycentric_coords'],
            frame_idx=frame
        )
        
        # 计算损失
        if not (torch.isnan(pixel_colors_pred).any() or torch.isinf(pixel_colors_pred).any()):
            loss = compute_loss(pixel_colors_pred, sampled_data['rgb_inmask'])
            
            if not (torch.isnan(loss) or torch.isinf(loss)):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(shapelayer_net_fore.parameters(), max_norm=1.0)
                shapelayer_optimizer_fore.step()
                
                epoch_loss = loss.item()

            else:
                print(f"Warning: Invalid loss detected in epoch {epoch}")
        else:
            print(f"Warning: Invalid predictions detected in epoch {epoch}")
        
    
        del pixel_colors_pred, sampled_data
        if 'loss' in locals():
            del loss
            
        epoch_psnr = 10 * math.log10(1 / epoch_loss)
        # 打印每轮的平均loss
        if epoch % args.print_freq == 0:
            print(f"Foreground Training - Epoch {epoch}, Loss: {epoch_loss:.6f}")
            print(f"Foreground Training - Epoch {epoch}, PSNR: {epoch_psnr:.2f} dB")

        # 保存前景网络checkpoint
        if epoch % args.save_freq == 0:
            save_checkpoints(shapelayer_net_fore, epoch, args, model_type='foreground')

        # 可视化完整帧结果
        if epoch % args.vis_freq == 0:
            with torch.no_grad():
                for frame_idx in [0, 8]:  # 只对部分帧进行可视化
                    frame_data = all_frame_data[frame_idx]
                    current_frame_vertices = [vertices_tracks[frame_idx,:,:] for vertices_tracks in vertices_tracks_list]
                    
                    
                    visualize_results(frame_data, frame_idx, 1,epoch, args, shapelayer_net_fore)
                    
                    torch.cuda.empty_cache()
        
        scheduler_fore.step()

    run_foreground_sds_refinement(shapelayer_net_fore, all_frame_data, args)
    if args.enable_sds_foreground:
        save_checkpoints(
            shapelayer_net_fore,
            args.mse_fore_epochs + args.sds_num_epochs,
            args,
            model_type='foreground_sds'
        )

    print("Generating final visualization video...")
    final_frames_dir = os.path.join(args.output_dir, 'final_frames')
    os.makedirs(final_frames_dir, exist_ok=True)
    
    with torch.no_grad():
        for frame_idx in tqdm.tqdm(range(num_frames)):
            frame_deformed_vertices_list = [vertices_tracks[frame_idx,:,:] for vertices_tracks in vertices_tracks_list]
            frame_data = process_single_frame(
                frame_idx,
                frame_deformed_vertices_list,
                device,
                video_segments[frame_idx],
                gt_frames[frame_idx],
                args,
                visible_list=visible_list,
                delete_mode=args.delete_mode)
        
            
    
            # Save frame visualization
            frame_path = os.path.join(final_frames_dir, f'frame_{frame_idx:04d}.png')
            h, w = args.img_h, args.img_w
            vis_image = torch.zeros((h*w, 3)).to(device)

            frame = torch.tensor(frame_idx / (num_frames - 1), device=device).float().view(1, 1).repeat(w*h, 1)

            layer_colors_pred = shapelayer_net_back(
                frame_data[0][2],  # pixel_vertices 
                frame_data[0][3],  # pixel_vertice_coords
                frame_data[0][1],  # coord_inmask
                frame_data[0][4], # barycentric_coords 
                frame_idx=None  # 为每层传入对应大小的时间特征
            
            )
            

            mask = frame_data[0][6]  # 获取当前层的mask
            vis_image[mask.flatten() == 0] = layer_colors_pred
            
            del layer_colors_pred

            layer_colors_pred = shapelayer_net_fore(
                frame_data[1][2],  # pixel_vertices 
                frame_data[1][3],  # pixel_vertice_coords
                frame_data[1][1],  # coord_inmask
                frame_data[1][4], # barycentric_coords 
                frame_idx=frame[:frame_data[1][2].shape[0]]  # 为每层传入对应大小的时间特征
            
            )

            mask= frame_data[1][6]  # 获取当前层的mask
            vis_image[mask.flatten() == 0] = layer_colors_pred

            del layer_colors_pred

            # Save RGB visualization
            vis_image_np = vis_image.cpu().detach().numpy().reshape(h, w, 3)
            plt.imsave(frame_path, vis_image_np)
            
            del frame_data,vis_image, vis_image_np
            torch.cuda.empty_cache()

        # Create final videos using ffmpeg
        output_video = os.path.join(args.output_dir, 'final_visualization.mp4')
        
        # Command for rendered frames video
        ffmpeg_cmd = [
            'ffmpeg',
            '-y',
            '-framerate', '12',
            '-i', os.path.join(final_frames_dir, 'frame_%04d.png'),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            output_video
        ]
        
        subprocess.run(ffmpeg_cmd)
