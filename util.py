import os
import tqdm
import time
import math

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
# from DiffVG.pydiffvg import svg_to_scene

from svglib.svg import SVG

from PIL import Image
import triangle as tr
import shapely.geometry as geo

def map_to_initcolorX(point_idx, mapper):
    keys = torch.tensor(list(mapper.keys()), dtype=torch.long)
    values = torch.tensor(list(mapper.values()), dtype=torch.long)
    
    # 创建一个默认值为 -1 的结果张量
    mapped_values = torch.full_like(point_idx, -1, dtype=torch.long)
    
    # 遍历 keys，将匹配的索引替换为对应的 values
    for key, value in zip(keys, values):
        mapped_values = torch.where(point_idx == key, value, mapped_values)
    
    return mapped_values
    
def compute_psnr(mse):
    psnr = 10 * math.log10(1.0 / mse)
    return psnr

def vis_hull_result(pixel_colors_pred, mask_all, segs, out_dir):
    layers = len(mask_all)
    h,w = mask_all[0].shape
    start = 0
    for i in range(layers):
        mask_i = mask_all[i].flatten()
        pixel_colors_pred_i = pixel_colors_pred[start:start+segs[i]]
        start += segs[i]
        
        vis_image_i = np.zeros((h*w,3))
        vis_image_i[mask_i==0] = pixel_colors_pred_i
        PIL.Image.fromarray((vis_image_i*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f"optimized_layer{i}.png"))
    
def vis_inmask_result(pixel_colors_pred, mask_all, segs, device):
    layers = len(mask_all)
    h,w = mask_all[0].shape
    vis_image = torch.zeros((h*w,3)).to(device)
    start = 0
    for i in range(layers):
        # print(i, segs[i])
        mask = torch.tensor(mask_all[i].flatten()).to(device)
        pixel_colors_pred_i = pixel_colors_pred[start:start+segs[i]]
        start += segs[i]
        vis_image[mask==0] = pixel_colors_pred_i#.cpu().detach().numpy()
        
    return vis_image

def vis_inmask_resultX(pixel_colors_pred, mask_all, segs_intra, segs_inter, device):
    num_imgs = len(mask_all)
    h,w = mask_all[0][0].shape
    vis_image = torch.zeros((num_imgs, h*w,3)).to(device)
    start = 0
    print(segs_intra, segs_inter)
    print(pixel_colors_pred.shape)
    for i in range(num_imgs):
        print(i, start)
        layers = len(mask_all[i])
        for j in range(layers):
            mask = torch.tensor(mask_all[i][j].flatten()).to(device)
            pixel_colors_pred_i = pixel_colors_pred[start:start+segs_intra[i][j]]
            start += segs_intra[i][j]
            print(vis_image.shape, vis_image[i].shape, vis_image[i][mask==0].shape, pixel_colors_pred_i.shape)
            vis_image[i][mask==0] = pixel_colors_pred_i#.cpu().detach().numpy()
        # start += segs_inter[i]
        
    return vis_image
    
def save_images_as_video(image_sequence, output_file, h,w, fps=30):
    """
    将图像序列保存为视频
    :param image_sequence: PIL.Image 的图像列表
    :param output_file: 保存的视频文件路径
    :param fps: 视频帧率
    """
    # 获取图像的宽度和高度
    # print(len(image_sequence), image_sequence[0].shape)
    frame_size = (h,w)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 指定 MP4 编码
    video_writer = cv2.VideoWriter(output_file, fourcc, fps, frame_size)

    # 将每一帧写入视频
    for img in image_sequence:
        # 将 PIL.Image 转换为 NumPy 数组，并将颜色通道从 RGB 转换为 BGR（OpenCV 使用 BGR 格式）
        frame = np.array(img).reshape(h,w,3)*255
        # print(frame.shape)
        frame = frame.astype(np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame)

    video_writer.release()

def compute_polygon_area(points):
    """计算多边形的面积"""
    n = len(points)
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]  # 下一个点
        area += (x1 * y2) - (x2 * y1)
    return area / 2.0

def normalize(v):
    """
    归一化向量
    """
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm

def compute_normal(tangent, is_clockwise):
    """
    计算法向量，基于切线向量和曲线方向
    - 如果曲线是顺时针方向绘制的，则法向量向外（右手法则）
    - 如果曲线是逆时针方向绘制的，则法向量向内
    """
    if is_clockwise:
        # 顺时针，法向量为 (-y, x)
        normal = np.array([tangent[1], -tangent[0]])
    else:
        # 逆时针，法向量为 (y, -x)
        normal = np.array([-tangent[1], tangent[0]])
    return torch.from_numpy(normalize(normal))

def clip_to_image_bounds(point, img_shape):
        return np.clip(point, [0, 0], [img_shape[1]-1, img_shape[0]-1])
    
def sample_color(image, point, normal, sample_distance=2):
    """
    根据法向量方向，采样内外颜色
    point: 控制点坐标 (x, y)
    normal: 法向量 (nx, ny)
    """
    # 法向量的内外两侧的采样点
    internal_point = point + sample_distance * normal  # 内部
    external_point = point - sample_distance * normal  # 外部

    # 图像边界检查
    internal_point = clip_to_image_bounds(internal_point, image.shape)
    external_point = clip_to_image_bounds(external_point, image.shape)

    # 采样颜色
    internal_color = image[int(internal_point[1]), int(internal_point[0])] # / 255.0
    external_color = image[int(external_point[1]), int(external_point[0])] # / 255.0

    return internal_color, external_color

class Embedding(nn.Module):
    def __init__(self, N_freqs, logscale=True):
        """
        Defines a function that embeds x to (x, sin(2^k x), cos(2^k x), ...)
        in_channels: number of input channels (3 for both xyz and direction)
        """
        super(Embedding, self).__init__()
        self.N_freqs = N_freqs
        # self.in_channels = in_channels
        self.funcs = [torch.sin, torch.cos]
        # self.out_channels = in_channels*(len(self.funcs)*N_freqs+1)

        if logscale:
            self.freq_bands = 2**torch.linspace(0, N_freqs-1, N_freqs)
        else:
            self.freq_bands = torch.linspace(1, 2**(N_freqs-1), N_freqs)

    def forward(self, x):
        """
        Embeds x to (x, sin(2^k x), cos(2^k x), ...) 
        Different from the paper, "x" is also in the output
        See https://github.com/bmild/nerf/issues/12

        Inputs:
            x: (B, self.in_channels)

        Outputs:
            out: (B, self.out_channels)
        """
        out = [x]
        for freq in self.freq_bands:
            for func in self.funcs:
                out += [func(freq*x)]

        return torch.cat(out, -1)
    

class EdgeCurve:
    def __init__(self, svg_file, image_file=None):
        self.canvas_width, self.canvas_height, self.shapes, self.shape_groups = svg_to_scene(svg_file)
        self.points = []
        for shape in self.shapes:
            self.points += [shape.points]
        self.sampled = False
        self.edge_points = []
        self.image_file = image_file
        
        self.control_points = self.points[-1]
        assert self.control_points.shape[0] % 3 == 0
        self.segs = self.control_points.shape[0] // 3
        
        self.color_points = self.control_points[::3]
        
        t_values = np.linspace(0, 1, num=100)  # 100个采样点
        p = self.color_points[:4]
        points_ = [self.bezier_point(p, t) for t in t_values]
        
        # 计算这些点形成的多边形的面积
        area = compute_polygon_area(points_)

        # 根据面积符号判断曲线方向
        if area > 0:
            self.isclockwise = False
        else:
            self.isclockwise = True
        
    def get_control_points(self):
        return self.control_points.cpu().numpy()
    
    def get_color_points(self):
        return self.color_points.cpu().numpy()
    
    def bezier_point(self, p, t):
        """计算三阶贝塞尔曲线在参数 t 处的坐标"""
        return (1 - t)**3 * p[0] + 3 * (1 - t)**2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]
    
    def bezier_tangent(self, p, t):
        """
        计算三阶贝塞尔曲线在参数 t 处的切线向量
        """
        tangent = 3 * (1 - t)**2 * (p[1] - p[0]) + 6 * (1 - t) * t * (p[2] - p[1]) + 3 * t**2 * (p[3] - p[2])
        return tangent

    def visualize_control_points(self, filename='vis.png'):
        fig, ax = plt.subplots()
        colors = np.random.rand(len(self.points), 3)
        for i, points in enumerate(self.points):
            ax.scatter(points[:,0], points[:,1], c=colors[i])
        plt.savefig(filename)
        plt.close()
        
    def init_color_points_normals(self):
        color_point_normals = []
        for seg in range(self.segs - 1):
            p0 = self.control_points[seg*3]
            p1 = self.control_points[seg*3 + 1]
            p2 = self.control_points[seg*3 + 2]
            p3 = self.control_points[seg*3 + 3]

            if seg == 0:
                tan0 = self.bezier_tangent([p0, p1, p2, p3], 0)
                color_point_normals.append(compute_normal(tan0, self.isclockwise))
            
            tan1 = self.bezier_tangent([p0, p1, p2, p3], 1)
            color_point_normals.append(compute_normal(tan1, self.isclockwise))
        self.color_point_normals = torch.stack(color_point_normals, dim=0)
        assert self.color_point_normals.shape[0] == self.color_points.shape[0]
        
    def init_edge_colors(self):
        self.C_in = []
        self.C_out = []
        self.init_color_points_normals()
        
        if self.image_file is not None:
            self.image = cv2.imread(self.image_file)
            self.image_array = np.array(self.image)
            for i in range(self.color_points.shape[0]):
                c_in, c_out = sample_color(self.image_array, self.color_points[i], self.color_point_normals[i])
                self.C_in.append(c_in)
                self.C_out.append(c_out)
            self.C_in = np.array(self.C_in)
            self.C_out = np.array(self.C_out)
        else:
            self.image_array = None
            self.C_in = np.random.rand(self.color_points.shape[0], 3)
            self.C_out = np.random.rand(self.color_points.shape[0], 3)
            
    def get_color_conditions(self, image_shape, num_samples=3000):
        h, w = image_shape
        boundary_conditions_in = np.zeros((h, w, 3))  # 三通道RGB
        boundary_conditions_out = np.zeros((h, w, 3))  # 三通道RGB
        self.init_edge_colors()
        for i in range(self.color_points.shape[0]):
            t_values = np.random.random((num_samples,))
            if i < self.color_points.shape[0] - 1:
                p = self.control_points[i*3:i*3+4]
                for t in t_values:
                    point = clip_to_image_bounds(self.bezier_point(p, t), image_shape).numpy()
                    boundary_conditions_in[int(point[1]), int(point[0])] = self.C_in[i] * t + self.C_in[i+1] * (1-t)
                    boundary_conditions_out[int(point[1]), int(point[0])] = self.C_out[i] * t + self.C_out[i+1] * (1-t)
            else:
                p = torch.cat([self.control_points[i*3:i*3+3], self.control_points[0].unsqueeze(0)], dim=0)
                for t in t_values:
                    point = clip_to_image_bounds(self.bezier_point(p, t), image_shape).numpy()
                    boundary_conditions_in[int(point[1]), int(point[0])] = self.C_in[i] * t + self.C_in[0] * (1-t)
                    boundary_conditions_out[int(point[1]), int(point[0])] = self.C_out[i] * t + self.C_out[0] * (1-t)
            
        return boundary_conditions_in, boundary_conditions_out
        
    def sample_edge_points(self, num_samples=100):
        for j, points in enumerate(self.points):
            curve_points = []
            points = torch.cat([points, points[0].unsqueeze(0)], dim=0)
            segs = len(points) // 3
            t_values = np.random.random((num_samples,))
            for seg in range(segs):
                p0 = points[seg*3]
                p1 = points[seg*3 + 1]
                p2 = points[seg*3 + 2]
                p3 = points[seg*3 + 3]
                
                curve_points += [self.bezier_point([p0,p1,p2,p3], t) for t in t_values]
            # print(f"Sampled {len(curve_points)} points for curve {j}")
            # print(np.array(curve_points[0]))
            self.edge_points.append(np.array(curve_points))
        self.sampled = True
    
    def visualize_edge_points(self, filename='vis.png'):
        fig, ax = plt.subplots()
        if not self.sampled:
            self.sample_edge_points(num_samples=100)
            
        edge_points = self.edge_points
        
        colors = np.random.rand(len(edge_points), 3)
        for i, points in enumerate(edge_points):
            ax.scatter(points[:,0], points[:,1], c=colors[i])
        plt.savefig(filename)
        plt.close()
    
class MshFile:
    def __init__(self, mesh):
        if type(mesh) == str:
            self.mesh = meshio.read(mesh)
            self.nodes = self.mesh.points
            self.elements = self.mesh.cells_dict
            self.triangle_elements = self.elements['triangle']
            if 'triangle10' in self.elements:
                self.triangle10_elements = self.elements['triangle10']
            else:
                self.triangle10_elements = []
            self.elements = {"triangle": self.triangle_elements, "triangle10": self.triangle10_elements}
        
        # self.filename = filename
        # self.mesh = meshio.read(self.filename)
        else:
            self.mesh = mesh
            self.nodes = self.mesh["vertices"]
            self.triangle_elements = self.mesh["triangles"]
            self.elements = {"triangle": self.triangle_elements}

        self.mask_array = None

    def get_nodes(self):
        return self.nodes
    
    def get_elements(self):
        if 'triangle10' in self.elements:
            if len(self.triangle10_elements) > 0:
                filtered_elements = [('triangle', self.triangle_elements), ('triangle10', self.triangle10_elements)]
            else:
                filtered_elements = [('triangle', self.triangle_elements)]
        else:
            filtered_elements = [('triangle', self.triangle_elements)]
        return filtered_elements
    
    def get_triangles(self):
        return self.triangle_elements
    
    def get_triangle10s(self):
        return self.triangle10_elements
        
    def visualize(self, filename='vis.png', size=[400, 400]):
        vertices = self.nodes[:, :2]
        triangles = self.elements["triangle"]
        if "triangle10" in self.elements:
            triangles_10 = self.elements["triangle10"]
            triangles = np.concatenate((triangles, triangles_10[:, :3]), axis=0)
        figure, ax = plt.subplots()
        ax.axes.set_aspect("equal")
        verts = np.array(vertices)
        ax.triplot(verts[:, 0], size[0] - verts[:, 1], triangles, "k-", linewidth=1)
        plt.axis("off")
        plt.savefig(filename)
        plt.close()
        
    def filter_triangles(self, mask_, output_file='filtered_mesh.msh'):
        if 'png' in mask_ or 'jpg' in mask_:
            mask_image = cv2.imread(mask_)
            self.mask_array = np.array(mask_image)
        elif 'npy' in mask_:
            self.mask_array = 1 - np.load(mask_)
        else:
            self.mask_array = 1 - mask_ # 1 represents in mask
        
        valid_elements = []
        valid_elements10 = []
        
        for element in self.triangle_elements:
            triangle_coords = self.nodes[element]  # 获取三角形顶点的坐标
        
            # 获取三角形10个节点的 x, y 坐标
            x_coords = triangle_coords[:, 0].astype(int)
            y_coords = triangle_coords[:, 1].astype(int)
            
            # 确保所有点都在掩码图像范围内
            if np.all((x_coords >= 0) & (x_coords < self.mask_array.shape[1]) &
                    (y_coords >= 0) & (y_coords < self.mask_array.shape[0])):
                # 检查掩码中3个点的值至少有两个为0
                if np.sum(self.mask_array[y_coords, x_coords] == 1) >= 3:
                    valid_elements.append(element)
        
        for element in self.triangle10_elements:
            triangle_coords = self.nodes[element[-1:]]  # 获取三角形顶点的坐标
        
            # 获取三角形10个节点的 x, y 坐标
            x_coords = triangle_coords[:, 0].astype(int)
            y_coords = triangle_coords[:, 1].astype(int)
            
            # 确保所有点都在掩码图像范围内
            if np.all((x_coords >= 0) & (x_coords < self.mask_array.shape[1]) &
                    (y_coords >= 0) & (y_coords < self.mask_array.shape[0])):
                # 检查掩码中10个点的值是否都为 0
                if np.all(self.mask_array[y_coords, x_coords] == 1):
                    valid_elements10.append(element)
        if len(valid_elements10) > 0:
            filtered_elements = [('triangle', valid_elements), ('triangle10', valid_elements10)]
        else:
            filtered_elements = [('triangle', valid_elements)]
            
        filtered_mesh = meshio.Mesh(points=self.nodes, cells=filtered_elements)
        meshio.write(output_file, filtered_mesh, binary=False, file_format="gmsh22")
        
        return filtered_elements
        
def make_coord(shape, ranges=None, flatten=True):
    """ Make coordinates at grid centers.
    """
    # print(shape)
    coord_seqs = []
    for i, n in enumerate(shape):
        # print(i,n)
        if ranges is None:
            v0, v1 = -1, 1
        else:
            v0, v1 = ranges[i]
        r = (v1 - v0) / (2 * n)
        seq = v0 + r + (2 * r) * torch.arange(n).float()
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(*coord_seqs), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret

def make_pixel(shape, flatten=True):
    """ Make coordinates at grid centers.
    """
    # print(shape)
    coord_seqs = []
    shape = [shape[1], shape[0]]
    for i, n in enumerate(shape):
        seq = torch.arange(n)
        coord_seqs.append(seq)
        
    ret = torch.stack(torch.meshgrid(*coord_seqs), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret

def to_pixel_samples(img):
    """ Convert the image to coord-RGB pairs.
        img: Tensor, (3, H, W)
    """
    coord = make_coord(img.shape[-2:], [[0,1],[0,1]])
    rgb = img.view(3, -1).permute(1, 0)
    return coord, rgb 

def point_in_mask(mask, x, y):
    """ Check if the pixel is inside the mask.
    """
    if x < 0 or x >= mask.shape[1] or y < 0 or y >= mask.shape[0]:
        return False
    else:
        return mask[y, x] == 0

def get_triangles_in_mask(mask, triangle_elements, vertices):
    valid_elements = []
    for element in triangle_elements:
        triangle_coords = vertices[element]  # 获取三角形顶点的坐标
        
        # 获取三角形10个节点的 x, y 坐标
        x_coords = triangle_coords[:, 0].astype(int)
        y_coords = triangle_coords[:, 1].astype(int)
        
        # 确保所有点都在掩码图像范围内
        if np.all((x_coords >= 0) & (x_coords < mask.shape[1]) &
                    (y_coords >= 0) & (y_coords < mask.shape[0])):
                # 检查掩码中3个点的值至少有两个为0
                if np.sum(mask[y_coords, x_coords] == 0) == 3:
                    valid_elements.append(element)
        
    return np.array(valid_elements)
          
def filter_mask_hull_indices(in_mask_indices, in_mask_vertices, mask, src=True):
    in_mask_hull_indices = []
    in_mask_src_indices = []
    print(np.unique(in_mask_indices))
    for i in range(in_mask_indices.shape[0]):
        x, y, _ = in_mask_vertices[i]
        if point_in_mask(mask, int(x), int(y)):
            in_mask_src_indices.append(in_mask_indices[i])
        else:
            in_mask_hull_indices.append(in_mask_indices[i])

    return np.array(in_mask_src_indices), np.array(in_mask_hull_indices)

# def init_vertex_features(vertices, indexes, mask):
#     """
#     initialize vertex colors using the mean color of the corresponding pixels
#     """
#     feature_indexs = []
#     for i in range(indexes.shape[0]):
#         x, y, _ = vertices[indexes[i]]
#         x, y = int(x), int(y)
#         if in_mask(mask, x, y):
#             feature_indexs.append(indexes[i])
#     feature_indexs = np.array(feature_indexs)
#     return feature_indexs

def vis_initial_colors(image_shape, vertices, indexes, colors, output_file='./test_images/vis_initial_colors.png'):
    vis_result = np.zeros(image_shape)
    for i in range(indexes.shape[0]):
        x, y, _ = vertices[indexes[i]]
        x, y = int(x), int(y)
        vis_result[y, x] = colors[i].cpu()
    PIL.Image.fromarray((vis_result*255).astype(np.uint8)).save(output_file)

def compute_bary_vertices(vertices, points, device='cuda:0'):
    """
    计算每个像素点的重心坐标 (Barycentric coordinates)
    
    pixels: 形状为 (N, 2) 的数组，表示每个像素点的坐标
    triangles: 形状为 (N, 3, 2) 的数组，表示每个像素对应的三角形三个顶点的坐标
    
    返回: 形状为 (N, 3) 的数组，表示每个像素点的重心坐标 (lambda1, lambda2, lambda3)
    """
    
    vertices = torch.tensor(vertices).to(device)
    points = torch.tensor(points).to(device)
    
    # 提取三角形的三个顶点
    A = vertices[:, 0]  # 第一个顶点
    B = vertices[:, 1]  # 第二个顶点
    C = vertices[:, 2]  # 第三个顶点
    
    # 计算重心坐标的分母部分
    denominator = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
    # 计算 lambda1
    lambda1 = ((B[:, 1] - C[:, 1]) * (points[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (points[:, 1] - C[:, 1])) / denominator
    
    # 计算 lambda2
    lambda2 = ((C[:, 1] - A[:, 1]) * (points[:, 0] - C[:, 0]) + (A[:, 0] - C[:, 0]) * (points[:, 1] - C[:, 1])) / denominator
    
    # 计算 lambda3
    lambda3 = 1 - lambda1 - lambda2
    
    # 返回每个像素的重心坐标
    return lambda1.cpu().numpy(), lambda2.cpu().numpy(), lambda3.cpu().numpy()

def compute_bary_triangles(triangles, points, device='cuda:0'):
    """
    并行检查多个像素点是否在多个三角形中。
    
    triangles: 所有三角形顶点的坐标，形状为 (M, 3, 3)
    points: 多个像素点，形状为 (N, 2)
    
    返回: 一个布尔矩阵，形状为 (N, M)，表示每个点是否在每个三角形内
    """
    triangles = torch.tensor(triangles).to(device)
    points = torch.tensor(points).to(device)
    A = triangles[:, 0]  # 三角形的第一个顶点
    B = triangles[:, 1]  # 三角形的第二个顶点
    C = triangles[:, 2]  # 三角形的第三个顶点
    # 计算重心坐标的分母部分，形状为 (M,)
    denominator = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
    # print(points[0, None])
    # 计算 lambda1，形状为 (N, M)
    lambda1 = ((B[:, 1] - C[:, 1]) * (points[:, None, 1] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (points[:, None, 0] - C[:, 1])) / denominator
    
    # 计算 lambda2，形状为 (N, M)
    lambda2 = ((C[:, 1] - A[:, 1]) * (points[:, None, 1] - C[:, 0]) + (A[:, 0] - C[:, 0]) * (points[:, None, 0] - C[:, 1])) / denominator
    
    # 计算 lambda3，形状为 (N, M)
    lambda3 = 1 - lambda1 - lambda2
    
    # 判断每个像素点是否在每个三角形内，形状为 (N, M)
    return lambda1.cpu().numpy(), lambda2.cpu().numpy(), lambda3.cpu().numpy()

def extract_triangle_indices(inside_matrix):
    """
    从布尔矩阵中提取每个像素点所属的三角形索引。
    
    inside_matrix: 布尔矩阵，形状为 (N, M)，表示每个像素点是否在每个三角形内
    
    返回: 一个形状为 (N,) 的数组，表示每个像素点所属的三角形索引。
          如果像素点不在任何三角形内，则返回 -1。
    """
    # 找到每行第一个为 True 的三角形索引，如果不存在 True 则返回 -1
    triangle_indices = np.where(np.any(inside_matrix, axis=1), np.argmax(inside_matrix, axis=1), -1)
    
    return triangle_indices

def map_to_initcolor(point_idx, mapper):
    return np.vectorize(lambda x: mapper.get(x, -1))(point_idx)

# def map_to_initcolor(point_idx, mapper):
#     # 使用 np.array 和列表推导式来代替 np.vectorize

#     return np.array([itemgetter(*triangle)(mapper) for triangle in point_idx])

def mesh_process(
    mesh, 
    sampled_control_points, 
    mask, 
    mask_hull, 
    rgb, 
    coord_c, 
    coord_i, 
    h, 
    w, 
    start_vertice, 
    start_feature, 
    out_dir, 
    mask_filter=False, 
    if_dilate=True,
    device='cuda:0'
):
    """
    process the mesh: filter with mask, sample and init vertices 
    """
    vertices = mesh.get_nodes()
    # elements = mesh.get_elements()
    # triangles = elements['triangle']
    # if 'triangle10' in elements.keys():
    #     triangles10 = elements['triangle10'][:,:3]
    #     internals = elements['triangle10'][:,-1:]

    # triangle_vertices = vertices[triangles]
    # triangle_vertices10 = vertices[triangles10][:, :3, :]
    # internal_vertices10 = vertices[triangles10][:, -1:, :]
    # if 'triangle10' in elements.keys():
    #     feature_vertice_indexs = np.unique(np.hstack((np.unique(triangles), np.unique(triangles10)))) # , np.unique(internals)
    # else:
    #     feature_vertice_indexs = np.unique(np.unique(triangles)) # , np.unique(internals)
    mesh.visualize(os.path.join(out_dir, 'vismesh_tri.png'), [h,w])
    if if_dilate:
        kernel = np.ones((3, 3), np.uint8)
        mask_hull = cv2.dilate(((1-mask_hull)*255).astype(np.uint8), kernel, iterations=1) / 255
        mask_hull = (1 - mask_hull).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, 'dilated_mask_hull.png'), mask_hull*255)
        
        mask = cv2.dilate(((1-mask)*255).astype(np.uint8), kernel, iterations=2) / 255
        mask = (1 - mask).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, 'dilated_mask.png'), mask*255)
    
    # dilated_mask_src = cv2.dilate(mask, kernel, iterations=1)
    # dilated_mask = PIL.Image.fromarray(dilated_mask)
    # vis_initial_colors((h,w,3), vertices, initial_color_indices, initial_colors, output_file='./test_images/test_logs/vis_initial_colors.png')
    
    if mask_filter:
        kernel = np.ones((3, 3), np.uint8)
        mask_dilate = cv2.dilate(((1-mask)*255).astype(np.uint8), kernel, iterations=3) / 255
        mask_dilate = (1 - mask_dilate).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, 'dilated_mask.png'), mask_dilate*255)
        
        in_mask_elements = mesh.filter_triangles(mask_dilate, output_file=os.path.join(out_dir,'mesh_in_mask.msh'))
        filtered_mesh = MshFile(os.path.join(out_dir,'mesh_in_mask.msh'))
        filtered_mesh.visualize(os.path.join(out_dir, 'vismesh_in_mask.png'))
    else:
        in_mask_elements = mesh.get_elements()
        
    in_mask_triangles = np.array(in_mask_elements[0][1])
    
    # in_mask_elements_src = mesh.filter_triangles(dilated_mask_src, output_file=os.path.join(out_dir,'mesh_in_mask_src.msh'))
    # in_mask_triangles_src = np.array(in_mask_elements_src[0][1])
    
    if len(in_mask_elements) > 1:
        in_mask_triangles10 = np.array(in_mask_elements[1][1])[:,:3]
        in_mask_internals10 = np.array(in_mask_elements[1][1])[:,-1:]
        in_mask_triangles_all = np.vstack((in_mask_triangles, in_mask_triangles10)) #(M,3)
    else:
        in_mask_triangles_all = in_mask_triangles
    
    # = init_vertex_features(vertices, feature_vertice_indexs, dilated_mask)
    
    in_mask_triangles_all_vertices = vertices[in_mask_triangles_all] #(M,3,3)
    in_mask_triangles_all_vertices[:,:,0] /= w
    in_mask_triangles_all_vertices[:,:,1] /= h

    coord_inmask = coord_c[mask.flatten()==0].cpu().numpy()
    coord_inmask_hull = coord_c[mask_hull.flatten()==0].cpu().numpy()
    
    rgb_inmask = rgb[mask.flatten()==0].cpu().numpy()
    rgb_inmask_hull = rgb[mask_hull.flatten()==0].cpu().numpy()
    # print(np.min(sampled_control_points), np.max(sampled_control_points))
    # print(np.min(coord_inmask), np.max(coord_inmask_hull))
    pixel_control_distance = cdist.cdist(coord_inmask, sampled_control_points, 'euclidean')
    pixel_control_weights = pixel_control_distance / (np.sum(pixel_control_distance, axis=1, keepdims=True) + 1e-6) #(P,12)
    
    pixel_control_distance_hull = cdist.cdist(coord_inmask_hull, sampled_control_points, 'euclidean')
    pixel_control_weights_hull = pixel_control_distance_hull / (np.sum(pixel_control_distance_hull, axis=1, keepdims=True) + 1e-6) #(P,12)
    
    lambda1, lambda2, lambda3 = compute_bary_triangles(in_mask_triangles_all_vertices, coord_inmask, device) # use coordinate coord coord_c 
    point_triangle_matrix = (lambda1 >= 0) & (lambda2 >= 0) & (lambda3 >= 0)
    
    lambda1_hull, lambda2_hull, lambda3_hull = compute_bary_triangles(in_mask_triangles_all_vertices, coord_inmask_hull, device) # use coordinate coord coord_c 
    point_triangle_matrix_hull = (lambda1_hull >= 0) & (lambda2_hull >= 0) & (lambda3_hull >= 0)
    
    pixel_triangle_indices = extract_triangle_indices(point_triangle_matrix) #(N,M)
    pixel_triangle_indices_hull = extract_triangle_indices(point_triangle_matrix_hull) #(N,M)
    
    invalid_pixel_indices = (pixel_triangle_indices == -1).nonzero()[0]
    coord_inmask_invalid = coord_inmask[invalid_pixel_indices]
    
    invalid_pixel_indices_hull = (pixel_triangle_indices_hull == -1).nonzero()[0]
    coord_inmask_invalid_hull = coord_inmask_hull[invalid_pixel_indices_hull]

    in_mask_indices = np.unique(in_mask_triangles_all)
    in_mask_vertices = vertices[in_mask_indices]

    # in_mask_src_indices, in_mask_hull_indices = filter_mask_hull_indices(in_mask_indices, in_mask_vertices, mask)
    
    in_mask_vertices[:,0] /= w
    in_mask_vertices[:,1] /= h
    
    feature_index_mapper = {i+start_vertice:j+start_feature for i,j in zip(in_mask_indices, range(len(in_mask_indices)))}
    # print(feature_index_mapper.keys())
    in_mask_triangles_centers = np.mean(in_mask_triangles_all_vertices, axis=1) #(M,3)
 
    distances = np.linalg.norm(coord_inmask_invalid[:, np.newaxis, :] - in_mask_triangles_centers[np.newaxis,:,:2], axis=-1)
    nearest_vertex_indices = np.argsort(distances, axis=1)[:, 0]
    
    distances = np.linalg.norm(coord_inmask_invalid_hull[:, np.newaxis, :] - in_mask_triangles_centers[np.newaxis,:,:2], axis=-1)
    nearest_vertex_indices_hull = np.argsort(distances, axis=1)[:, 0]

    lambda1_invalid, lambda2_invalid, lambda3_invalid = compute_bary_vertices(in_mask_triangles_all_vertices[nearest_vertex_indices], coord_inmask_invalid, device) # use coordinate coord coord_c 
    barycentric_coords = np.zeros((pixel_triangle_indices.shape[0], 3), dtype=np.float32)
    
    lambda1_invalid_hull, lambda2_invalid_hull, lambda3_invalid_hull = compute_bary_vertices(in_mask_triangles_all_vertices[nearest_vertex_indices_hull], coord_inmask_invalid_hull, device) # use coordinate coord coord_c 
    barycentric_coords_hull = np.zeros((pixel_triangle_indices_hull.shape[0], 3), dtype=np.float32)

    barycentric_coords[pixel_triangle_indices != -1, 0] = lambda1[range(len(pixel_triangle_indices)), pixel_triangle_indices][pixel_triangle_indices != -1]
    barycentric_coords[pixel_triangle_indices != -1, 1] = lambda2[range(len(pixel_triangle_indices)), pixel_triangle_indices][pixel_triangle_indices != -1]
    barycentric_coords[pixel_triangle_indices != -1, 2] = lambda3[range(len(pixel_triangle_indices)), pixel_triangle_indices][pixel_triangle_indices != -1]

    barycentric_coords[invalid_pixel_indices, 0] = lambda1_invalid
    barycentric_coords[invalid_pixel_indices, 1] = lambda2_invalid
    barycentric_coords[invalid_pixel_indices, 2] = lambda3_invalid

    pixel_vertices = np.zeros((pixel_triangle_indices.shape[0], 3), dtype=in_mask_triangles_all.dtype) #(N,3)
    pixel_vertices[pixel_triangle_indices != -1] = in_mask_triangles_all[pixel_triangle_indices[pixel_triangle_indices!=-1]] + start_vertice
    pixel_vertices[pixel_triangle_indices == -1] = in_mask_triangles_all[nearest_vertex_indices] + start_vertice
    
    barycentric_coords_hull[pixel_triangle_indices_hull != -1, 0] = lambda1_hull[range(len(pixel_triangle_indices_hull)), pixel_triangle_indices_hull][pixel_triangle_indices_hull != -1]
    barycentric_coords_hull[pixel_triangle_indices_hull != -1, 1] = lambda2_hull[range(len(pixel_triangle_indices_hull)), pixel_triangle_indices_hull][pixel_triangle_indices_hull != -1]
    barycentric_coords_hull[pixel_triangle_indices_hull != -1, 2] = lambda3_hull[range(len(pixel_triangle_indices_hull)), pixel_triangle_indices_hull][pixel_triangle_indices_hull != -1]

    barycentric_coords_hull[invalid_pixel_indices_hull, 0] = lambda1_invalid_hull
    barycentric_coords_hull[invalid_pixel_indices_hull, 1] = lambda2_invalid_hull
    barycentric_coords_hull[invalid_pixel_indices_hull, 2] = lambda3_invalid_hull

    pixel_vertices_hull = np.zeros((pixel_triangle_indices_hull.shape[0], 3), dtype=in_mask_triangles_all.dtype) #(N,3)
    pixel_vertices_hull[pixel_triangle_indices_hull != -1] = in_mask_triangles_all[pixel_triangle_indices_hull[pixel_triangle_indices_hull!=-1]] + start_vertice
    pixel_vertices_hull[pixel_triangle_indices_hull == -1] = in_mask_triangles_all[nearest_vertex_indices_hull] + start_vertice
    
    num_features = len(in_mask_indices)
    num_vertices = vertices.shape[0]
    
    pixel_vertice_coords = vertices[pixel_vertices - start_vertice][:,:,:2]
    pixel_vertice_coords[:,:,0] /= h
    pixel_vertice_coords[:,:,1] /= w
    
    
    pixel_vertice_coords_hull = vertices[pixel_vertices_hull - start_vertice][:,:,:2]
    pixel_vertice_coords_hull[:,:,0] /= h
    pixel_vertice_coords_hull[:,:,1] /= w
    
    optimized_indices = np.unique(pixel_vertices)
    none_optimized_indices = np.setdiff1d(in_mask_indices, optimized_indices)
    triangles_in_src_mask = get_triangles_in_mask(mask, in_mask_triangles_all, vertices)
    triangles_in_src_mask_vertices = vertices[triangles_in_src_mask]
    triangles_in_hull_mask = get_triangles_in_mask(mask_hull, in_mask_triangles_all, vertices)
    triangles_in_hull_mask_vertices = vertices[triangles_in_hull_mask]
    
    np.save(
        os.path.join(out_dir,'mesh_results'),
        {
            'vertices': vertices,
            'rgb_inmask': rgb_inmask,
            'mask': mask,
            'sampled_control_points': sampled_control_points,  
            'in_mask_vertices': in_mask_vertices,
            'in_mask_triangles_all': in_mask_triangles_all,
            'coord_inmask': coord_inmask,
            'pixel_vertices': pixel_vertices,
            'pixel_control_weights': pixel_control_weights,
            'pixel_vertice_coords': pixel_vertice_coords,
            'barycentric_coords': barycentric_coords,
            'feature_index_mapper': feature_index_mapper,
            'num_features': num_features,
            'num_vertices': num_vertices,
            'optimized_indices': optimized_indices,
            
        }
    )
    
    return vertices, rgb_inmask, rgb_inmask_hull, mask, mask_hull, in_mask_vertices, in_mask_triangles_all, coord_inmask, pixel_vertices, pixel_control_weights, pixel_vertice_coords, barycentric_coords, coord_inmask_hull, pixel_vertices_hull, pixel_control_weights_hull, pixel_vertice_coords_hull, barycentric_coords_hull, feature_index_mapper, num_features, num_vertices, optimized_indices, none_optimized_indices, triangles_in_src_mask, triangles_in_src_mask_vertices, triangles_in_hull_mask, triangles_in_hull_mask_vertices#, in_mask_src_indices, in_mask_hull_indices

class CoordNet(nn.Module):
    def __init__(self, D, W):
        super(CoordNet, self).__init__()
        
        self.D = D
        self.W = W
        self.skips = [int(D/2)]
    
        input_dim = 42
        self.embedding_xyz = Embedding(10)  
        
        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
            
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i+1}", layer)
        
        self.rgb_layer = nn.Sequential( nn.Linear(W, W//2),
                                        nn.ReLU(True),
                                        nn.Linear(W//2, 3), 
                                        nn.Sigmoid())
            
    def forward(self, coord_inmask):
        
        pixel_features = self.embedding_xyz(coord_inmask) # P x 10
        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
            
        return self.rgb_layer(output)
              
class ShapeLayer(nn.Module):
    def __init__(self, feat_dim, D, W, feat_embed, feat_freq, pos_embed, pos_freq, color_control_points, mapper):
        super(ShapeLayer, self).__init__()
        
        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        self.mapper = mapper
        self.skips = [int(D/2)]
        self.pos_embed = pos_embed
        self.feat_embed = feat_embed
        if self.feat_embed: # fourier feature
            input_dim = feat_dim*(2*feat_freq+1)
            self.embedding_feat = Embedding(feat_freq)  
        else:
            input_dim = feat_dim
        
        if self.pos_embed:
            input_dim += 6*(2*pos_freq+1)
            self.embedding_xyz = Embedding(pos_freq)  
        
        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
            
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i+1}", layer)
        
        self.rgb_layer = nn.Sequential( 
                                        # nn.Linear(W, W//2),
                                        # nn.ReLU(True),
                                        nn.Linear(W, 3), 
                                        nn.Sigmoid()
                                        )

        # Initialize feature embeddings with Xavier initialization for better gradient flow
        self.init_features = nn.Parameter(nn.init.xavier_uniform_(
            torch.empty(len(self.mapper.values()), self.feat_dim)
        ))
        self.control_features = nn.Parameter(torch.rand(color_control_points.shape[0]*color_control_points.shape[1], self.feat_dim))
        self.mu = 0  # 均值
        self.sigma = 0.0001  # 标准差
    
    def index_features(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords):
        pixel_vertices_features = self.init_features[map_to_initcolor(pixel_vertices, mapper=self.mapper)] #[P,3,d]        
        pixel_features = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)
        # xyz_features = coord_inmask
        
        if self.pos_embed:
            xyz_features = (coord_inmask.unsqueeze(1) - pixel_vertice_coords).reshape(-1, 6)
            
            xyz_features = self.embedding_xyz(xyz_features) 
        
            pixel_features = torch.cat([pixel_features, xyz_features], -1) # P x (d+pos.dim)
        
        return pixel_features
    
    def forward_only(self, featrues):
        output = featrues
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
            
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([featrues, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
            
        return self.rgb_layer(output)
        
    def forward(self, pixel_vertices, pixel_vertice_coords, pixel_triangle_centers, coord_inmask, barycentric_coords, pixel_control_weights, pixel_control_indices, edit=False, segs_sum=None, scale_factor=1, src_ind=0, edit_ind=1, edit_tex=False, tex_alpha=1.0, alpha_1=0.3, alpha_2=0.7):
        pixel_vertices_features = self.init_features[map_to_initcolor(pixel_vertices, mapper=self.mapper)] #[P,3,d]        
        # pixel_control_features = self.control_features[pixel_control_indices]
        # coord_noise = self.mu + self.sigma * torch.randn(barycentric_coords.shape)
        # barycentric_coords += coord_noise.to(device)
        
        pixel_features_local = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        # pixel_features_global =  torch.bmm(pixel_control_weights.unsqueeze(1), pixel_control_features).squeeze(1)
        # pixel_features = torch.cat([pixel_features_local, pixel_features_global], -1)
        # pixel_features = pixel_features_global
        pixel_features = pixel_features_local
        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)    
        # pixel_features = torch.mean(pixel_vertices_features, dim=1)
        # xyz_features = coord_inmask - pixel_triangle_centers
        # xyz_features = coord_inmask
        
        if self.pos_embed:
            xyz_features = (coord_inmask.unsqueeze(1) - pixel_vertice_coords).reshape(-1, 6)
            # xyz_features = (coord_inmask - layer_centers) 
            # xyz_features = (coord_inmask - pixel_triangle_centers) 
            # xyz_features = coord_inmask
            # if edit == True:
            #     xyz_features[segs_sum[edit_ind]:segs_sum[edit_ind+1]] = xyz_features[segs_sum[edit_ind]:segs_sum[edit_ind+1]] / scale_factor
            xyz_features = self.embedding_xyz(xyz_features) 
            pixel_features = torch.cat([pixel_features, xyz_features], -1) # P x (d+3)
            # pixel_features = xyz_features
        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
        if edit_tex:
            # output = output + 0.1 * torch.randn(output.shape).to(output.device)
            feats_src = output[segs_sum[src_ind]:segs_sum[src_ind+1]]
            feats_dst = output[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            points_src = coord_inmask[segs_sum[src_ind]:segs_sum[src_ind+1]]
            points_dst = coord_inmask[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            min_vals_src = torch.min(points_src, dim=0).values
            max_vals_src = torch.max(points_src, dim=0).values
            
            min_vals_dst = torch.min(points_dst, dim=0).values
            max_vals_dst = torch.max(points_dst, dim=0).values
            
            normalized_points_src = (points_src - min_vals_src) / (max_vals_src - min_vals_src)
            normalized_points_dst = (points_dst - min_vals_dst) / (max_vals_dst - min_vals_dst)
            
            normalized_points_src = 2 * normalized_points_src - 1
            normalized_points_dst = 2 * normalized_points_dst - 1
            
            feats_dst_new = griddata(normalized_points_src.detach().cpu().numpy(), feats_src.detach().cpu().numpy(), normalized_points_dst.detach().cpu().numpy(), method='nearest')
            feats_dst_new = torch.FloatTensor(feats_dst_new).to(output.device)
            # feats_dst = alpha_1*feats_dst_new + alpha_2*feats_dst
            
            feats_dst = feats_dst + (torch.mean(feats_src, dim=0) - torch.mean(feats_dst, dim=0)) * tex_alpha
            output[segs_sum[edit_ind]:segs_sum[edit_ind+1]] = feats_dst
            
        return self.rgb_layer(output)

class FourierLayer(nn.Module):
    """
    Sine filter as used in FourierNet.
    """

    def __init__(self, in_features, out_features, weight_scale):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.data *= weight_scale  # gamma
        # self.linear.weight.data *= 1.0  # gamma
        
        self.linear.bias.data.uniform_(-np.pi, np.pi)
        return

    def forward(self, x):
        y = self.linear(x)
        return torch.sin(y)

class ShapeLayerX_MFN(nn.Module):
    def __init__(
        self,
        in_size,
        hidden_size,
        out_size,
        n_layers=3,
        n_layers_hidden=2,
        feat_embed=False,
        feat_freq=1,
        multi_hidden=False,
        use_relu=False,
        mapper=None,
        input_scale=256.0,
        weight_scale=1.0,
        bias=True,
        output_act=False,
    ):
        super(ShapeLayerX_MFN, self).__init__()
        self.mapper = mapper
        self.hidden_size = hidden_size
        self.out_size = out_size
        self.n_layers = n_layers
        self.input_scale = input_scale
        self.weight_scale = weight_scale
        self.bias = bias
        self.output_act = output_act
        self.feat_embed = feat_embed
        self.multi_hidden = multi_hidden
        self.use_relu = use_relu
        self.skips = [int(n_layers_hidden/2)]
        if self.feat_embed:
            input_dim = in_size*(2*feat_freq+1)
            self.embedding_feat = Embedding(feat_freq)
        else:
            input_dim = in_size
        
        self.filters = nn.ModuleList(
            [
                FourierLayer(input_dim, hidden_size, input_scale)
                for _ in range(n_layers + 1)
            ]
        )
        
        self.linear = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias) for _ in range(n_layers)]
        )
        self.output_linear = []
        if self.multi_hidden:
            for idx_ in range(n_layers_hidden):
                if idx_ in self.skips:
                    self.output_linear.append(nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.ReLU(True)).cuda())
                else:
                    self.output_linear.append(nn.Sequential(nn.Linear(hidden_size, hidden_size)).cuda())
            self.output_linear.append(nn.Sequential(nn.Linear(hidden_size, out_size)).cuda())
                
        else:
            self.output_linear.append(nn.Sequential(nn.Linear(hidden_size, out_size)).cuda())
            
        self.output_act = output_act
        self.init_features = nn.Parameter(torch.rand(len(self.mapper.values()), in_size))

        for lin in self.linear:
            lin.weight.data.uniform_(
                -np.sqrt(weight_scale / hidden_size),
                np.sqrt(weight_scale / hidden_size),
            )
        # for i, seq in enumerate(self.output_linear):
        #     if isinstance(seq, nn.Sequential):
        #         # 处理Sequential中的所有Linear层
        #         for layer in seq:
        #             if isinstance(layer, nn.Linear):
        #                 layer.weight.data.uniform_(
        #                     -np.sqrt(weight_scale  / hidden_size),
        #                     np.sqrt(weight_scale  / hidden_size),
        #                 )
        #     elif isinstance(seq, nn.Linear):
        #         # 直接处理Linear层
        #         seq.weight.data.uniform_(
        #             -np.sqrt(weight_scale / hidden_size),
        #             np.sqrt(weight_scale / hidden_size),
        #         )
    
    def forward(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords, edit=False, segs_sum=None, scale_factor=1, src_ind=0, edit_ind=1, edit_tex=False, tex_alpha=1.0, alpha_1=0.3, alpha_2=0.7):
        pixel_vertices_features = self.init_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        # print(f"scale of pixel_vertices_features: {pixel_vertices_features.max()}, {pixel_vertices_features.min()}")
        pixel_features_local = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        # x = pixel_features_local
        
        if self.feat_embed:
            pixel_features_local = self.embedding_feat(pixel_features_local)    
        # print(f"scale of input x: {x.max()}, {x.min()}")
        
        Fourier_out = self.filters[0](pixel_features_local)
        for i in range(1, len(self.filters)):
            Fourier_out = self.filters[i](pixel_features_local) * self.linear[i - 1](Fourier_out)
        
        out = Fourier_out
        if self.multi_hidden:
            for j in range(len(self.output_linear)-1):
                if j in self.skips:
                    # out = self.output_linear[j](Fourier_out)
                    out = torch.cat([Fourier_out, out], dim=-1)
                
                out = self.output_linear[j](out)
                # if self.use_relu:
                #     out = torch.relu(out)
                # else:
                #     out = torch.sin(out)
                    
        out = self.output_linear[-1](out)
        if self.output_act:
            out = torch.sin(out)
            out = out / 2 + 0.5
        else:
            out = torch.sigmoid(out)
        return out
    
class ShapeLayer_1(nn.Module):
    def __init__(self, feat_dim, D, W, time_embed, time_freq, layer_num):
        super(ShapeLayer_1, self).__init__()

        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        # self.segs = segs
        # self.feature_num = feature_num
        self.layer_num = layer_num
        self.skips = [1, D // 2 + 1, D // 4]
        self.time_embed = time_embed
        if self.time_embed:
            # input_dim = self.feat_dim + 6 * (2 * pos_dim + 1)
            self.embedding_time = Embedding(feat_dim, time_freq)
            input_dim = self.embedding_xyz.out_channels
        else:
            input_dim = self.feat_dim

        if self.D == 1:
            layer = nn.Sequential(
                nn.Linear(input_dim, W),
                # nn.BatchNorm1d(W),
                nn.ReLU(True),
            )
            setattr(self, f"latent_encoding_1", layer)

        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(
                    layer,
                    # nn.BatchNorm1d(W),
                    nn.ReLU(True),
                    # nn.Sigmoid(),
                )
                setattr(self, f"latent_encoding_{i+1}", layer)

        self.rgb_layer = nn.Sequential(
            nn.Linear(W, 3),
            nn.Sigmoid(),
        )

        # self.rgb_layer_2 = nn.Sequential(
        #     nn.Linear(W, 3),
        #     nn.Sigmoid(),
        # )

        # self.init_features = nn.Parameter(torch.randn(self.feature_num, self.feat_dim))

        # 3d grid_sample
        self.grid_features = nn.Parameter(
            torch.randn(
                1,
                self.feat_dim,
                min(3, self.layer_num),
                8 * self.layer_num // 2,
                8 * self.layer_num // 2,
            )
        )
        self.mu = 0  
        self.sigma = 0.0001  
        

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 使用 Xavier 正态分布初始化权重
                nn.init.xavier_normal_(m.weight)
                # 将偏置初始化为 0
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def pos_emb(self, pixel_features):
        if self.pos_embed:

            pixel_features = self.embedding_xyz(pixel_features) 
        return pixel_features

    def forward_only(self, featrues):
        output = featrues
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)

        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([featrues, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)

        return self.rgb_layer(output)

    def add_noise(self, scale):
        with torch.no_grad():
            noise = torch.randn_like(self.grid_features.data) * scale
            self.grid_features.data.add_(noise)

    def forward(
        self,
        pixel_vertices,
        pixel_vertices_coords,
        # pixel_triangle_centers,
        # coord_inmask,
        barycentric_coords,
        vertices_coords=None,
        start_vertices=None,
    ):

        vertices_features = self.get_features(vertices_coords, start_vertices)

        pixel_vertices_features = vertices_features[pixel_vertices]
    
        pixel_features_local = torch.bmm(
            barycentric_coords.unsqueeze(1), pixel_vertices_features
        ).squeeze(
            1
        )  

        pixel_features = pixel_features_local  # [165368,16]

        if self.pos_embed:
            pixel_features = self.pos_emb(pixel_features)
           

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
       
        rgb = self.rgb_layer(output)
        return rgb

    def get_features(
        self,
        vertices_coords=None,
        start_vertices=None,
    ):
        vertices_coords_layer = torch.zeros([vertices_coords.shape[0], 3]).to(
            device=vertices_coords.device, dtype=self.grid_features[0].dtype
        )
        

        for i in range(len(start_vertices) - 1):
            
            vertices_coords_layer[start_vertices[i] : start_vertices[i + 1], :2] = (
                i + vertices_coords[start_vertices[i] : start_vertices[i + 1], :2]
            ) / (len(start_vertices) - 1)


            vertices_coords_layer[start_vertices[i] : start_vertices[i + 1], -1] = (
                i / (len(start_vertices) - 2) * 2 - 1
            )
        vertices_features = F.grid_sample(
            self.grid_features,
            vertices_coords_layer.unsqueeze(1).unsqueeze(0).unsqueeze(0),
        )

        vertices_features = vertices_features.squeeze().permute(1, 0)
        return vertices_features

    def edit_texture(
        self,
        vertices_coords,
        start_vertices,
        source_layer=0,
        target_layer=0,
    ):
        """
        source_layer:提供纹理的层
        target_layer:被编辑纹理的层
        二者编号都从0开始
        """
        # grid_features = torch.rand_like(self.grid_features.data)
        with torch.no_grad():
            i_t = target_layer
            i_s = source_layer
            vertices_coords_layer = torch.zeros(
                [start_vertices[i_t + 1] - start_vertices[i_t], 3]
            ).to(device=vertices_coords.device, dtype=self.grid_features[0].dtype)

            vertices_coords_layer[:, :2] = vertices_coords[
                start_vertices[i_t] : start_vertices[i_t + 1], :2
            ]
            max_x = torch.max(vertices_coords_layer[:, 0])
            min_x = torch.min(vertices_coords_layer[:, 0])
            max_y = torch.max(vertices_coords_layer[:, 1])
            min_y = torch.min(vertices_coords_layer[:, 1])

            vertices_coords_layer[:, 0] = (vertices_coords_layer[:, 0] - min_x) / (
                max_x - min_x
            )
            vertices_coords_layer[:, 1] = (vertices_coords_layer[:, 1] - min_y) / (
                max_y - min_y
            )
            # vertices_coords_layer[:,:2] = vertices_coords_layer[:,:2]*0.75+0.125
            vertices_coords_layer[:, :2] = (i_s + vertices_coords_layer[:, :2]) / (
                len(start_vertices) - 1
            )
            vertices_coords_layer[:, -1] = i_s / (len(start_vertices) - 2) * 2 - 1
            vertices_features = F.grid_sample(
                self.grid_features,
                vertices_coords_layer.unsqueeze(1).unsqueeze(0).unsqueeze(0),
            )
        vertices_features = vertices_features.squeeze().permute(1, 0)
        return vertices_features

    def forward_inference(
        self,
        pixel_vertices,
        vertices_features,
        barycentric_coords,
    ):

        pixel_vertices_features = vertices_features[pixel_vertices]
        # print(pixel_vertices, pixel_vertices.shape)
        # print(pixel_vertices_features.shape)
        # input("x")

        pixel_features_local = torch.bmm(
            barycentric_coords.unsqueeze(1), pixel_vertices_features
        ).squeeze(
            1
        )  # [N,16]
        pixel_features = pixel_features_local  # [165368,16]

        if self.pos_embed:
            pixel_features = self.pos_emb(pixel_features)

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
        # print(output.shape)
        # input('x')
        # if not flag:
        #     rgb = self.rgb_layer(output)
        # else:
        #     rgb_0 = self.rgb_layer(output[self.segs[0] : self.segs[1]])
        #     rgb_1 = self.rgb_layer_2(output[self.segs[1] : self.segs[2]])
        #     rgb = torch.cat([rgb_0, rgb_1], dim=0)
        # if flag == "bg":
        #     rgb = self.rgb_layer(output)
        # elif flag == "fg":
        #     rgb = self.rgb_layer_2(output)
        rgb = self.rgb_layer(output)

        return rgb

    def forward_inference_color(
        self,
        pixel_vertices,
        vertices_features,
        vertices_features_s,
        barycentric_coords,
        s_layer,
        t_layer,
        mask_src,
        ratio,
    ):
        pixel_vertices_features = vertices_features[pixel_vertices]

        pixel_features = torch.bmm(
            barycentric_coords.unsqueeze(1), pixel_vertices_features
        ).squeeze(
            1
        )  # [N,16]

        if self.pos_embed:
            pixel_features = self.pos_emb(pixel_features)

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)



        pixel_vertices_features_s = vertices_features_s[pixel_vertices]

        pixel_features_s = torch.bmm(
            barycentric_coords.unsqueeze(1), pixel_vertices_features_s
        ).squeeze(
            1
        )  # [N,16]

        if self.pos_embed:
            pixel_features_s = self.pos_emb(pixel_features_s)

        output_s = pixel_features_s
        if self.D == 1:
            output_s = getattr(self, f"latent_encoding_1")(output_s)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output_s = torch.cat([pixel_features_s, output_s], -1)
                output_s = getattr(self, f"latent_encoding_{i+1}")(output_s)

        output = output_s * ratio + output * (1-ratio)
        # t_features = output[mask_src[t_layer].flatten()==0]
        # s_features = output[mask_src[s_layer].flatten()==0]
        # dist = (torch.mean(s_features,dim=0) - torch.mean(t_features,dim=0))
        # print(dist,dist.shape)
        # t_features = t_features + (torch.mean(s_features,dim=0) - torch.mean(t_features,dim=0))*ratio
        # output[mask_src[t_layer].flatten()==0] = t_features
        # input('x')
        rgb = self.rgb_layer(output)
        return rgb

    def test_feature(self, index):
        pixel_features = self.init_features[index]
        if self.pos_embed:
            pixel_features = self.pos_emb(pixel_features)
        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
        output = self.rgb_layer(output)

        # print(output)
        return output

    def transfer_feature(self, target_list, ratio_list, idx, if_retain=False):
        """
        copy source features to target.
        """
        if if_retain:
            temp = 0
            for i, ratio in zip(target_list, ratio_list):
                temp = temp + self.init_features.data[i].clone() * ratio
            self.init_features.data[idx] = (
                self.init_features.data[idx] * 0.0 + temp * 1.0
            )
        else:
            self.init_features.data[idx] = 0
            for i, ratio in zip(target_list, ratio_list):
                self.init_features.data[idx] = (
                    self.init_features.data[idx]
                    + self.init_features.data[i].clone() * ratio
                )
 
class ShapeLayerX1(nn.Module):
    def __init__(self, feat_dim, D, W, feat_embed, feat_freq, pos_embed, pos_freq,time_embed,time_freq, mapper):
        super(ShapeLayerX1, self).__init__()
        
        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        self.mapper = mapper
        self.skips = [1,D//2+1,D//4]
        self.pos_embed = pos_embed
        self.feat_embed = feat_embed
        self.time_embed = time_embed
        
        if self.feat_embed:
            input_dim = feat_dim*(2*feat_freq+1)
            self.embedding_feat = Embedding(feat_freq)
        else:
            input_dim = feat_dim
            
        if self.pos_embed:
            input_dim += 9*(2*pos_freq+1) 
            self.embedding_xyz = Embedding(pos_freq)
        
        if self.time_embed:
            input_dim += 2*time_freq + 1
            self.embedding_time = Embedding(time_freq)
        
        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i+1}", layer)
        
        self.rgb_layer = nn.Sequential(
            nn.Linear(W, 3),
            nn.Sigmoid()
        )

        self.init_features = nn.Parameter(torch.rand(len(self.mapper.values()), self.feat_dim))
        # self.control_features = nn.Parameter(torch.rand(color_control_points.shape[0]*color_control_points.shape[1], self.feat_dim))
        self.mu = 0
        self.sigma = 0.0001

    def index_features(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords):
        pixel_vertices_features = self.init_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        pixel_features = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        
        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)
            
        if self.pos_embed:
            xyz_features = (coord_inmask.unsqueeze(1) - pixel_vertice_coords).reshape(-1, 6)
            xyz_features = self.embedding_xyz(xyz_features)
            pixel_features = torch.cat([pixel_features, xyz_features], -1)
        
        return pixel_features

    def forward_only(self, features):
        output = features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
        return self.rgb_layer(output)

    def forward(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords, frame_idx=None, edit=False, segs_sum=None, scale_factor=1, src_ind=0, edit_ind=1, edit_tex=False, tex_alpha=1.0, alpha_1=0.3, alpha_2=0.7):
        pixel_vertices_features = self.init_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        pixel_features_local = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        pixel_features = pixel_features_local

        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)    
            
        if self.pos_embed:
            # pixel_vertice_coords: (N, 3, 3), where the last dim is (x, y, t)
            xyz_features = self.embedding_xyz(pixel_vertice_coords.reshape(-1, 9))
            pixel_features = torch.cat([pixel_features, xyz_features], -1)
        
        if self.time_embed and frame_idx is not None:
            time_features = self.embedding_time(frame_idx)
            pixel_features = torch.cat([pixel_features, time_features], -1)

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)

        if edit_tex:
            feats_src = output[segs_sum[src_ind]:segs_sum[src_ind+1]]
            feats_dst = output[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            points_src = coord_inmask[segs_sum[src_ind]:segs_sum[src_ind+1]]
            points_dst = coord_inmask[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            min_vals_src = torch.min(points_src, dim=0).values
            max_vals_src = torch.max(points_src, dim=0).values
            
            min_vals_dst = torch.min(points_dst, dim=0).values
            max_vals_dst = torch.max(points_dst, dim=0).values
            
            normalized_points_src = (points_src - min_vals_src) / (max_vals_src - min_vals_src)
            normalized_points_dst = (points_dst - min_vals_dst) / (max_vals_dst - min_vals_dst)
            
            normalized_points_src = 2 * normalized_points_src - 1
            normalized_points_dst = 2 * normalized_points_dst - 1
            
            feats_dst_new = griddata(normalized_points_src.detach().cpu().numpy(), 
                                   feats_src.detach().cpu().numpy(),
                                   normalized_points_dst.detach().cpu().numpy(), 
                                   method='nearest')
            feats_dst_new = torch.FloatTensor(feats_dst_new).to(output.device)
            
            feats_dst = feats_dst + (torch.mean(feats_src, dim=0) - torch.mean(feats_dst, dim=0)) * tex_alpha
            output[segs_sum[edit_ind]:segs_sum[edit_ind+1]] = feats_dst

        return self.rgb_layer(output)

class ShapeLayerX2(nn.Module):
    def __init__(self, feat_dim, D, W, feat_embed, feat_freq, pos_embed, pos_freq,time_embed,time_freq, mapper):
        super(ShapeLayerX2, self).__init__()
        
        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        self.mapper = mapper
        self.skips = [1,D//2+1,D//4]
        self.pos_embed = pos_embed
        self.feat_embed = feat_embed
        self.time_embed = time_embed
        
        if self.feat_embed:
            input_dim = feat_dim*(2*feat_freq+1)
            self.embedding_feat = Embedding(feat_freq)
        else:
            input_dim = feat_dim
            
        if self.pos_embed:
            input_dim += 9*(2*pos_freq+1) 
            self.embedding_xyz = Embedding(pos_freq)
        
        if self.time_embed:
            input_dim += 2*time_freq + 1
            self.embedding_time = Embedding(time_freq)
        
        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i+1}", layer)
        
        self.rgb_layer = nn.Sequential(
            nn.Linear(W, 3),
            nn.Sigmoid()
        )
        h = int(math.isqrt(len(self.mapper.values()))) + 1  # 确保 h * w > N
        w = h  
        
        self.plane = nn.Parameter(torch.randn(h, w, feat_dim)*0.1)
        
        indices = torch.randperm(h * w)[:len(self.mapper.values())]  
        self.init_features = nn.Parameter(self.plane.reshape(-1, feat_dim)[indices])
        # self.control_features = nn.Parameter(torch.rand(color_control_points.shape[0]*color_control_points.shape[1], self.feat_dim))
        self.mu = 0
        self.sigma = 0.0001

    def index_features(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords):
        pixel_vertices_features = self.init_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        pixel_features = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        
        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)
            
        if self.pos_embed:
            xyz_features = (coord_inmask.unsqueeze(1) - pixel_vertice_coords).reshape(-1, 6)
            xyz_features = self.embedding_xyz(xyz_features)
            pixel_features = torch.cat([pixel_features, xyz_features], -1)
        
        return pixel_features

    def forward_only(self, features):
        output = features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
        return self.rgb_layer(output)

    def forward(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords, frame_idx=None, edit=False, segs_sum=None, scale_factor=1, src_ind=0, edit_ind=1, edit_tex=False, tex_alpha=1.0, alpha_1=0.3, alpha_2=0.7):
        pixel_vertices_features = self.init_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        pixel_features_local = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        pixel_features = pixel_features_local

        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)    
            
        if self.pos_embed:
            # pixel_vertice_coords: (N, 3, 3), where the last dim is (x, y, t)
            xyz_features = self.embedding_xyz(pixel_vertice_coords.reshape(-1, 9))
            pixel_features = torch.cat([pixel_features, xyz_features], -1)
        
        if self.time_embed and frame_idx is not None:
            time_features = self.embedding_time(frame_idx)
            pixel_features = torch.cat([pixel_features, time_features], -1)

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)

        if edit_tex:
            feats_src = output[segs_sum[src_ind]:segs_sum[src_ind+1]]
            feats_dst = output[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            points_src = coord_inmask[segs_sum[src_ind]:segs_sum[src_ind+1]]
            points_dst = coord_inmask[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            min_vals_src = torch.min(points_src, dim=0).values
            max_vals_src = torch.max(points_src, dim=0).values
            
            min_vals_dst = torch.min(points_dst, dim=0).values
            max_vals_dst = torch.max(points_dst, dim=0).values
            
            normalized_points_src = (points_src - min_vals_src) / (max_vals_src - min_vals_src)
            normalized_points_dst = (points_dst - min_vals_dst) / (max_vals_dst - min_vals_dst)
            
            normalized_points_src = 2 * normalized_points_src - 1
            normalized_points_dst = 2 * normalized_points_dst - 1
            
            feats_dst_new = griddata(normalized_points_src.detach().cpu().numpy(), 
                                   feats_src.detach().cpu().numpy(),
                                   normalized_points_dst.detach().cpu().numpy(), 
                                   method='nearest')
            feats_dst_new = torch.FloatTensor(feats_dst_new).to(output.device)
            
            feats_dst = feats_dst + (torch.mean(feats_src, dim=0) - torch.mean(feats_dst, dim=0)) * tex_alpha
            output[segs_sum[edit_ind]:segs_sum[edit_ind+1]] = feats_dst

        return self.rgb_layer(output)
    
class ShapeLayerX3(nn.Module):
    def __init__(self, feat_dim, D, W, feat_embed, feat_freq, pos_embed, pos_freq, time_embed, time_freq, mapper, grid_size, vertices_coords=None):
        super(ShapeLayerX3, self).__init__()
        
        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        self.mapper = mapper
        self.skips = [1, D//2+1, D//4]
        self.pos_embed = pos_embed
        self.feat_embed = feat_embed
        self.time_embed = time_embed
        
        if self.feat_embed:
            input_dim = feat_dim * (2 * feat_freq + 1)
            self.embedding_feat = Embedding(feat_freq)
        else:
            input_dim = feat_dim
            
        if self.pos_embed:
            input_dim += 9 * (2 * pos_freq + 1) 
            self.embedding_xyz = Embedding(pos_freq)
        
        if self.time_embed:
            input_dim += 1
        
        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i+1}", layer)
        
        self.rgb_layer = nn.Sequential(
            nn.Linear(W, 3),
            nn.Sigmoid()
        )
        
        self.grid_size = grid_size
        self.grid_features = nn.Parameter(torch.randn(1, feat_dim, self.grid_size, self.grid_size) )
        # Store normalized vertex coordinates (from [0,1] to [-1,1])
        self.norm_coords = 2.0 * vertices_coords - 1.0
        
        
        self.mu = 0
        self.sigma = 0.0001

    def sample_grid_features(self, norm_coords):
        """
        Sample features from grid using pre-normalized coordinates
        Args:
            norm_coords: (N, 2) normalized coordinates in [-1, 1] range
        Returns:
            sampled_features: (N, feat_dim)
        """
        # Reshape coordinates for grid_sample (N, 1, 1, 2)
        grid = norm_coords.view(-1, 1, 1, 2)
        
        # Get batch size
        batch_size = grid.shape[0]
        
        # Sample features from grid
        sampled_features = F.grid_sample(
            self.grid_features.expand(batch_size, -1, -1, -1),  # [N, 128, 8, 8]
            grid,  # [N, 1, 1, 2]
            align_corners=True
        )
        
        return sampled_features.squeeze(-1).squeeze(-1)  # [N, 128]

    def forward(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords, frame_idx=None, edit=False, segs_sum=None, scale_factor=1, src_ind=0, edit_ind=1, edit_tex=False, tex_alpha=1.0, alpha_1=0.3, alpha_2=0.7):
        
        # Sample features from grid for each vertex
        all_vertex_features = self.sample_grid_features(self.norm_coords)   
        vertex_features = all_vertex_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        # Interpolate features using barycentric coordinates
        pixel_features = torch.bmm(barycentric_coords.unsqueeze(1), vertex_features).squeeze(1)
        
        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)    
            
        if self.pos_embed:
            xyz_features = self.embedding_xyz(pixel_vertice_coords.reshape(-1, 9))
            pixel_features = torch.cat([pixel_features, xyz_features], -1)
        
        if self.time_embed and frame_idx is not None:
            pixel_features = torch.cat([pixel_features, frame_idx], -1)

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)

        return self.rgb_layer(output)

class ShapeLayerX4(nn.Module):
    def __init__(self, feat_dim, D, W, feat_embed, feat_freq, pos_embed, pos_freq, time_embed, time_freq,
                 mapper, grid_size, vertices_coords=None, time_bins=10):
        super(ShapeLayerX4, self).__init__()

        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        self.mapper = mapper
        self.skips = [1, D // 2 + 1, D // 4]
        self.pos_embed = pos_embed
        self.feat_embed = feat_embed
        self.time_embed = time_embed
        self.time_bins = time_bins

        input_dim = 0

        if self.feat_embed:
            input_dim += feat_dim * (2 * feat_freq + 1)
            self.embedding_feat = Embedding(feat_freq)
        else:
            input_dim += feat_dim

        if self.pos_embed:
            input_dim += 9 * (2 * pos_freq + 1)
            self.embedding_xyz = Embedding(pos_freq)

        if self.time_embed:
            input_dim += 1

        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i + 1}", layer)

        self.rgb_layer = nn.Sequential(
            nn.Linear(W, 3),
            nn.Sigmoid()
        )

        self.grid_size = grid_size
        self.grid_features = nn.Parameter(torch.randn(1, feat_dim, time_bins, grid_size, grid_size))

        self.mu = 0
        self.sigma = 0.0001

    def sample_grid_features(self, norm_coords, norm_time_coords):
        """
        Sample features from 3D grid [1, C, T, H, W] using normalized coords
        Args:
            norm_coords: (N, 2), spatial coords in [-1, 1]
            norm_time_coords: (N, 1), time coords in [-1, 1]
        Returns:
            sampled_features: (N, feat_dim)
        """
        N = norm_coords.shape[0]
        # grid_sample expects (N, 1, 1, 1, 3): [t, y, x] order
        grid = torch.cat([norm_time_coords, norm_coords], dim=-1).view(N, 1, 1, 1, 3)

        sampled = F.grid_sample(
            self.grid_features.expand(N, -1, -1, -1, -1),  # [N, C, T, H, W]
            grid,  # [N, 1, 1, 1, 3]
            align_corners=True
        )

        return sampled.squeeze(-1).squeeze(-1).squeeze(-1)  # [N, feat_dim]

    def forward(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords,
                frame_idx=None, norm_coords=None):

        if frame_idx is None:
            raise ValueError("frame_idx is required for temporal grid sampling")

        norm_time_coords = 2.0 * frame_idx.float() - 1.0
        norm_time_coords = norm_time_coords.view(-1, 1)  # Ensure shape (N, 1)

        # Sample features from 3D grid
        all_vertex_features = self.sample_grid_features(norm_coords, norm_time_coords)
        vertex_features = all_vertex_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        pixel_features = torch.bmm(barycentric_coords.unsqueeze(1), vertex_features).squeeze(1)

        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)

        if self.pos_embed:
            xyz_features = self.embedding_xyz(pixel_vertice_coords.reshape(-1, 9))
            pixel_features = torch.cat([pixel_features, xyz_features], dim=-1)

        if self.time_embed:
            pixel_features = torch.cat([pixel_features, frame_idx.view(-1, 1).float()], dim=-1)

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], dim=-1)
                output = getattr(self, f"latent_encoding_{i + 1}")(output)

        return self.rgb_layer(output)
    

class ShapeLayerX(nn.Module):
    def __init__(self, feat_dim, D, W, feat_embed, feat_freq, pos_embed, pos_freq, time_embed, time_freq, mapper):
        super(ShapeLayerX2, self).__init__()
        
        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        self.mapper = mapper
        self.skips = [1, D//2+1, D//4]
        self.pos_embed = pos_embed
        self.feat_embed = feat_embed
        self.time_embed = time_embed
        
        if self.feat_embed:
            input_dim = feat_dim * (2 * feat_freq + 1)
            self.embedding_feat = Embedding(feat_freq)
        else:
            input_dim = feat_dim
            
        if self.pos_embed:
            input_dim += 9 * (2 * pos_freq + 1) 
            self.embedding_xyz = Embedding(pos_freq)
        
        if self.time_embed:
            input_dim += 2 * time_freq + 1
            self.embedding_time = Embedding(time_freq)
        
        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i+1}", layer)
        
        self.rgb_layer = nn.Sequential(
            nn.Linear(W, 3),
            nn.Sigmoid()
        )
        
        self.grid_size = 64  # Size of the grid feature map
        self.grid_features = nn.Parameter(torch.randn(1, feat_dim, self.grid_size, self.grid_size) * 0.1)

        
        self.mu = 0
        self.sigma = 0.0001

    def sample_grid_features(self, norm_coords):
        """
        Sample features from grid using normalized coordinates
        Args:
            norm_coords: (N, 2) normalized coordinates in [-1, 1] range
        Returns:
            sampled_features: (N, feat_dim)
        """
        grid = norm_coords.view(-1, 1, 1, 2)
        
        # Sample features from grid
        sampled_features = F.grid_sample(
            self.grid_features, 
            grid,
            align_corners=True
        )
        
        return sampled_features.squeeze(-1).squeeze(-1)  # (N, feat_dim)

    def forward(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coordsframe_idx=None, edit=False, segs_sum=None, scale_factor=1, src_ind=0, edit_ind=1, edit_tex=False, tex_alpha=1.0, alpha_1=0.3, alpha_2=0.7):
        
       

        vertex_features = feats[pixel_vertices]
        pixel_features = torch.bmm(barycentric_coords.unsqueeze(1),vertex_features).squeeze(1)
        
        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)    
            
        if self.pos_embed:
            xyz_features = self.embedding_xyz(pixel_vertice_coords.reshape(-1, 9))
            pixel_features = torch.cat([pixel_features, xyz_features], -1)
        
        if self.time_embed and frame_idx is not None:
            time_features = self.embedding_time(frame_idx)
            pixel_features = torch.cat([pixel_features, time_features], -1)

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)

        if edit_tex:
            feats_src = output[segs_sum[src_ind]:segs_sum[src_ind+1]]
            feats_dst = output[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            points_src = coord_inmask[segs_sum[src_ind]:segs_sum[src_ind+1]]
            points_dst = coord_inmask[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            min_vals_src = torch.min(points_src, dim=0).values
            max_vals_src = torch.max(points_src, dim=0).values
            
            min_vals_dst = torch.min(points_dst, dim=0).values
            max_vals_dst = torch.max(points_dst, dim=0).values
            
            normalized_points_src = (points_src - min_vals_src) / (max_vals_src - min_vals_src)
            normalized_points_dst = (points_dst - min_vals_dst) / (max_vals_dst - min_vals_dst)
            
            normalized_points_src = 2 * normalized_points_src - 1
            normalized_points_dst = 2 * normalized_points_dst - 1
            
            # Update grid features instead of directly modifying the output features
            with torch.no_grad():
                # Get corresponding grid coordinates for dst points
                grid_coords_dst = normalized_points_dst[..., :2].unsqueeze(0).unsqueeze(0)
                
                # Sample source features at these coordinates
                src_features = F.grid_sample(
                    self.grid_features,
                    grid_coords_dst,
                    mode='bilinear',
                    padding_mode='border',
                    align_corners=True
                ).squeeze().t()
                
                # Update grid features
                if src_features.ndim == 1:
                    src_features = src_features.unsqueeze(0)
                
                # This is a simplified update - you might want a more sophisticated approach
                self.grid_features.data += (src_features.mean(0) - self.grid_features.data.mean((2,3))) * tex_alpha

        return self.rgb_layer(output)

class ShapeLayerX(nn.Module):
    def __init__(self, feat_dim, D, W, feat_embed, feat_freq, pos_embed, pos_freq,  mapper):
        super(ShapeLayerX, self).__init__()
        
        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        self.mapper = mapper
        self.skips = [1,D//2+1,D//4]
        self.pos_embed = pos_embed
        self.feat_embed = feat_embed
        
        if self.feat_embed:
            input_dim = feat_dim*(2*feat_freq+1)
            self.embedding_feat = Embedding(feat_freq)
        else:
            input_dim = feat_dim
            
        if self.pos_embed:
            input_dim += 6*(2*pos_freq+1) 
            self.embedding_xyz = Embedding(pos_freq)
        
        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i+1}", layer)
        
        self.rgb_layer = nn.Sequential(
            nn.Linear(W, 3),
            nn.Sigmoid()
        )

        self.init_features = nn.Parameter(torch.rand(len(self.mapper.values()), self.feat_dim))
        # self.control_features = nn.Parameter(torch.rand(color_control_points.shape[0]*color_control_points.shape[1], self.feat_dim))
        self.mu = 0
        self.sigma = 0.0001

    def index_features(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords):
        pixel_vertices_features = self.init_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        pixel_features = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        
        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)
            
        if self.pos_embed:
            xyz_features = (coord_inmask.unsqueeze(1) - pixel_vertice_coords).reshape(-1, 6)
            xyz_features = self.embedding_xyz(xyz_features)
            pixel_features = torch.cat([pixel_features, xyz_features], -1)
        
        return pixel_features

    def forward_only(self, features):
        output = features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)
        return self.rgb_layer(output)

    def forward(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords, edit=False, segs_sum=None, scale_factor=1, src_ind=0, edit_ind=1, edit_tex=False, tex_alpha=1.0, alpha_1=0.3, alpha_2=0.7):
        pixel_vertices_features = self.init_features[map_to_initcolorX(pixel_vertices, mapper=self.mapper)]
        pixel_features_local = torch.bmm(barycentric_coords.unsqueeze(1), pixel_vertices_features).squeeze(1)
        pixel_features = pixel_features_local

        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)    
            
        if self.pos_embed:
            xyz_features = (coord_inmask.unsqueeze(1) - pixel_vertice_coords).reshape(-1, 6)
            xyz_features = self.embedding_xyz(xyz_features)
            pixel_features = torch.cat([pixel_features, xyz_features], -1)

        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)

        if edit_tex:
            feats_src = output[segs_sum[src_ind]:segs_sum[src_ind+1]]
            feats_dst = output[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            points_src = coord_inmask[segs_sum[src_ind]:segs_sum[src_ind+1]]
            points_dst = coord_inmask[segs_sum[edit_ind]:segs_sum[edit_ind+1]]
            
            min_vals_src = torch.min(points_src, dim=0).values
            max_vals_src = torch.max(points_src, dim=0).values
            
            min_vals_dst = torch.min(points_dst, dim=0).values
            max_vals_dst = torch.max(points_dst, dim=0).values
            
            normalized_points_src = (points_src - min_vals_src) / (max_vals_src - min_vals_src)
            normalized_points_dst = (points_dst - min_vals_dst) / (max_vals_dst - min_vals_dst)
            
            normalized_points_src = 2 * normalized_points_src - 1
            normalized_points_dst = 2 * normalized_points_dst - 1
            
            feats_dst_new = griddata(normalized_points_src.detach().cpu().numpy(), 
                                   feats_src.detach().cpu().numpy(),
                                   normalized_points_dst.detach().cpu().numpy(), 
                                   method='nearest')
            feats_dst_new = torch.FloatTensor(feats_dst_new).to(output.device)
            
            feats_dst = feats_dst + (torch.mean(feats_src, dim=0) - torch.mean(feats_dst, dim=0)) * tex_alpha
            output[segs_sum[edit_ind]:segs_sum[edit_ind+1]] = feats_dst

        return self.rgb_layer(output)
def count_parameters(model):
    for p in model.parameters():
        if p.requires_grad:
            print(p.name, p.shape, p.numel())
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def optimize_coord_colors(net, pixel_colors_gt, coord_inmask, masks, segs, out_dir, learning_rate=0.01, num_epochs=100, device='cuda:0'):
    
    pixel_colors_gt = torch.tensor(pixel_colors_gt).to(device)
    coord_inmask = torch.tensor(coord_inmask).to(device)
        
    optimizer = optim.Adam(net.parameters(), lr=learning_rate)
    t_range = tqdm.tqdm(range(num_epochs))
    dict_loss = {}
    loss_values = []
    results = []
    h,w = masks[0].shape
    
    for t in t_range:
        optimizer.zero_grad()
        pixel_colors_pred = net(coord_inmask) # P x 3
        loss = torch.mean((pixel_colors_pred - pixel_colors_gt) ** 2)
        loss.backward()
        optimizer.step()
        dict_loss['L2 loss'] = loss.item()
        t_range.set_postfix(dict_loss)

        if t % 10 == 0:
            # pixel_colors_pred_all = net(pixel_vertices, coord_inmask, barycentric_coords)#
            result = vis_inmask_result(pixel_colors_pred, masks, segs, device).cpu().detach().numpy()
            results.append(result)
            
    if len(results) > 0:
        with torch.no_grad():
            psnr = compute_psnr(loss.item()) 
            gt_rgb = vis_inmask_result(pixel_colors_gt, masks, segs, device).cpu().detach().numpy()
            PIL.Image.fromarray((gt_rgb*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'gt.png'))
            PIL.Image.fromarray((results[-1]*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'optimized_colors_D{net.D}_W{net.W}_mse{loss.item():.6f}_psnr{psnr:.4f}.png'))
            save_images_as_video(results, os.path.join(out_dir, 'optimized_colors.mp4'), h,w)
        
def optimize_vertex_colors(pixel_colors_gt, coord_inmask, pixel_vertices, pixel_vertice_coords, pixel_triangle_centers, barycentric_coords, pixel_control_weights, pixel_control_indices, mask_all, segs, net, device, out_dir, learning_rate=0.01, num_epochs=100):
    """
    input:
        initial_colors: 初始顶点颜色，形状为 (V, 3)
        pixel_colors_gt: 所有像素点的颜色，形状为 (P, 3)
        pixel_vertices_color: 所有像素点所属的顶点颜色，形状为 (P,3,3)
        barycentric_coords: 所有像素点的重心坐标，形状为 (P, 3)
    """
    
    pixel_colors_gt = torch.tensor(pixel_colors_gt).to(device)
    coord_inmask = torch.tensor(coord_inmask).to(device)
    # pixel_colors_gt = pixel_colors_gt.reshape(-1,3)
    barycentric_coords = torch.tensor(barycentric_coords).to(device)
    pixel_triangle_centers = torch.tensor(pixel_triangle_centers, dtype=torch.float32).to(device)
    pixel_vertice_coords = torch.tensor(pixel_vertice_coords, dtype=torch.float32).to(device)
    pixel_control_weights = torch.tensor(pixel_control_weights, dtype=torch.float32).to(device)# 
    # layer_centers = torch.tensor(layer_centers, dtype=torch.float32).to(device)
    
    # xyz_features = coord_inmask - pixel_triangle_centers # Px2
    
    # pixel_vertices = torch.tensor(pixel_vertices).to(device)
    optimizer = optim.Adam(net.parameters(), lr=learning_rate)

    t_range = tqdm.tqdm(range(num_epochs))
    dict_loss = {}
    loss_values = []
    results = []
    h,w = mask_all[0].shape
    
    batch_size = 512  # 定义 mini-batch 大小
    num_samples = pixel_vertices.shape[0]  # 数据样本的数量
    indices = torch.randperm(num_samples)  # 打乱索引顺序

    for t in t_range:
        optimizer.zero_grad()
        
        # for batch_start in range(0, num_samples, batch_size):
            # batch_indices = indices[batch_start:batch_start + batch_size]

            # # 从 pixel_vertices, barycentric_coords 和 pixel_colors_gt 中提取 mini-batch 数据
            # pixel_vertices_batch = pixel_vertices[batch_indices]  # (batch_size, ...)
            # barycentric_coords_batch = barycentric_coords[batch_indices]  # (batch_size, ...)
            # pixel_colors_gt_batch = pixel_colors_gt[batch_indices]  # (batch_size, 3)
            # pixel_colors_pred = net(pixel_vertices_batch, barycentric_coords_batch)  # (batch_size, 3)
            # loss = torch.mean((pixel_colors_pred - pixel_colors_gt_batch) ** 2)
            # loss.backward()
            
            # optimizer.step()
        # 获取每个像素所在三角形的顶点颜色
        pixel_colors_pred = net(pixel_vertices, pixel_vertice_coords, pixel_triangle_centers, coord_inmask, barycentric_coords, pixel_control_weights, pixel_control_indices) # P x 3
        loss = torch.mean((pixel_colors_pred - pixel_colors_gt) ** 2)
        loss.backward()
        optimizer.step()
        dict_loss['L2 loss'] = loss.item()
        t_range.set_postfix(dict_loss)

        if t % 200 == 0:
            # pixel_colors_pred_all = net(pixel_vertices, coord_inmask, barycentric_coords)#
            result = vis_inmask_result(pixel_colors_pred, mask_all, segs, device).cpu().detach().numpy()
            results.append(result)
            PIL.Image.fromarray((result*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'iter_{t}_D{net.D}_W{net.W}_mse{loss.item():.6f}.png'))
            
    print("======", pixel_colors_pred.shape)
    
    # #write results to video
    if len(results) > 0:
        with torch.no_grad():
            psnr = compute_psnr(loss.item()) 
            gt_rgb = vis_inmask_result(pixel_colors_gt, mask_all, segs, device).cpu().detach().numpy()
            PIL.Image.fromarray((gt_rgb*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'gt.png'))
            PIL.Image.fromarray((results[-1]*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'optimized_colors_dim{net.feat_dim}_D{net.D}_W{net.W}_mse{loss.item():.6f}_psnr{psnr:.4f}.png'))
            save_images_as_video(results, os.path.join(out_dir, 'optimized_colors.mp4'), h,w)
    # print(results[-1].shape)
    params = count_parameters(net)
    print(f"Optimization finished with mse loss: {loss.item()},\t psnr: {psnr}, \t features: {net.init_features.shape} \t params_all: {params}")
    
    # with torch.no_grad():
    #     segs_sum = np.concatenate(([0], np.cumsum(segs)))
    #     for src_ind in [1]:
    #         for edit_ind in [2,3]:
    #             for alpha in range(11):
    #                 for alpha_1 in range(11):
    #                     alpha_1 /= 10
    #                     alpha_2 = 1 - alpha_1
    #                     pixel_colors_pred = net(pixel_vertices, pixel_vertice_coords, pixel_triangle_centers, coord_inmask, barycentric_coords, pixel_control_weights, pixel_control_indices, segs_sum=segs_sum, src_ind=src_ind, edit_ind=edit_ind, edit_tex=True, tex_alpha=alpha/10, alpha_1=alpha_1, alpha_2=alpha_2) # P x 3
    #                     # print(pixel_colors_pred.shape)
    #                     result = vis_inmask_result(pixel_colors_pred, mask_all, segs, device).cpu().detach().numpy()
    #                     PIL.Image.fromarray((result*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'edit_tex_{src_ind}_to_{edit_ind}_alpha{alpha}_{alpha_1}_{alpha_2}.png'))

def optimize_vertex_colorsX(pixel_colors_gt, coord_inmask, pixel_vertices, pixel_vertice_coords, pixel_triangle_centers, barycentric_coords, pixel_control_weights, pixel_control_indices, mask_all, segs_intra, segs_inter, net, device, out_dir, learning_rate=0.01, num_epochs=100):
    """
    input:
        initial_colors: 初始顶点颜色，形状为 (V, 3)
        pixel_colors_gt: 所有像素点的颜色，形状为 (P, 3)
        pixel_vertices_color: 所有像素点所属的顶点颜色，形状为 (P,3,3)
        barycentric_coords: 所有像素点的重心坐标，形状为 (P, 3)
    """
    
    pixel_colors_gt = torch.tensor(pixel_colors_gt).to(device)
    coord_inmask = torch.tensor(coord_inmask).to(device)
    # pixel_colors_gt = pixel_colors_gt.reshape(-1,3)
    barycentric_coords = torch.tensor(barycentric_coords).to(device)
    pixel_triangle_centers = torch.tensor(pixel_triangle_centers, dtype=torch.float32).to(device)
    pixel_vertice_coords = torch.tensor(pixel_vertice_coords, dtype=torch.float32).to(device)
    pixel_control_weights = torch.tensor(pixel_control_weights, dtype=torch.float32).to(device)# 

    optimizer = optim.Adam(net.parameters(), lr=learning_rate)

    t_range = tqdm.tqdm(range(num_epochs))
    dict_loss = {}
    h,w = mask_all[0][0].shape

    out_dir = os.path.join(out_dir, 'results')
    os.makedirs(out_dir, exist_ok=True)
    
    for t in t_range:
        optimizer.zero_grad()

        # 获取每个像素所在三角形的顶点颜色
        pixel_colors_pred = net(pixel_vertices, pixel_vertice_coords, pixel_triangle_centers, coord_inmask, barycentric_coords, pixel_control_weights, pixel_control_indices) # P x 3
        loss = torch.mean((pixel_colors_pred - pixel_colors_gt) ** 2)
        loss.backward()
        optimizer.step()
        dict_loss['L2 loss'] = loss.item()
        t_range.set_postfix(dict_loss)

        if t % 200 == 0:
            # pixel_colors_pred_all = net(pixel_vertices, coord_inmask, barycentric_coords)#
            result = vis_inmask_resultX(pixel_colors_pred, mask_all, segs_intra, segs_inter, device).cpu().detach().numpy()
            for frame_id in range(len(mask_all)):
                PIL.Image.fromarray((result[frame_id]*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'iter_{t}_D{net.D}_W{net.W}_frame{frame_id}_mse{loss.item():.6f}.png'))
            
    print("======", pixel_colors_pred.shape)
    
    with torch.no_grad():
        # psnr = compute_psnr(loss.item()) 
        gt_rgb = vis_inmask_resultX(pixel_colors_gt, mask_all, segs_intra, segs_inter, device).cpu().detach().numpy()
        for frame_id in range(len(mask_all)):
            PIL.Image.fromarray((gt_rgb[frame_id]*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'gt_frame{frame_id}.png'))
            PIL.Image.fromarray((result[frame_id]*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'optimized_colors_dim{net.feat_dim}_D{net.D}_W{net.W}_frame{frame_id}_mse{loss.item():.6f}.png'))

    params = count_parameters(net)
    print(f"Optimization finished with mse loss: {loss.item()}, \t features: {net.init_features.shape} \t params_all: {params}")

def optimize_colorsX(pixel_colors_gt, coord_inmask, pixel_vertices, pixel_vertice_coords, pixel_triangle_centers, barycentric_coords, pixel_control_weights, pixel_control_indices, mask_all, segs_intra, segs_inter, net, device, out_dir, learning_rate=0.01, num_epochs=100):
    """
    input:
        initial_colors: 初始顶点颜色，形状为 (V, 3)
        pixel_colors_gt: 所有像素点的颜色，形状为 (P, 3)
        pixel_vertices_color: 所有像素点所属的顶点颜色，形状为 (P,3,3)
        barycentric_coords: 所有像素点的重心坐标，形状为 (P, 3)
    """
    
    pixel_colors_gt = torch.tensor(pixel_colors_gt).to(device)
    coord_inmask = torch.tensor(coord_inmask).to(device)
    # pixel_colors_gt = pixel_colors_gt.reshape(-1,3)
    barycentric_coords = torch.tensor(barycentric_coords).to(device)
    pixel_triangle_centers = torch.tensor(pixel_triangle_centers, dtype=torch.float32).to(device)
    pixel_vertice_coords = torch.tensor(pixel_vertice_coords, dtype=torch.float32).to(device)
    pixel_control_weights = torch.tensor(pixel_control_weights, dtype=torch.float32).to(device)# 

    optimizer = optim.Adam(net.parameters(), lr=learning_rate)

    t_range = tqdm.tqdm(range(num_epochs))
    dict_loss = {}
    h,w = mask_all[0][0].shape

    out_dir = os.path.join(out_dir, 'results')
    os.makedirs(out_dir, exist_ok=True)
    
    for t in t_range:
        optimizer.zero_grad()

        # 获取每个像素所在三角形的顶点颜色
        pixel_colors_pred = net(pixel_vertices, pixel_vertice_coords, barycentric_coords, coord_inmask) # P x 3
        loss = torch.mean((pixel_colors_pred - pixel_colors_gt) ** 2)
        loss.backward()
        optimizer.step()
        dict_loss['L2 loss'] = loss.item()
        t_range.set_postfix(dict_loss)

        if t % 200 == 0:
            # pixel_colors_pred_all = net(pixel_vertices, coord_inmask, barycentric_coords)#
            result = vis_inmask_resultX(pixel_colors_pred, mask_all, segs_intra, segs_inter, device).cpu().detach().numpy()
            for frame_id in range(len(mask_all)):
                PIL.Image.fromarray((result[frame_id]*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'iter_{t}_D{net.D}_W{net.W}_frame{frame_id}_mse{loss.item():.6f}.png'))
            
    print("======", pixel_colors_pred.shape)
    
    with torch.no_grad():
        # psnr = compute_psnr(loss.item()) 
        gt_rgb = vis_inmask_resultX(pixel_colors_gt, mask_all, segs_intra, segs_inter, device).cpu().detach().numpy()
        for frame_id in range(len(mask_all)):
            PIL.Image.fromarray((gt_rgb[frame_id]*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'gt_frame{frame_id}.png'))
            PIL.Image.fromarray((result[frame_id]*255).reshape(h,w,3).astype(np.uint8)).save(os.path.join(out_dir, f'optimized_colors_dim{net.feat_dim}_D{net.D}_W{net.W}_frame{frame_id}_mse{loss.item():.6f}.png'))

    params = count_parameters(net)
    print(f"Optimization finished with mse loss: {loss.item()}, \t features: {net.init_features.shape} \t params_all: {params}")

def parse_video(input_video, is_video=True, ):
    cap = cv2.VideoCapture(input_video)

def rectify_y(mesh: dict, height=512):
    # svg coordinate system is different from image coordinate system
    # this function will modify mesh `in-place`
    v = mesh['vertices']
    v[:, 1] = height - v[:, 1]
    return mesh

def triangulate(all_pts, segments,max_tri_area,args):
    contour = dict(vertices=all_pts, segments=segments)
    flag = f'pq10a{max_tri_area}'  # https://rufat.be/triangle/API.html
    mesh = tr.triangulate(contour, flag)
    
    tmp_mesh = dict(vertices=mesh['vertices'].copy(), triangles=mesh['triangles'])  # avoid in-place modification
    # print(contour['vertices'].shape)
    # print(mesh['vertices'].shape)
    # exit(0)
    

    # image_path = f'/data4/cy/zyp/ShapeLayer/log/shapelayer/20250126_155005C5/vis/layer-{layer}/rgb_inmask.png'
    # f'/data4/cy/zyp/ShapeLayer/log/shapelayer/20250126_153737C1/vis/layer-{layer}/rgb_inmask_hull.png'
    # f'/data4/cy/zyp/ShapeLayer/log/shapelayer/20250126_155005C5/vis/layer-{layer}/rgb_inmask_hull.png'
    # image = Image.open(image_path)



    # def my_compare(plt, A, B, image, figsize=(6, 3)):
    #     # import matplotlib.patches as patches
    #     # image_path = '/data4/cy/zyp/ShapeLayer/log/shapelayer/20250126_150206C1/vis/gt.png'
        
    #     # from triangle import plot
    #     # plt.figure(figsize=figsize)
    #     fig, ax = plt.subplots()
    #     ax.imshow(image)
    #     plot(ax,**B)
    #     plot(ax,**A)
        
    #     # ax1 = plt.subplot(121)
    #     # plot(ax1, **A)
    #     # lim = ax1.axis()
    #     # ax2 = plt.subplot(122, sharey=ax1)
    #     # plot(ax2, **B)
    #     # ax2.axis(lim)
    #     plt.tight_layout()

    

    tr.compare(plt, rectify_y(contour, args.img_h), rectify_y(tmp_mesh, args.img_w), figsize=(20, 15))
    # my_compare(plt,contour,tmp_mesh,image)
    # plt.savefig('/data4/cy/zyp/my_test/mesh.png')
    # exit(0)
    return mesh

def silhouette(img):
    img.load()
    # print(img.split()[1])
    black = Image.new("RGB", img.size, (0, 0, 0))
    new_img = Image.new("RGB", img.size, (255, 255, 255))
    new_img.paste(black, mask=img.split()[-1])
    return new_img

def find_contour_point(img, epsilon=3):
    # img is silhouette
    img = np.array(img)
    # print(img.shape)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # print(gray.shape)
    if gray.all():
        h,w=gray.shape
        gray[0,:]=0
        gray[h-1,:]=0
        gray[:,0]=0
        gray[:,w-1]=0

    _, thresholded = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    contour = cv2.approxPolyDP(contour, epsilon=epsilon, closed=True)  # reduce number of points
    cv2.drawContours(img, contour, -1, (255, 0, 0), 3)
    # print(contour)
    contour = contour.squeeze(1)
    return Image.fromarray(img), contour


def get_contour(svg):
    # svg = svg.copy().normalize(Bbox(render_size, render_size))  # high resolution can produce accurate contour
    src_png = svg.draw(return_png=True, do_display=False)
    # print(src_png)
    src_png.save('./test.png')
    
    s = silhouette(src_png)  # black & white
    s.save('./test1.png')
    # input('xx')
    s_cont, contour_pts = find_contour_point(s, epsilon=1)
    # s.save(osp.join(cfg.mesh_dir, 'silhouette.png'))
    # s_cont.save(osp.join(cfg.mesh_dir, 'silhouette_contour.png'))
    # contour_pts = contour_pts.astype(np.float32) / (render_size / cfg.render_size_h) #缩放回原来的尺寸
    return contour_pts



def dilate(vertex, distance):
    new_poly = geo.Polygon(vertex).buffer(distance, join_style=2)  # https://gis.stackexchange.com/questions/380470/what-exactly-are-cap-style-and-join-style-in-shapely-buffer-function
    return new_poly.exterior.coords[:-1]  # exclude duplicated start points


def all_inside_contour(vertex, contour):
    poly = geo.Polygon(contour)
    out_cnt = 0
    for v in vertex:
        flag = geo.Point(v).within(poly)
        out_cnt += int(not flag)
    # log(out_cnt)
    # print(out_cnt)
    return out_cnt == 0

def dilate_contour(contour_pts, svg):
    # dilate contour to include all pts of svg
    step = 0.1
    total_step = step
    svg_pts = svg.to_points()
    while not all_inside_contour(svg_pts, contour_pts):
        contour_pts = dilate(contour_pts, step)
        total_step += step
        # if total_step>0.5:
        #     break
    print('contour expansion:', total_step)
    return contour_pts


def get_mesh(svg_path, max_tri_area, args, keypoints_path=None):
    src = SVG.load_svg(svg_path)
    # Visualize the source SVG and save to test_srcsvg.png in the same directory as svg_path
    src_png = src.draw(return_png=True, do_display=False)
    src_vis_path = os.path.join(os.path.dirname(svg_path), "test_srcsvg.png")
    src_png.save(src_vis_path)
    print(f"Source SVG visualization saved to {src_vis_path}")
    
    layer= svg_path.split('/')[-1].split('_')[1]

    if keypoints_path is not None:
        key_pts = SVG.load_svg(keypoints_path)
        key_pts = np.array([c.center.pos for c in key_pts.svg_path_groups])
        # print(key_pts)

    width = int(src.viewbox.wh.x)
    height = int(src.viewbox.wh.y)

    contour_pts = get_contour(src)
    contour_pts = dilate_contour(contour_pts, src)
    contour_pts = np.clip(contour_pts,0,width-1)
    # Visualize contour_pts and save to test_contor.png in the same directory as svg_path
    plt.figure(figsize=(10, 6))
    plt.plot(contour_pts[:, 0], contour_pts[:, 1], 'r-', linewidth=2)
    plt.scatter(contour_pts[:, 0], contour_pts[:, 1], color='blue', s=20)
    plt.title(f'Contour Points for {svg_path.split("/")[-1]}')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.axis('equal')
    plt.grid(True)
    # Save the visualization to the same directory as svg_path
    contour_vis_path = os.path.join(os.path.dirname(svg_path), "test_contor.png")
    plt.savefig(contour_vis_path)
    plt.close()
    print(f"Contour visualization saved to {contour_vis_path}")
    
    segments = np.array([(i, (i + 1) % len(contour_pts)) for i in range(len(contour_pts))])
    if keypoints_path is not None:
        control_pts_index = np.arange(len(contour_pts), len(contour_pts) + len(key_pts))
        # print(contour_pts.shape)
        # print(key_pts.shape)
        all_pts = np.concatenate([contour_pts,key_pts], axis=0)
    else:
        all_pts = np.concatenate([contour_pts], axis=0)
    # print(all_pts.shape)
    # input('a')
    mesh = triangulate(all_pts, segments,max_tri_area,args)
    plt_path = svg_path.replace('.svg','.png')
    plt.savefig(plt_path)
    vertices, triangles = mesh['vertices'], mesh['triangles']
    print('vertices',vertices.shape)
    print('triangles',triangles.shape)
    # src_mesh = add_mesh_to_svg(src.copy(), mesh)
    # src_mesh.save_svg('/data4/cy/zyp/my_test/source_mesh.svg')
    return mesh

def visualize(self, filename='vis.png', size=[400, 400]):
        fig, ax = plt.subplots()
        
        for element in self.triangle_elements:
            coords = np.array(self.nodes[element])            
            ax.plot(np.hstack((coords[:,0],coords[0:1,0])), np.hstack((-coords[:,1],-coords[0:1,1])), color='blue')
            ax.scatter(coords[:, 0], -coords[:, 1], color='black')
        
        # for element in self.triangle10_elements:
            
        #     coords = np.array(self.nodes[element[:3]])
        #     ax.plot(np.hstack((coords[:,0],coords[0:1,0])), np.hstack((coords[:,1],coords[0:1,1])), color='red')
        #     ax.scatter(coords[:, 0], coords[:, 1], color='green')
            
        #     coords = np.array(self.nodes[element[-1:]])
        #     # ax.plot(np.hstack((coords[:,0],coords[0:1,0])), np.hstack((coords[:,1],coords[0:1,1])), color='yellow')
        #     ax.scatter(coords[:, 0], coords[:, 1], color='pink')
            
            
        
        # Set plot details
        ax.set_aspect('equal')
        plt.title('Mesh Visualization')
        plt.xlabel('X')
        plt.ylabel('Y')
        
        # Save the visualization to a file
        plt.savefig(filename)
        plt.close()


class ShapeLayerX5(nn.Module):
    def __init__(self, feat_dim, D, W, feat_embed, feat_freq, pos_embed, pos_freq, time_embed, time_freq, mapper,norm_coords):
        super(ShapeLayerX5, self).__init__()
        
        self.feat_dim = feat_dim
        self.D = D
        self.W = W
        self.mapper = mapper
        self.skips = [1, D//2+1, D//4]
        self.pos_embed = pos_embed
        self.feat_embed = feat_embed
        self.time_embed = time_embed
        
        if self.feat_embed:
            input_dim = feat_dim*(2*feat_freq+1)
            self.embedding_feat = Embedding(feat_freq)
        else:
            input_dim = feat_dim
            
        if self.pos_embed:
            input_dim += 9*(2*pos_freq+1) 
            self.embedding_xyz = Embedding(pos_freq)
        
        if self.time_embed:
            input_dim += 2*time_freq + 1
            self.embedding_time = Embedding(time_freq)
        
        if self.D == 1:
            layer = nn.Sequential(nn.Linear(input_dim, W), nn.ReLU(True))
            setattr(self, f"latent_encoding_1", layer)
        else:
            for i in range(D):
                if i == 0:
                    layer = nn.Linear(input_dim, W)
                elif i in self.skips:
                    layer = nn.Linear(input_dim + W, W)
                else:
                    layer = nn.Linear(W, W)
                layer = nn.Sequential(layer, nn.ReLU(True))
                setattr(self, f"latent_encoding_{i+1}", layer)
        
        self.rgb_layer = nn.Sequential(
            nn.Linear(W, 3),
            nn.Sigmoid()
        )
        self.time_bin= 30
        self.grid_size = 32  # 空间维度大小
        self.grid_features = nn.Parameter(torch.randn(feat_dim, 2, self.grid_size, self.grid_size) * 0.1)
        self.norm_coords = norm_coords
        self.mu = 0
        self.sigma = 0.0001

    def get_all_vertex_features(self):
        """
        为所有顶点在所有时间点获取特征
        
        Args:
            norm_coords: [N, T, 2] 归一化的顶点坐标，范围[-1,1]
            
        Returns:
            all_vertex_features: [N, T, feat_dim] 所有顶点在所有时间点的特征
        """
        N, T = self.norm_coords.shape[:2]
        all_features = []
        
        for t in range(T):
            # 为每个时间点创建网格采样点 [N, 1, 1, 1, 3]
            grid_coords = torch.cat([
                torch.ones(N, 1, 1, 1, 1, device=self.norm_coords.device) * (2 * t / T - 1),  # [N, 1, 1, 1, 1]
                self.norm_coords[:, t].view(N, 1, 1, 1, 2)  # [N, 1, 1, 1, 2]
            ], dim=4)
            
            # 从网格中采样特征 [N, feat_dim, 1, 1, 1]
            features = F.grid_sample(
                self.grid_features.unsqueeze(0).expand(N, -1, -1, -1, -1),
                grid_coords,
                align_corners=True,
            )
            
            # 调整维度为 [N, feat_dim]
            # 完全压缩所有多余维度
            features = features.squeeze(-1).squeeze(-1).squeeze(-1)
            all_features.append(features)
        
        # 堆叠所有时间点的特征 [N, T, feat_dim]
        return torch.stack(all_features, dim=1)

    def forward(self, pixel_vertices, pixel_vertice_coords, coord_inmask, barycentric_coords, frame_idx=None):
        """
        前向传播函数
        
        Args:
            pixel_vertices: [P, 3] 每个像素对应的三角形顶点索引
            pixel_vertice_coords: [P, 3, 3] 每个像素对应的三角形顶点坐标
            coord_inmask: [P, 2] 像素坐标
            barycentric_coords: [P, 3] 重心坐标
            frame_idx: [P] 每个像素对应的帧索引（整数）
        """
        all_vertex_features = self.get_all_vertex_features()
    
        # 使用mapper将pixel_vertices映射到特征索引
        mapped_indices = map_to_initcolorX(pixel_vertices, mapper=self.mapper)
        
        # 获取批次大小
        P = pixel_vertices.shape[0]
        
        # 创建用于存储特征的张量
        vertex_features = torch.zeros(P, 3, self.feat_dim, device=pixel_vertices.device)
        
        # 批量索引操作 - 直接获取所有三个顶点的特征
        # 扩展frame_idx为每个顶点一份
        f_indices = frame_idx.long().expand(-1, 3) 
        
        # 一次性获取所有顶点的特征
        # Only use the first three dimensions from mapped_indices and f_indices
        vertex_features = all_vertex_features[mapped_indices, f_indices]
        
    # 使用重心坐标进行特征插值
        pixel_features = torch.bmm(barycentric_coords.unsqueeze(1), vertex_features).squeeze(1)

        if self.feat_embed:
            pixel_features = self.embedding_feat(pixel_features)

        if self.pos_embed:
            xyz_features = self.embedding_xyz(pixel_vertice_coords.reshape(-1, 9))
            pixel_features = torch.cat([pixel_features, xyz_features], -1)
        
        if self.time_embed:
            time_features = self.embedding_time(frame_idx.float())
            pixel_features = torch.cat([pixel_features, time_features], -1)

        # MLP处理
        output = pixel_features
        if self.D == 1:
            output = getattr(self, f"latent_encoding_1")(output)
        else:
            for i in range(self.D):
                if i in self.skips:
                    output = torch.cat([pixel_features, output], -1)
                output = getattr(self, f"latent_encoding_{i+1}")(output)

        return self.rgb_layer(output)

if __name__ == '__main__':
    # # Usage
    print(f"Testing Class MshFile ...")
    msh_file = MshFile('filtered_mesh_curved.msh')
    nodes = msh_file.get_nodes()
    elements = msh_file.get_elements()

    vis_filename = 'vis_triangle.png'
    msh_file.visualize(filename=vis_filename)
    
    print(f"Testing Class EdgeCurve ...")
    
    diffusion_curve = EdgeCurve('log/seg_trace/20241009_222848/countor-path/Layer_4_hull.svg')
    diffusion_curve.visualize_control_points(filename='test_vis_points.png')
    points = diffusion_curve.get_control_points()
    print(points)
    diffusion_curve.sample_edge_points(num_samples=100)
    diffusion_curve.visualize_edge_points(filename='test_vis_edge_points.png')
    
    print(f"Testing function filter_msh ...")
    msh_file.filter_triangles('test_mask.png', 'test_src_filtered.msh')
