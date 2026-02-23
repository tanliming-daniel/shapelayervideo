# Horsejump Pipeline (Minimal Reproducible Repo)

这个目录只保留了 `horsejump` 所需的最小流水线：

1. 点轨迹生成（`add_vertices_horsejump.py`）
2. 基于点轨迹的 mesh + ShapeLayer 重建/编辑（`horsejump.py`）

已删除原项目大量无关实验脚本和废弃工具，适合直接上传 GitHub。

## 目录结构

- `add_vertices_horsejump.py`：生成 `vertices_tracks.npy`（点追踪 + 增点）
- `horsejump.py`：读取 `vertices_tracks.npy` 做重建/编辑
- `util.py`, `utils/`, `svglib/`：核心函数
- `tools/sam2/`, `co-tracker/`：仅保留运行必要代码
- `repro/`：复现辅助脚本（安装、下载权重、检查）
- `data/horsejump-low/`：输入视频帧（jpg 序列）
- `tracks/`, `output/`：运行输出

## 0) 准备数据

- 把 horsejump 原视频帧放到 `data/horsejump-low/*.jpg`

## 1) 环境

```bash
python -m pip install -U uv
uv venv --python 3.10
source .venv/bin/activate
uv sync
```

如果你的视频输入是 `.mp4`（而不是 `jpg` 帧目录），再额外安装：

```bash
uv sync --extra video
```

如果要启用前景 SDS 精修，再额外安装：

```bash
uv sync --extra sds
```

说明：
- `uv sync` 会自动把 `tools/sam2` 和 `co-tracker` 作为 editable 本地包安装。
- 也可以用 `bash repro/install_local_deps.sh`（内部同样走 `uv sync`）。

## 2) 下载模型权重

```bash
bash repro/download_checkpoints.sh
```

会下载：
- `tools/sam2/checkpoints/sam2.1_hiera_large.pt`
- `co-tracker/checkpoints/baseline_offline.pth`

## 3) Step-1 生成点轨迹

推荐显式给出输出目录（避免默认时间戳目录不方便引用）：

```bash
python add_vertices_horsejump.py \
  --video_path ./data/horsejump-low \
  --output_dir ./tracks/horsejump_low \
  --sam2_checkpoint ./tools/sam2/checkpoints/sam2.1_hiera_large.pt \
  --cotracker_checkpoint ./co-tracker/checkpoints/baseline_offline.pth \
  --prompt_points "300,280;250,300;280,250;300,200;310,220" \
  --query_frames_layer0 "7,12,21,29" \
  --query_frames_layer1 "29,22,11"
```

输出文件：`./tracks/horsejump_low/vertices_tracks.npy`

## 4) Step-2 重建 / 前景优化（MSE预热 + SDS精修）

```bash
python horsejump.py \
  --video_path ./data/horsejump-low \
  --vertices_tracks_path ./tracks/horsejump_low/vertices_tracks.npy \
  --sam2_checkpoint ./tools/sam2/checkpoints/sam2.1_hiera_large.pt \
  --prompt_points "400,300;400,200;380,200" \
  --background_num_epochs 1000 \
  --mse_fore_epochs 600 \
  --pos_embed
```

启用前景 SDS 精修（horse -> zebra）示例：

```bash
python horsejump.py \
  --video_path ./data/horsejump-low \
  --vertices_tracks_path ./tracks/horsejump_low/vertices_tracks.npy \
  --sam2_checkpoint ./tools/sam2/checkpoints/sam2.1_hiera_large.pt \
  --prompt_points "400,300;400,200;380,200" \
  --pos_embed \
  --time_embed \
  --background_num_epochs 1000 \
  --mse_fore_epochs 600 \
  --enable_sds_foreground \
  --sds_prompt "a jumping zebra" \
  --sds_negative_prompt "blurry, low quality, distorted" \
  --sds_num_epochs 400 \
  --sds_batch_frames 2 \
  --sds_frame_indices "0,3,6,9,12,15" \
  --sds_lr 5e-4 \
  --sds_crop_foreground
```

说明：
- `--background_num_epochs` 和 `--mse_fore_epochs` 可独立控制两个 MSE 阶段。
- 若不显式传这两个参数，会回退到 `--num_epochs`（兼容旧命令）。

## 5) 自检

```bash
python repro/validate_pipeline.py
```

## 说明

- 请在仓库根目录执行命令。
- 两个脚本都已移除硬编码绝对路径，支持相对路径复现。
- 若你要换视频，只需要改：
  - `--video_path`
  - `--prompt_points`
  - `--query_frames_layer0/1`
