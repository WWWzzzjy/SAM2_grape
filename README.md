# 3.2.1 SAM2 自动分割模块

本项目脚本 `sam2_auto_segmentation.py` 用于完成论文方法章节中的“单果粒 ROI 自动分割模块”：从高光谱 cube 生成伪 RGB 图像，并调用 SAM2 的 segment everything 自动分割模式，输出后续 IoU 去重、异常检测和 VLM 精审所需的候选 masks。

## 环境依赖

建议使用 Python 3.10+。SAM2 官方仓库要求 `torch>=2.5.1`、`torchvision>=0.20.1`。

```bash
conda create -n sam2 python=3.10 -y
conda activate sam2
pip install numpy pillow scikit-learn torch torchvision opencv-python-headless
pip install git+https://github.com/facebookresearch/sam2.git
```

还需要准备 SAM2 checkpoint 和对应 model config，例如：

```text
checkpoints/sam2.1_hiera_tiny.pt
configs/sam2.1/sam2.1_hiera_t.yaml
```

下载 tiny checkpoint 的示例：

```bash
mkdir -p checkpoints
curl -L -o checkpoints/sam2.1_hiera_tiny.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

## 数据格式

输入高光谱数据要求为三维数组：

```text
H x W x B
```

其中 `H`、`W` 是空间尺寸，`B` 是波段数。

脚本支持两类输入：

- `.npy` / `.npz`：直接保存 `H x W x B` 的高光谱 cube，波长可由 `.npy` / `.npz` / `.txt` / `.csv` 提供。
- ENVI `.dat` + `.hdr`：例如当前 `data/grape.dat` 和 `data/grape.hdr`。脚本会从 `.hdr` 中读取 samples、lines、bands、interleave、data type 和 wavelength。

## 运行命令

对当前 ENVI 数据运行四组消融实验：

```bash
python sam2_auto_segmentation.py \
  --hsi_path data/grape.dat \
  --wavelength_path data/grape.hdr \
  --sam2_checkpoint checkpoints/sam2.1_hiera_tiny.pt \
  --model_cfg configs/sam2.1/sam2.1_hiera_t.yaml \
  --output_dir outputs/sample_001 \
  --device mps \
  --run_ablation
```

对 `.npy` 数据运行：

```bash
python sam2_auto_segmentation.py \
  --hsi_path data/sample_001.npy \
  --wavelength_path data/wavelengths.npy \
  --sam2_checkpoint checkpoints/sam2.1_hiera_tiny.pt \
  --model_cfg configs/sam2.1/sam2.1_hiera_t.yaml \
  --output_dir outputs/sample_001 \
  --run_ablation
```

只运行单组实验：

```bash
python sam2_auto_segmentation.py \
  --hsi_path data/grape.dat \
  --wavelength_path data/grape.hdr \
  --sam2_checkpoint checkpoints/sam2.1_hiera_tiny.pt \
  --model_cfg configs/sam2.1/sam2.1_hiera_t.yaml \
  --output_dir outputs/sample_001/true_color_pps32 \
  --rgb_mode true_color \
  --points_per_side 32
```

## 输出文件结构

消融实验会生成如下结构：

```text
outputs/
  sample_001/
    true_color_pps32/
      rgb.png
      masks.pkl
      masks_summary.csv
      overlay.png
      config.json
    true_color_pps64/
    pca_rgb_pps32/
    pca_rgb_pps64/
```

文件说明：

- `rgb.png`：输入 SAM2 的伪 RGB 图像。
- `masks.pkl`：完整 SAM2 masks list，保留 `segmentation`、`area`、`bbox`、`predicted_iou`、`stability_score` 等字段。
- `masks_summary.csv`：轻量化 mask 表格，包含面积、bbox 和质量分数。
- `overlay.png`：半透明 mask 叠加可视化。
- `config.json`：记录数据路径、RGB 合成参数、SAM2 参数和实验元信息。

## true_color 与 pca_rgb

`true_color` 使用最接近 630 nm、530 nm、470 nm 的三个波段分别作为 R、G、B 通道，更接近常规可见光显示，便于解释所选波段。

`pca_rgb` 将 `H x W x B` reshape 为 `N x B` 后做 PCA，取前三个主成分作为伪彩色通道。它强调全谱段中的主要方差信息，可能突出真彩色不明显的结构差异，但颜色没有直接物理波长含义。

## points_per_side 消融目的

`points_per_side=32` 使用较稀疏的采样网格，速度更快，候选 mask 数量通常更少。

`points_per_side=64` 使用更密集的采样网格，可能召回更小的果粒、果梗、托盘碎片、背景残留和重叠 mask，但计算量和候选数量会增加。

四组消融实验用于比较不同伪 RGB 表达和 SAM2 采样密度对候选 ROI 召回率、重复 mask 数量和后续精审负担的影响。
