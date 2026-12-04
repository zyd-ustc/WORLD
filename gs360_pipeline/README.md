# gs360_pipeline

基于 [`Related Works/3DGS_pipeline_guide`](../Related%20Works/3DGS_pipeline_guide/readme.md)（Kotohibi 360° + 平面混合 3DGS 工作流指南）实现的端到端 Python 初步代码框架。

## 覆盖的核心流程

| 阶段 | 模块 | 对应指南工具与功能 |
|---|---|---|
| **Stage 1：抽帧与去重** | `gs360_pipeline/extract.py` | 对应 *Extract Sharpest Frame*：分块 Laplacian 清晰度择优、`_sharpness_metadata.csv` 缓存（`analysis_only`）、64-bit 2D DCT pHash 相似帧去重、时间码切片、多视频 `001_` 批量合流 |
| **Stage 2：双掩码生成** | `gs360_pipeline/masks.py` | 对应 *Dual Masking*：分离生成 SfM 掩码（`masks/`）与 3DGS 训练掩码（`masks2/`），支持 360° 拼接缝掩码（Seam Mask）、自定义固定遮罩（支架/无人机）、高光过曝掩码、可选 YOLO 动态物体分割及可扩展 SAM3 `MaskProvider` 接口 |
| **Stage 3：COLMAP 360° SfM** | `gs360_pipeline/sfm.py` & `colmap_io.py` | 对应 *COLMAP 4.2+ Equirectangular SfM*：`EQUIRECTANGULAR` 相机特征提取（高特征数）、匹配、稀疏重建与 TXT 导出，附完整 COLMAP TXT 读写与 `--dry-run` 脚本生成 |
| **Stage 4：Cubemap 展开与筛选** | `gs360_pipeline/cubemap.py` | 对应 *360 CCConverter / Metashape 360 to COLMAP Converter*：6 方向针孔投影（支持 `crop_size`、`fov_deg`、逐帧 `yaw_offset_deg`、水平环绕采样）、相机中心不变外参变换、3D 点云重投影与 Track 维护、双通道掩码融合（`union`/`refine`）、混合 360+平面 **Overlap Filter** 与 **Cubemap Reduction** |
| **Stage 5：3DGS 训练启动** | `gs360_pipeline/train.py` | 直接输出兼容 **Brush**（匹配本仓库 [`Related Works/brush`](../Related%20Works/brush/README.md) 真实参数）、**LichtFeld Studio**（MRNF 策略）与 **Postshot** 的标准 COLMAP 数据集并生成/执行训练命令 |

## 快速上手

核心算法仅依赖 `numpy`、`Pillow`、`scipy`（可直接用仓库已有虚拟环境 `world_demo/.venv/bin/python` 运行）；读取视频文件可选安装 `opencv-python-headless` 或 `ffmpeg`，语义动态掩码可选安装 `ultralytics`。

```bash
# 导出默认配置文件
python -m gs360_pipeline.cli save-config pipeline_config.json

# Stage 1: 从视频或帧目录抽取最清晰关键帧
python -m gs360_pipeline.cli extract --input video_360.mp4 --output work/01_extracted --chunk-size 30 --phash-threshold 6

# Stage 2: 生成双掩码（SfM 用 masks/ + 3DGS 训练用 masks2/）
python -m gs360_pipeline.cli mask --frames work/01_extracted/frames --output work/01_extracted --seam-mask

# Stage 3: 运行 COLMAP 4.2+ Equirectangular SfM（无本地 COLMAP 时加 --dry-run 生成可执行脚本）
python -m gs360_pipeline.cli sfm --images work/01_extracted/frames --masks work/01_extracted/masks --workspace work/02_colmap_sfm --dry-run

# Stage 4: 将 COLMAP 360 模型展开为 6 面 Cubemap 3DGS 数据集（支持混合平面相机 Overlap Filter 与 Cubemap Reduction）
python -m gs360_pipeline.cli cubemap \
  --images work/01_extracted/frames \
  --colmap-model work/02_colmap_sfm/sparse_txt \
  --masks work/01_extracted/masks2 \
  --output work/03_cubemap_dataset \
  --crop-size 1920 --fov 90 --yaw-offset 15 --reduce --keep-ratio 0.7

# Stage 5: 启动 Brush / LichtFeld Studio 3DGS 训练
python -m gs360_pipeline.cli train --dataset work/03_cubemap_dataset --export work/04_exports --backend brush --dry-run
```

## 运行自动化测试

```bash
PYTHONPATH=. ../world_demo/.venv/bin/python -m unittest discover -s tests -v
```
