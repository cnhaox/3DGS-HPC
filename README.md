# 3DGS-HPC: Distractor-free 3D Gaussian Splatting with Hybrid Patch-wise Classification

[Jiahao Chen](https://cnhaox.github.io/), [Yipeng Qin](https://yipengqin.github.io/), [Ganlong Zhao](https://scholar.google.com/citations?user=4l2zOz4AAAAJ), [Xin Li](https://people.tamu.edu/~xinli/), [Wenping Wang](https://engineering.tamu.edu/cse/profiles/Wang-Wenping.html), [Guanbin Li](https://guanbinli.com/)

[[`Paper`]()] [[`arXiv`](https://arxiv.org/abs/2603.07587)] [[`Project`](https://cnhaox.github.io/3DGS-HPC/)] [[`Models`](https://drive.google.com/drive/folders/1TYy6Th2eqYgEVOHx0IKELHFoMKyvmjUi?usp=drive_link)] [[`Data`](https://doi.org/10.5683/SP3/WOFXFT)] [[`BibTeX`](#citation)]

> **Abstract**:
> 3D Gaussian Splatting (3DGS) has demonstrated remarkable performance in novel view synthesis and 3D scene reconstruction, but its quality often degrades in real-world environments due to transient distractors, such as moving objects and varying shadows. Existing methods commonly introduce semantic priors from pre-trained vision models either to group pixels into coherent regions or to define perceptual error metrics. However, semantic grouping is often misaligned with the binary static/transient distinction, while perceptual features can be fragile under appearance perturbations introduced during 3DGS optimization. We propose 3DGS-HPC, a framework that addresses these issues by combining two complementary principles: a patch-wise classification strategy that leverages local spatial consistency for robust region-level decisions, and a hybrid classification metric that adaptively integrates photometric and perceptual cues for more reliable separation. Extensive experiments demonstrate the superiority and robustness of our method in mitigating distractors to improve 3DGS-based novel view synthesis.

![Pipeline of 3DGS-HPC](docs/static/images/method/pipeline.svg)

## Introduction

This repository contains the official implementation of the **ICML 2026** paper "3DGS-HPC: Distractor-free 3D Gaussian Splatting with Hybrid Patch-wise Classification". This release contains the training, evaluation, checkpoints, and results for the main RobustNeRF and On-the-go experiments. The training and evaluation pipeline is built on [gsplat](https://github.com/nerfstudio-project/gsplat). Static maps are generated online during training, so no precomputed masks are required for the main method.

## Setup

The code requires an NVIDIA GPU, a CUDA toolkit with `nvcc`, and a compatible C++ compiler. Use the following commands to install the required dependencies:

```bash
git clone https://github.com/cnhaox/3DGS-HPC.git
cd 3DGS-HPC

conda create -n 3DGSHPC python=3.12
conda activate 3DGSHPC

pip install torch torchvision ninja
pip install --no-build-isolation -r requirements.txt
```

We tested the release with Python 3.12.13, PyTorch 2.13.0+cu130, TorchVision 0.28.0+cu130, and CUDA 13.0. Other compatible PyTorch and CUDA versions may also work.

The released experiment scripts load DINOv2 through Torch Hub. Depending on `MODEL_TYPE`, the first training run downloads DINOv2, VGG16, or ResNet18 weights. Evaluation may also download the AlexNet weights used by LPIPS. An internet connection or an existing Torch cache is required for the first run.

The following optional branches and utilities are not required by the released experiment scripts:

- DIFT feature clustering requires `diffusers`, `transformers`, and `accelerate`, and is not part of the tested default environment.
- SEEDS superpixels require `opencv-contrib-python` instead of `opencv-python`; do not install both variants in the same environment.
- The dataset viewer requires `viser`.

## Dataset

We use the RobustNeRF and On-the-go scenes distributed in the [SpotLessSplats-compatible dataset](https://doi.org/10.5683/SP3/WOFXFT). The downloaded image names encode the `clean`, `extra`, and `clutter` subsets, but the current Dataverse distribution does not directly provide the `split.json` files expected by this code. After renaming the scene directories, copy the provided split files into the dataset root:

```bash
cp -r data/spotless_splits/* /path/to/spotless_dataset/
```

The files in [`data/spotless_splits`](data/spotless_splits) contain the exact filename-based splits for the ten scenes used in this project. Some prepared archives already include identical files, in which case this copy step is unnecessary. A scene should then have the following structure:

```text
spotless_dataset/
├── statue/
│   ├── images/                # Full-resolution images
│   ├── images_8/              # Pre-resized images
│   ├── sparse/
│   │   └── 0/
│   │       ├── cameras.bin
│   │       ├── images.bin
│   │       └── points3D.bin
│   └── split.json             # clutter / clean / extra
├── android/
├── yoda/
├── crab2/
├── mountain/
├── fountain/
├── corner/
├── patio/
├── spot/
└── patio_high/
```

Pre-resized `images_4` or `images_8` directories are optional; when they are absent, the dataloader resizes images from `images` at runtime. The main experiment trains on the `clutter` split and evaluates on the clean `extra` split. The dominant-distractor tool adds occlusions to `0clean*` images, and its launcher trains on the `clean` split.

## Pretrained Models

The verified paper checkpoints, saved renders, and statistics are available from [Google Drive](https://drive.google.com/drive/folders/1TYy6Th2eqYgEVOHx0IKELHFoMKyvmjUi?usp=drive_link). The Google Drive folder contains one checkpoint archive and one renders/statistics archive for each feature backbone:

```text
3dgshpc-dinov2_vits14_reg-checkpoints.tar.gz
3dgshpc-dinov2_vits14_reg-renders-stats.tar.gz
3dgshpc-resnet18-checkpoints.tar.gz
3dgshpc-resnet18-renders-stats.tar.gz
3dgshpc-vgg16-checkpoints.tar.gz
3dgshpc-vgg16-renders-stats.tar.gz
```

The archives merge into the following layout when extracted under `outputs/release`:

```text
outputs/release/<backbone>/<scene>/
├── ckpts/
├── renders/
└── stats/
```

## Running 3DGS-HPC

The experiment scripts keep all settings in their shell files. Before running an experiment, edit the following variables at the top of the corresponding script:

- `CUDA_VISIBLE_DEVICES`
- `SCENE_DIR`
- `SCENE_LIST`
- `RESULT_DIR`
- `MODEL_TYPE`

The three feature backbones reported in the paper are `vgg16`, `resnet18`, and `dinov2_vits14_reg`.

Run the main RobustNeRF and On-the-go experiments with:

```bash
bash scripts/train_spotless.sh
```

The script trains each scene for 30,000 steps and then loads the latest checkpoint to evaluate the complete test split. To run one scene, keep only that scene in `SCENE_LIST`.

To evaluate a downloaded Spotless checkpoint without retraining, use the corresponding scene path and release output directory. For example:

```bash
python train.py \
    --scene_type colmap \
    --scene_path /path/to/spotless_dataset/statue \
    --output_path outputs/release/dinov2_vits14_reg/statue \
    --downscale_factor 8 \
    --train_split_key clutter \
    --test_split_key extra \
    --model_num 1 \
    --no_preload_data \
    --test_steps -1 \
    --test_data_split test
```

## Citation

If you find this project useful, please consider citing:

```bibtex
@article{chen20263dgs,
  title   = {3DGS-HPC: Distractor-free 3D Gaussian Splatting with hybrid patch-wise classification},
  author  = {Chen, Jiahao and Qin, Yipeng and Zhao, Ganlong and Li, Xin and Wang, Wenping and Li, Guanbin},
  journal = {arXiv preprint arXiv:2603.07587},
  year    = {2026}
}
```

## Acknowledgements

This codebase is built on [gsplat](https://github.com/nerfstudio-project/gsplat) and draws on [SpotLessSplats](https://github.com/lilygoli/SpotLessSplats). It also uses [DINOv2](https://github.com/facebookresearch/dinov2), [DIFT](https://github.com/Tsingularity/dift), and [fused-ssim](https://github.com/rahul-goel/fused-ssim). Derived source files retain their upstream license and modification notices in their file headers. We thank the authors for releasing their code and datasets.
