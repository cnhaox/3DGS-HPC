import json
from dataclasses import dataclass, field
from collections import defaultdict
from pathlib import Path
from typing import Literal, Optional, Callable, Any

import tyro
import yaml
from tqdm import tqdm
import numpy as np

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import Optimizer, Adam
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics import MetricCollection
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure, LearnedPerceptualImagePatchSimilarity
from sklearn.mixture import GaussianMixture

from datasets import DataParser, SceneDataset
from models.gaussian_model import GaussianModel, GaussianManager, MultiGaussianManager
from models.feat_extractor import ErrorExtractor
from utils.utils import init_random_seed, seed_worker
from utils.image_utils import visualize_cmap, save_image
from utils.lr_scheduler_utils import get_coswarm_expon_scheduler
from utils.loss_utils import fused_ssim_func

@dataclass
class TrainConfig:
    random_seed: int = 42
    output_path: str = ""

    scene_path: str = ""
    scene_type: Literal["colmap"] = "colmap"
    extra_data: dict[str, str] = field(default_factory = lambda: {})
    downscale_factor: int = 1
    llffhold: int = 8
    train_split_key: Literal["auto", "train", "clutter", "clean"] = "auto"
    test_split_key: Literal["auto", "test", "extra"] = "auto"
    preload_data: bool = True
    undistortion: bool = True
    normalization: bool = False

    model_num: int = 1
    max_sh_degree: int = 3
    near_plane: float = 0.01
    far_plane: float = 1e10
    packed: bool = False
    absgrad: bool = False
    rasterize_mode: Literal["classic", "antialiased"] = "classic"
    cluster_type: Literal["none", "seed", "dift", "dinov2_vitg14_reg"] = "none"
    cluster_num: int = 100

    train_exposure: bool = False
    train_appearance: bool = False
    appearance_feat_dim: int = 16
    appearance_embed_dim: int = 48
    appearance_mlp_width: int = 64
    appearance_mlp_depth: int = 3

    max_step: int = 30_000
    finetune_step: int = 0
    batch_size: int = 1
    patch_size: int = -1
    optim_infos: dict[str, dict[str, float | int]] = field(default_factory = lambda: {
        "coords":                   {"lr":  1.6e-4, "weight_decay":    0.0, "mult": 0.01, "delay_mult": 1.0, "delay_step": 0},
        "scales":                   {"lr":  5.0e-3, "weight_decay":    0.0, "mult":  1.0, "delay_mult": 1.0, "delay_step": 0},
        "rotations":                {"lr":  1.0e-3, "weight_decay":    0.0, "mult":  1.0, "delay_mult": 1.0, "delay_step": 0},
        "opacities":                {"lr":  2.5e-2, "weight_decay":    0.0, "mult":  1.0, "delay_mult": 1.0, "delay_step": 0},
        "shs_dc":                   {"lr":  2.5e-3, "weight_decay":    0.0, "mult":  1.0, "delay_mult": 1.0, "delay_step": 0},
        "shs_rest":                 {"lr": 1.25e-4, "weight_decay":    0.0, "mult":  1.0, "delay_mult": 1.0, "delay_step": 0},
        "appearance_feats":         {"lr":  1.0e-2, "weight_decay": 1.0e-6, "mult":  0.1, "delay_mult": 1.0, "delay_step": 0},
        "appearance_embeddings":    {"lr":  1.0e-2, "weight_decay": 1.0e-6, "mult":  0.1, "delay_mult": 1.0, "delay_step": 0},
        "appearance_mlp":           {"lr":  1.0e-3, "weight_decay": 1.0e-6, "mult":  0.1, "delay_mult": 1.0, "delay_step": 0},
        "exposures":                {"lr":  1.0e-3, "weight_decay": 1.0e-6, "mult":  0.1, "delay_mult": 1.0, "delay_step": 0},
    })
    finetune_optim_infos: dict[str, dict[str, float | int]] = field(default_factory = lambda: {
        "appearance_embeddings":    {"lr":  1.0e-2, "weight_decay": 1.0e-6, "mult":  0.1, "delay_mult": 1.0, "delay_step": 0},
        "exposures":                {"lr":  1.0e-3, "weight_decay": 1.0e-6, "mult":  0.1, "delay_mult": 1.0, "delay_step": 0},
    })
    sh_degree_interval: int = 1000
    train_background: Literal["white", "black", "gray", "rand_image", "rand_pixel"] = "black"
    test_background: Literal["white", "black", "gray", "rand_image", "rand_pixel"] = "black"
    train_appearance_type: Literal["index", "mean", "zero", "none"] = "index"
    test_appearance_type: Literal["index", "mean", "zero", "none"] = "mean"
    train_exposure_type: Literal["index", "mean", "none"] = "index"
    test_exposure_type: Literal["index", "mean", "none"] = "mean"
    train_noise_scale: Optional[float] = None
    test_noise_scale: Optional[float] = None
    train_mask: Literal['none', 'single', 'all'] = 'none'
    train_mask_warmup: int = 500
    train_mask_update_intervals: list[int] = field(default_factory = lambda: [  100,  200,  300,   400,   500,  1000])
    train_mask_update_milestones: list[int] = field(default_factory = lambda: [1000, 3000, 6000, 10000, 15000, 30000])
    train_mask_after_reset: int = 200
    train_mask_errors: list[tuple[str, str, str, float, bool]] = field(default_factory = lambda: []) # model_type, error_type, cls_type, cls_threshold, valid_type
    train_mask_patch: tuple[Literal['patch', 'instance'], int] = ('patch', 1)
    train_mask_refine: tuple[Literal['patch', 'instance'], int] = ('patch', 1)
    train_mask_enlarge_size: int = 0
    train_mask_ema_beta: float = 0.9
    train_mask_exp: bool = False
    train_mask_exp_beta: float = 60
    loss_lambdas: list[tuple[str, str, float]] = field(default_factory = lambda: [
        ('color', 'l1', 0.8),
        ('color', 'ssim', 0.2),
        # ('alpha', 'l1', 0.01),
        # ('depth', 'l1', 1.0e-2),
        # ('exposure', 'l2reg', 0.01),
        # ('app_opt_scale', 'l1', 1.0e-3),
        # ('app_opt_shift', 'l1', 1.0e-3),
    ])
    tb_every: int = 100
    # Steps to evaluate the model
    eval_steps: list[int] = field(default_factory=lambda: [7_000, 30_000])
    # Steps to save the model
    save_steps: list[int] = field(default_factory=lambda: [30_000])
    # Steps to test the model
    test_steps: list[int] = field(default_factory=lambda: [])
    test_data_split: Literal['train', 'test'] = 'test'
    render_depth_gray: bool = False
    refine_start_step: int = 500
    refine_stop_step: int = 15_000
    refine_every: int = 100
    reset_start_step: int = 3000
    reset_every: int = 3000
    clone_num: int = 1
    split_num: int = 2
    large_point_split: bool = False
    large_point_prune: bool = False
    error_spawn_threshold: float = 0.0002
    error_prune_threshold: Optional[float] = None
    scale_split_percent: float = 0.01
    scale_large_percent: float = 0.1
    radii_split_threshold: Optional[float] = None
    radii_large_threshold: Optional[float] = None
    opacity_clone_correction: bool = False
    opacity_split_correction: bool = False
    opacity_prune_threshold: float = 0.005
    opacity_reset_sub: float = 0.0
    opacity_reset_min: float = 1e-6
    opacity_reset_max: float = 0.01
    regularize: bool = False
    regularize_start_step: int = 500
    regularize_stop_step: int = 15_000
    regularize_every: int = 100
    regularize_distance_quantile: float = 0.99

class Runner():
    def __init__(self, config: TrainConfig, local_rank: int):
        self.config = config
        self.local_rank = local_rank
        self.device = f"cuda:{local_rank}"
        init_random_seed(self.config.random_seed + local_rank)

        self.output_dir = Path(self.config.output_path)
        self.render_dir = self.output_dir / "renders"
        self.ckpt_dir = self.output_dir / "ckpts"
        self.stat_dir = self.output_dir / "stats"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.render_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.stat_dir.mkdir(parents=True, exist_ok=True)

        self.metrics = MetricCollection({
            'psnr': PeakSignalNoiseRatio(data_range=1.0),
            'ssim': StructuralSimilarityIndexMeasure(data_range=1.0),
            'lpips': LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True)
        }).to(self.device)
        # Ensures that the images written to disk reproduce the metrics.
        self.metrics_func: Callable[[Tensor, Tensor], dict[str, Tensor]] = \
            lambda pred, gt: self.metrics(
                (pred * 255 + 0.5).clamp(0, 255).floor() / 255,
                (gt * 255 + 0.5).clamp(0, 255).floor() / 255
            )

        self.error_extractors: dict[str, ErrorExtractor] = {}
        for model_type, error_type, cls_type, cls_threshold, valid_type in self.config.train_mask_errors:
            key = f"{model_type}_{error_type}"
            self.error_extractors[key] = ErrorExtractor(
                model_type=model_type, error_type=error_type
            ).to(self.device).eval()

        self.data_parser = DataParser(
            scene_path=self.config.scene_path,
            scene_type=self.config.scene_type,
            extra_data=self.config.extra_data,
            downscale_factor=self.config.downscale_factor,
            llffhold=self.config.llffhold,
            train_split_key=self.config.train_split_key,
            test_split_key=self.config.test_split_key,
            preload_data=self.config.preload_data,
            undistortion=self.config.undistortion,
            normalization=self.config.normalization
        )
        self.trainset = SceneDataset(self.data_parser, self.data_parser.train_indices, patch_size=self.config.patch_size)
        self.testset = SceneDataset(self.data_parser, self.data_parser.test_indices)

        self.gaussians_dict: dict[str | int, GaussianModel] = {}
        for model_idx in range(self.config.model_num):
            points, colors, opacities = self.data_parser.get_point_cloud()
            self.gaussians_dict[model_idx] = GaussianModel(
                points=points, colors=colors, opacities=opacities,
                max_sh_degree=self.config.max_sh_degree,
                near_plane=self.config.near_plane,
                far_plane=self.config.far_plane,
                packed=self.config.packed,
                absgrad=self.config.absgrad,
                rasterize_mode=self.config.rasterize_mode,
                frame_num=max(self.data_parser.train_indices + self.data_parser.test_indices) + 1,
                train_exposure=self.config.train_exposure,
                train_appearance=self.config.train_appearance,
                appearance_feat_dim=self.config.appearance_feat_dim,
                appearance_embed_dim=self.config.appearance_embed_dim,
                appearance_mlp_width=self.config.appearance_mlp_width,
                appearance_mlp_depth=self.config.appearance_mlp_depth,
            ).to(self.device)
            print(f"model {model_idx}: point_num={self.gaussians_dict[model_idx].point_num}")
        self.stats: dict[str | int, dict[str, Any]] = {key: {} for key in self.gaussians_dict}

        self.step: int = 0
        self.print_func: Callable[[str]] = lambda mess: print(f"\n[ITER {self.step}] {mess}")

    @torch.no_grad()
    def generate_masks(self, preds: list[Tensor], targets: list[Tensor], instance_maps: list[Tensor | None]) -> list[Tensor]:
        patch_type, patch_size = self.config.train_mask_patch
        errors = []
        start_idxs = [0]
        for pred, target, instance_map in zip(preds, targets, instance_maps):
            b, c, h, w = pred.shape
            error = []
            for model_type, error_type, cls_type, cls_threshold, valid_type in self.config.train_mask_errors:
                key = f"{model_type}_{error_type}"
                error.append(
                    self.error_extractors[key].forward(pred, target, 'bilinear').mean(dim=1, keepdim=True) # (1, 1, h, w)
                )
            error = torch.cat(error, dim=1) # (1, e, h, w)

            if patch_type == 'patch':
                num_h, num_w = (h + patch_size - 1) // patch_size, (w + patch_size - 1) // patch_size
                padded_h, padded_w = num_h * patch_size, num_w * patch_size
                top, left = (padded_h - h) // 2, (padded_w - w) // 2
                if padded_h != h or padded_w != w:
                    error = F.pad(error, (left, padded_w - left - w, top, padded_h - top - h), mode='reflect')
                if patch_size > 1:
                    error = F.avg_pool2d(error, kernel_size=patch_size, stride=patch_size)
                error = error.reshape(error.shape[1], -1).permute(1, 0) # (h' * w', e)
                errors.append(error)
            elif patch_type == 'instance':
                label: Tensor = torch.unique(instance_map, sorted=True)
                label = label[label >= 0]
                instance_mask = (instance_map == label.reshape(1, -1, 1, 1)).to(dtype=torch.float32) # (1, m, h, w)
                error = (error.unsqueeze(1) * instance_mask.unsqueeze(2)).sum(dim=(-2, -1)) # (1, m, e)
                error = error / instance_mask.sum(dim=(-2, -1)).unsqueeze(-1).clamp_min(torch.finfo(error.dtype).eps) # (1, m, e)
                errors.append(error.squeeze(0)) # (m, e)
            else:
                raise ValueError(f"Unknown patch type: {patch_type}")
            start_idxs.append(start_idxs[-1] + errors[-1].shape[0])

        errors = torch.cat(errors, dim=0).cpu().numpy() # (N, e)
        valid_mask = []
        for i, (model_type, error_type, cls_type, cls_threshold, valid_type) in enumerate(self.config.train_mask_errors):
            error = errors[:, i : i + 1] # (N, 1)
            valid_mask.append(valid_type)
            error_min, error_max = error.min(), error.max()
            error = (error - error_min) / max(error_max - error_min, np.finfo(error.dtype).eps)
            if cls_type == 'gmm':
                gmm = GaussianMixture(n_components=2, max_iter=20, tol=1e-2, reg_covar=5e-4).fit(error)
                proba = gmm.predict_proba(error)[:, gmm.means_.sum(axis=-1).argmax()].reshape(-1, 1)
                errors[:, i : i + 1] = (proba > 0.5).astype(errors.dtype)
            elif cls_type == 'quantile':
                if cls_threshold <= 0:
                    cls_threshold = 1 - np.mean(errors[:, :i])
                errors[:, i : i + 1] = (error > np.quantile(error, cls_threshold, axis=0, keepdims=True)).astype(errors.dtype)
            else:
                raise ValueError(f"Unknown classification type: {cls_type}")
        errors = torch.tensor(errors, dtype=torch.float32, device=self.device) # (N, e)
        valid_mask = torch.tensor(valid_mask, dtype=torch.bool, device=self.device) # (e,)
        errors = errors[:, valid_mask].max(dim=1, keepdim=True).values # (N, 1)

        masks = []
        for i, (pred, target, instance_map) in enumerate(zip(preds, targets, instance_maps)):
            error = errors[start_idxs[i] : start_idxs[i + 1]]
            if patch_type == 'patch':
                h, w = pred.shape[-2:]
                num_h, num_w = (h + patch_size - 1) // patch_size, (w + patch_size - 1) // patch_size
                padded_h, padded_w = num_h * patch_size, num_w * patch_size
                top, left = (padded_h - h) // 2, (padded_w - w) // 2
                error = error.reshape(1, 1, num_h, num_w)
                if num_h != padded_h or num_w != padded_w:
                    error = F.interpolate(error, size=(padded_h, padded_w), mode='nearest') # (1, 1, h', w')
                error = error[:, :, top : top + h, left : left + w] # (1, 1, h, w)
            elif patch_type == 'instance':
                label: Tensor = torch.unique(instance_map, sorted=True)
                label = label[label >= 0]
                instance_mask = (instance_map == label.reshape(1, -1, 1, 1)).to(dtype=torch.float32) # (1, m, h, w)
                error = (error.reshape(1, -1, 1, 1) * instance_mask).max(dim=1, keepdim=True).values # (1, 1, h, w)
            else:
                raise ValueError(f"Unknown patch type: {patch_type}")

            refine_type, refine_size = self.config.train_mask_refine
            if refine_type == 'patch':
                h, w = error.shape[-2:]
                num_h, num_w = (h + refine_size - 1) // refine_size, (w + refine_size -1) // refine_size
                padded_h, padded_w = num_h * refine_size, num_w * refine_size
                top, left = (padded_h - h) // 2, (padded_w - w) // 2
                if padded_h != h or padded_w != w:
                    error = F.pad(error, (left, padded_w - left - w, top, padded_h - top - h), mode='reflect')
                if refine_size > 1:
                    error = F.avg_pool2d(error, kernel_size=refine_size, stride=refine_size)
                    error = F.interpolate(error, size=(padded_h, padded_w), mode='nearest')
                error = error[:, :, top : top + h, left : left + w] # (1, 1, h, w)
            elif refine_type == 'instance':
                label: Tensor = torch.unique(instance_maps[i], sorted=True)
                label = label[label >= 0]
                instance_mask = (instance_map == label.reshape(1, -1, 1, 1)).to(dtype=torch.float32) # (1, m, h, w)
                error = (error * instance_mask).sum(dim=(-2, -1), keepdim=True) # (1, m, 1, 1)
                error = error / instance_mask.sum(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(error.dtype).eps) # (1, m, 1, 1)
                error = (error * instance_mask).max(dim=1, keepdim=True).values # (1, 1, h, w)
            else:
                raise ValueError(f"Unknown refine type: {refine_type}")

            kernel_size = self.config.train_mask_enlarge_size
            if kernel_size > 0:
                error = F.max_pool2d(error, kernel_size=kernel_size, stride=1, padding=kernel_size // 2) # (1, 1, h, w)
            masks.append(((error <= 0.5).to(torch.float32))) # (1, 1, h, w)
        return masks

    @torch.no_grad()
    def get_mask(
        self,
        model_key: str | int,
        image_ids: Tensor,
        reference: Tensor,
    ) -> Tensor:
        masks: dict[int, Tensor] = self.stats[model_key]['mask']
        error_mask = torch.stack([
            masks[img_idx] if img_idx in masks else torch.ones_like(reference[0, :1])
            for img_idx in image_ids.flatten().tolist()
        ], dim=0)
        if self.config.train_mask_exp:
            alpha = np.exp(-self.config.train_mask_exp_beta * self.step / self.config.max_step)
            error_mask = alpha + (1 - alpha) * error_mask
        return error_mask

    def generate_background(
        self,
        height: int,
        width: int,
        background_type: Literal['white', 'black', 'gray', 'rand_image', 'rand_pixel'],
    ) -> Tensor:
        if background_type == 'white':
            background = torch.ones(1, 3, height, width, dtype=torch.float32, device=self.device)
        elif background_type == 'black':
            background = torch.zeros(1, 3, height, width, dtype=torch.float32, device=self.device)
        elif background_type == 'gray':
            background = torch.ones(1, 3, height, width, dtype=torch.float32, device=self.device) * 0.5
        elif background_type == 'rand_image':
            background = torch.rand(1, 3, 1, 1, dtype=torch.float32, device=self.device).repeat(1, 1, height, width)
        elif background_type == 'rand_pixel':
            background = torch.rand(1, 3, height, width, dtype=torch.float32, device=self.device)
        return background

    def render_image(
        self,
        model_key: str | int,
        batch: dict[str, Tensor],
        background_type: Literal['white', 'black', 'gray', 'rand_image', 'rand_pixel'],
        appearance_type: Literal['index', 'mean', 'zero', 'none'],
        exposure_type: Literal['index', 'mean', 'none'],
        noise_scale: Optional[float],
    ) -> tuple[dict[str, Tensor], dict[str, Any]]:
        height, width = batch['image'].shape[-2:]
        sh_degree = min(self.step // self.config.sh_degree_interval, self.config.max_sh_degree)
        background = self.generate_background(height, width, background_type)
        color_gt, alpha_gt = torch.split(batch['image'], [3, 1], dim=1)
        color_gt = alpha_gt * color_gt + (1 - alpha_gt) * background
        invdepth_gt = batch['invdepth'] if 'invdepth' in batch else torch.ones_like(alpha_gt)
        mask_gt = batch['mask'] if 'mask' in batch else torch.ones_like(alpha_gt)
        color_pred, alpha_pred, depth_pred, info = self.gaussians_dict[model_key].forward(
            frame_ids=batch['img_idx'],
            camtoworlds=batch['camtoworld'],
            Ks=batch['K'],
            width=width,
            height=height,
            sh_degree=sh_degree,
            appearance_type=appearance_type,
            exposure_type=exposure_type,
            noise_scale=noise_scale,
        )
        color_pred = color_pred + (1 - alpha_pred) * background # alpha_pred has been included in color_pred
        invdepth_pred = 1 / (depth_pred + torch.finfo(depth_pred.dtype).eps)
        mask_pred = self.get_mask(
            model_key=model_key,
            image_ids=batch['img_idx'],
            reference=color_gt,
        )
        output_dict = {
            'color_pred': color_pred, 'color_gt': color_gt,
            'invdepth_pred': invdepth_pred, 'invdepth_gt': invdepth_gt,
            'alpha_pred': alpha_pred, 'alpha_gt': alpha_gt,
            'mask_pred': mask_pred, 'mask_gt': mask_gt,
        }
        return output_dict, info

    def train(self) -> None:
        with open(self.output_dir / "config.yml", "w") as fp:
            yaml.safe_dump(vars(self.config), fp, sort_keys=False, indent=2)
        tb_writer = SummaryWriter(self.output_dir / "tb")
        if self.config.cluster_type != 'none':
            print(f"Loading pixel clustering with {self.config.cluster_type} ...")
            self.data_parser.get_clusters(
                frame_indices=self.data_parser.train_indices,
                cluster_type=self.config.cluster_type,
                n_clusters=self.config.cluster_num,
                device=self.device,
                save_path=self.output_dir / "clusters",
            )

        optimizer_dict: dict[str | int, dict[str, Optimizer]] = defaultdict(lambda: {})
        scheduler_dict: dict[str | int, dict[str, LRScheduler]] = defaultdict(lambda: {})
        manager_dict: dict[str | int, GaussianManager] = {}
        trainloader_dict: dict[str | int, DataLoader] = {}
        trainiter_dict: dict[str | int, iter] = {}
        for model_idx, model_key in enumerate(self.gaussians_dict):
            for name, info in self.config.optim_infos.items():
                if name in self.gaussians_dict[model_key].params:
                    lr_scale = self.data_parser.camera_extent if name == "coords" else 1.0
                    params = [self.gaussians_dict[model_key].params[name]]
                else:
                    lr_scale = 1.0
                    attr = getattr(self.gaussians_dict[model_key], name, None)
                    if isinstance(attr, nn.Module):
                        params = list(attr.parameters())
                    elif isinstance(attr, nn.Parameter):
                        params = [attr]
                    else:
                        continue
                if len(params) > 0:
                    optimizer_dict[model_key][name] = Adam(
                        [{"params": params, "lr": info['lr'] * lr_scale}],
                        eps=1e-15,
                        weight_decay=info['weight_decay']
                    )
                    scheduler_dict[model_key][name] = get_coswarm_expon_scheduler(
                        optimizer=optimizer_dict[model_key][name],
                        lr_mult=info['mult'],
                        max_step=self.config.max_step,
                        delay_mult=info['delay_mult'],
                        delay_step=info['delay_step']
                    )
            manager_dict[model_key] = GaussianManager(
                gaussians=self.gaussians_dict[model_key],
                optimizers=optimizer_dict[model_key],
                scene_scale=self.data_parser.camera_extent,
                absgrad=self.config.absgrad,
                refine_start_step=self.config.refine_start_step,
                refine_stop_step=self.config.refine_stop_step,
                refine_every=self.config.refine_every,
                reset_start_step=self.config.reset_start_step,
                reset_every=self.config.reset_every,
                clone_num=self.config.clone_num,
                split_num=self.config.split_num,
                large_point_split=self.config.large_point_split,
                large_point_prune=self.config.large_point_prune,
                error_spawn_threshold=self.config.error_spawn_threshold,
                error_prune_threshold=self.config.error_prune_threshold,
                scale_split_percent=self.config.scale_split_percent,
                scale_large_percent=self.config.scale_large_percent,
                radii_split_threshold=self.config.radii_split_threshold,
                radii_large_threshold=self.config.radii_large_threshold,
                opacity_clone_correction=self.config.opacity_clone_correction,
                opacity_split_correction=self.config.opacity_split_correction,
                opacity_prune_threshold=self.config.opacity_prune_threshold,
                opacity_reset_sub=self.config.opacity_reset_sub,
                opacity_reset_min=self.config.opacity_reset_min,
                opacity_reset_max=self.config.opacity_reset_max,
            )
            trainloader_dict[model_key] = DataLoader(
                self.trainset, batch_size=self.config.batch_size,
                shuffle=True, num_workers=4,
                worker_init_fn=seed_worker,
                generator=torch.Generator().manual_seed(self.config.random_seed + model_idx),
                persistent_workers=True, pin_memory=True
            )
            trainiter_dict[model_key] = iter(trainloader_dict[model_key])

        multi_manager = MultiGaussianManager(
            gaussians=self.gaussians_dict,
            optimizers=optimizer_dict,
            managers=manager_dict,
            regularize=self.config.regularize,
            regularize_start_step=self.config.regularize_start_step,
            regularize_stop_step=self.config.regularize_stop_step,
            regularize_every=self.config.regularize_every,
            regularize_distance_quantile=self.config.regularize_distance_quantile,
        )

        for model_key in self.gaussians_dict:
            self.stats[model_key]['mask'] = {}

        pbar = tqdm(range(self.step + 1, self.config.max_step + 1), desc="Training", ncols=100)
        milestones = np.array(self.config.train_mask_update_milestones)
        last_update_mask = -1
        for self.step in pbar:
            output_dict: dict[str | int, dict[str, Tensor]] = {}
            info_dict: dict[str, dict[str, Any]] = {}
            sh_degree = min(self.step // self.config.sh_degree_interval, self.config.max_sh_degree)
            interval = self.config.train_mask_update_intervals[(self.step > milestones).sum()]
            if self.config.train_mask != 'none' and self.step >= self.config.train_mask_warmup and self.step % interval == 0:
                is_update_mask = True
            else:
                is_update_mask = False
            if self.step >= self.config.reset_start_step and self.step <= self.config.refine_stop_step \
                and self.config.reset_every > 0 and (self.step - 1) % self.config.reset_every < self.config.train_mask_after_reset:
                is_update_mask = False
            for model_key in self.gaussians_dict:
                try:
                    batch = next(trainiter_dict[model_key])
                except StopIteration:
                    trainiter_dict[model_key] = iter(trainloader_dict[model_key])
                    batch = next(trainiter_dict[model_key])
                batch = {k: v.to(self.device) if isinstance(v, Tensor) else v for k, v in batch.items()}
                output, info = self.render_image(
                    model_key=model_key,
                    batch=batch,
                    background_type=self.config.train_background,
                    appearance_type=self.config.train_appearance_type,
                    exposure_type=self.config.train_exposure_type,
                    noise_scale=self.config.train_noise_scale,
                )
                info['means2d'].retain_grad()
                output_dict[model_key] = output
                info_dict[model_key] = info

                if is_update_mask:
                    last_update_mask = self.step
                    with torch.no_grad():
                        indices = []
                        preds = []
                        gts = []
                        instance_masks = []
                        if self.config.train_mask == 'single':
                            indices.append(batch['img_idx'].item())
                            preds.append(output['color_pred'].detach())
                            gts.append(output['color_gt'].detach())
                            instance_masks.append(batch['instance_mask'].detach() if 'instance_mask' in batch else None)
                        elif self.config.train_mask == 'all':
                            for i in range(len(self.trainset)):
                                batch = self.trainset[i]
                                batch = {k: v.unsqueeze(0).to(self.device) if isinstance(v, Tensor) else v for k, v in batch.items()}
                                output, _ = self.render_image(
                                    model_key=model_key,
                                    batch=batch,
                                    background_type=self.config.train_background,
                                    appearance_type=self.config.train_appearance_type,
                                    exposure_type=self.config.train_exposure_type,
                                    noise_scale=self.config.train_noise_scale,
                                )
                                indices.append(batch['img_idx'].item())
                                preds.append(output['color_pred'].detach())
                                gts.append(output['color_gt'].detach())
                                instance_masks.append(batch['instance_mask'].detach() if 'instance_mask' in batch else None)
                        else:
                            raise ValueError(f"Unknown train_mask type: {self.config.train_mask}")
                        masks = self.generate_masks(preds, gts, instance_masks)
                        beta = self.config.train_mask_ema_beta
                        for frame_id, new_mask in zip(indices, masks):
                            if frame_id in self.stats[model_key]['mask']:
                                new_mask = beta * self.stats[model_key]['mask'][frame_id] + (1 - beta) * new_mask[0]
                            else:
                                new_mask = new_mask[0]
                            self.stats[model_key]['mask'][frame_id] = new_mask
                    del indices, preds, gts, instance_masks, masks

            losses: list[Tensor] = []
            tb_infos: dict[str, int | float] = {}
            pbar_infos: dict[str, str] = {}
            for model_key in self.gaussians_dict:
                output = output_dict[model_key]
                mask_key = 'mask_pred' if self.config.train_mask != 'none' else 'mask_gt'
                mask = torch.bernoulli(output[mask_key]).to(torch.float32)
                tb_infos[f'mask_model{model_key}'] = mask.mean().item()

                sub_losses: list[Tensor] = []
                for data_type, loss_type, loss_mult in self.config.loss_lambdas:
                    pred = output[f'{data_type}_pred'] * mask
                    gt = output[f'{data_type}_gt'] * mask

                    if loss_type == 'l1':
                        loss = F.l1_loss(pred, gt, reduction='mean')
                    elif loss_type == 'l2':
                        loss = F.mse_loss(pred, gt, reduction='mean')
                    elif loss_type == 'ssim':
                        loss = 1 - fused_ssim_func(pred, gt, padding='valid')
                    else:
                        raise ValueError()
                    tb_infos[f'loss_{data_type}_{loss_type}_model{model_key}'] = loss.item()
                    sub_losses.append(loss_mult * loss)

                sub_loss = sum(sub_losses)
                losses.append(sub_loss)
                pbar_infos[f"model{model_key}"] = f"{sub_loss.item():.3f}"
                tb_infos[f"loss_model{model_key}"] = sub_loss.item()
                tb_infos[f"point_num_model{model_key}"] = self.gaussians_dict[model_key].point_num

            loss = sum(losses)
            loss.backward()
            pbar_infos['sh'] = f"{sh_degree:01d}"
            pbar_infos['update_m'] = f"{last_update_mask:06d}"
            pbar.set_postfix(pbar_infos)
            if self.config.tb_every > 0 and self.step % self.config.tb_every == 0:
                for key, val in tb_infos.items():
                    tb_writer.add_scalar(f"train/{key}", val, self.step)
                tb_writer.add_scalar("train/loss", loss.item(), self.step)
                tb_writer.add_scalar("train/mem", torch.cuda.max_memory_allocated() / 1024**3, self.step)

            for model_key in self.gaussians_dict:
                gaussians = self.gaussians_dict[model_key]
                optimizer = optimizer_dict[model_key]
                scheduler = scheduler_dict[model_key]
                manager = manager_dict[model_key]
                info = info_dict[model_key]
                # optimize
                for optim in optimizer.values():
                    optim.step()
                    optim.zero_grad(set_to_none=True)
                for sched in scheduler.values():
                    sched.step()
                # update
                update_info = manager.update(self.step, info)
                if len(update_info) > 0:
                    torch.cuda.empty_cache()
                    self.print_func(f"Update Gaussians {model_key}: num={gaussians.point_num} {' '.join([f'{key}={val}' for key, val in update_info.items()])}")
                    for k, v in update_info.items():
                        tb_writer.add_scalar(f"train/{k}_model{model_key}", v, self.step)

            update_info = multi_manager.update(self.step)
            if len(update_info) > 0:
                torch.cuda.empty_cache()
                self.print_func(f"Regularize Gaussians: {' '.join([f'num_{key}={val.point_num}' for key, val in self.gaussians_dict.items()])} {' '.join([f'{key}={val}' for key, val in update_info.items()])}")
                for k, v in update_info.items():
                    tb_writer.add_scalar(f"train/regularize_{k}", v, self.step)

            if self.step in self.config.save_steps or self.step == self.config.max_step:
                self.save_checkpoint()
            if self.step in self.config.eval_steps:
                for model_key in self.gaussians_dict:
                    for eval_type in ['train', 'test']:
                        eval_indices = np.arange(5) * (len(self.trainset if eval_type == 'train' else self.testset) // 5)
                        self.eval(model_key=model_key, eval_type=eval_type, indices=eval_indices, tb_writer=tb_writer)
        pbar.close()

        if self.config.finetune_step > 0:
            self.print_func(f"Extra fine-tuning for {self.config.finetune_step} steps ...")
            del optimizer_dict, scheduler_dict, manager_dict, trainloader_dict, trainiter_dict
            torch.cuda.empty_cache()
            optimizer_dict: dict[str | int, dict[str, Optimizer]] = defaultdict(lambda: {})
            scheduler_dict: dict[str | int, dict[str, LRScheduler]] = defaultdict(lambda: {})
            trainloader_dict: dict[str | int, DataLoader] = {}
            trainiter_dict: dict[str | int, iter] = {}
            for model_idx, model_key in enumerate(self.gaussians_dict):
                for name, info in self.config.finetune_optim_infos.items():
                    if name in self.gaussians_dict[model_key].params:
                        lr_scale = self.data_parser.camera_extent if name == "coords" else 1.0
                        params = [self.gaussians_dict[model_key].params[name]]
                    else:
                        lr_scale = 1.0
                        attr = getattr(self.gaussians_dict[model_key], name, None)
                        if isinstance(attr, nn.Module):
                            params = list(attr.parameters())
                        elif isinstance(attr, nn.Parameter):
                            params = [attr]
                        else:
                            continue
                    if len(params) > 0:
                        optimizer_dict[model_key][name] = Adam(
                            [{"params": params, "lr": info['lr'] * lr_scale}],
                            eps=1e-15,
                            weight_decay=info['weight_decay']
                        )
                        scheduler_dict[model_key][name] = get_coswarm_expon_scheduler(
                            optimizer=optimizer_dict[model_key][name],
                            lr_mult=info['mult'],
                            max_step=self.config.finetune_step,
                            delay_mult=info['delay_mult'],
                            delay_step=info['delay_step']
                        )
                trainloader_dict[model_key] = DataLoader(
                    self.testset, batch_size=self.config.batch_size,
                    shuffle=True, num_workers=4,
                    worker_init_fn=seed_worker,
                    generator=torch.Generator().manual_seed(self.config.random_seed + model_idx),
                    persistent_workers=True, pin_memory=True
                )
                trainiter_dict[model_key] = iter(trainloader_dict[model_key])

            pbar = tqdm(range(self.step + 1, self.config.max_step + self.config.finetune_step + 1), desc="Fine-tuning", ncols=100)
            for self.step in pbar:
                batch_dict: dict[Any, dict[str, Tensor]] = {}
                output_dict: dict[str, Tensor] = {}
                info_dict: dict[str, dict[str, Any]] = {}
                sh_degree = min(self.step // self.config.sh_degree_interval, self.config.max_sh_degree)
                is_update_mask = False
                for model_key in self.gaussians_dict:
                    try:
                        batch = next(trainiter_dict[model_key])
                    except StopIteration:
                        trainiter_dict[model_key] = iter(trainloader_dict[model_key])
                        batch = next(trainiter_dict[model_key])
                    batch = {k: v.to(self.device) if isinstance(v, Tensor) else v for k, v in batch.items()}
                    output, info = self.render_image(
                        model_key=model_key,
                        batch=batch,
                        background_type=self.config.train_background,
                        appearance_type=self.config.train_appearance_type,
                        exposure_type=self.config.train_exposure_type,
                        noise_scale=self.config.train_noise_scale,
                    )
                    info['means2d'].retain_grad()
                    batch_dict[model_key] = batch
                    output_dict[model_key] = output
                    info_dict[model_key] = info

                losses: list[Tensor] = []
                tb_infos: dict[str, int | float] = {}
                pbar_infos: dict[str, str] = {}
                for model_key in self.gaussians_dict:
                    output = output_dict[model_key]
                    mask_key = 'mask_pred' if self.config.train_mask != 'none' else 'mask_gt'
                    mask = torch.bernoulli(output[mask_key]).to(torch.float32)
                    tb_infos[f'mask_model{model_key}'] = mask.mean().item()

                    sub_losses: list[Tensor] = []
                    for data_type, loss_type, loss_mult in self.config.loss_lambdas:
                        pred = output[f'{data_type}_pred'] * mask
                        gt = output[f'{data_type}_gt'] * mask
                        h, w = pred.shape[-2:]
                        pred = pred[..., :w//2]
                        gt = gt[..., :w//2]

                        if loss_type == 'l1':
                            loss = F.l1_loss(pred, gt, reduction='mean')
                        elif loss_type == 'l2':
                            loss = F.mse_loss(pred, gt, reduction='mean')
                        elif loss_type == 'ssim':
                            loss = 1 - fused_ssim_func(pred, gt, padding='valid')
                        else:
                            raise ValueError()
                        tb_infos[f'loss_{data_type}_{loss_type}_model{model_key}'] = loss.item()
                        sub_losses.append(loss_mult * loss)

                    sub_loss = sum(sub_losses)
                    losses.append(sub_loss)
                    pbar_infos[f"model{model_key}"] = f"{sub_loss.item():.3f}"
                    tb_infos[f'loss_model{model_key}'] = sub_loss.item()
                    tb_infos[f"point_num_model{model_key}"] = self.gaussians_dict[model_key].point_num

                loss = sum(losses)
                loss.backward()
                pbar_infos['sh'] = f"{sh_degree:01d}"
                pbar_infos['update_m'] = f"{last_update_mask:06d}"
                pbar.set_postfix(pbar_infos)
                if self.config.tb_every > 0 and self.step % self.config.tb_every == 0:
                    for key, val in tb_infos.items():
                        tb_writer.add_scalar(f"finetune/{key}", val, self.step)
                    tb_writer.add_scalar("finetune/loss", loss.item(), self.step)
                    tb_writer.add_scalar("finetune/mem", torch.cuda.max_memory_allocated() / 1024**3, self.step)

                for model_key in self.gaussians_dict:
                    gaussians = self.gaussians_dict[model_key]
                    optimizer = optimizer_dict[model_key]
                    scheduler = scheduler_dict[model_key]
                    info = info_dict[model_key]
                    # optimize
                    for optim in optimizer.values():
                        optim.step()
                        optim.zero_grad(set_to_none=True)
                    for sched in scheduler.values():
                        sched.step()
                # save checkpoint
                if self.step in self.config.save_steps or self.step == self.config.max_step + self.config.finetune_step:
                    self.save_checkpoint()
                if self.step in self.config.eval_steps:
                    for model_key in self.gaussians_dict:
                        for eval_type in ['train', 'test']:
                            eval_indices = np.arange(5) * (len(self.trainset if eval_type == 'train' else self.testset) // 5)
                            self.eval(model_key=model_key, eval_type=eval_type, indices=eval_indices, tb_writer=tb_writer)
            pbar.close()
        tb_writer.close()

    @torch.no_grad()
    def eval(self, model_key: str | int, eval_type: Literal['train', 'test'], indices: Optional[list[int]], tb_writer: Optional[SummaryWriter]) -> None:
        if eval_type == 'train':
            evalset = self.trainset
            background_type = self.config.train_background
            appearance_type = self.config.train_appearance_type
            exposure_type = self.config.train_exposure_type
            noise_scale = self.config.train_noise_scale
        else:
            evalset = self.testset
            background_type = self.config.test_background
            appearance_type = self.config.test_appearance_type
            exposure_type = self.config.test_exposure_type
            noise_scale = self.config.test_noise_scale
        if indices is None:
            indices = list(range(len(evalset)))

        render_dir = self.render_dir / f"{eval_type}_step{self.step:07d}_model{model_key}"
        canva_dir = self.render_dir / f"{eval_type}_step{self.step:07d}_model{model_key}_canva"
        if tb_writer is None and not render_dir.exists():
            render_dir.mkdir(parents=True)
            canva_dir.mkdir(parents=True)
        metrics_dict = {}
        count_dict = defaultdict(lambda: [])

        pbar = tqdm(indices, desc="Evaling", ncols=100)
        for idx in pbar:
            batch = evalset[idx]
            data_name = self.data_parser.frames[batch['img_idx'].item()].name
            batch = {k: v.unsqueeze(0).to(self.device) if isinstance(v, Tensor) else v for k, v in batch.items()}

            output, _ = self.render_image(
                model_key=model_key,
                batch=batch,
                background_type=background_type,
                appearance_type=appearance_type,
                exposure_type=exposure_type,
                noise_scale=noise_scale,
            )
            for key, val in output.items():
                if key.split('_')[0] in ['color', 'alpha', 'mask']:
                    output[key] = val.clamp(0, 1)

            sub_metrics = self.metrics_func(output['color_pred'], output['color_gt'])
            for key, val in sub_metrics.items():
                sub_metrics[key] = val.item()
                count_dict[key].append(val.item())
            metrics_dict[data_name] = sub_metrics
            pbar.set_postfix({key: f"{val:.4f}" for key, val in sub_metrics.items()})

            renders: dict[str, np.ndarray] = {
                key: val[0].permute(1, 2, 0).cpu().numpy() for key, val in output.items()
            }
            if self.config.render_depth_gray:
                invdepth_pred = renders['invdepth_pred']
                invdepth_gt = renders['invdepth_gt']
                renders['invdepth_pred'] = (invdepth_pred - invdepth_pred.min()) / max(invdepth_pred.max() - invdepth_pred.min(), np.finfo(invdepth_pred.dtype).eps)
                renders['invdepth_gt'] = (invdepth_gt - invdepth_gt.min()) / max(invdepth_gt.max() - invdepth_gt.min(), np.finfo(invdepth_gt.dtype).eps)
            else:
                renders['invdepth_pred'] = visualize_cmap(
                    renders['invdepth_pred'][..., 0], renders['alpha_pred'][..., 0],
                    curve_fn = lambda x: np.log(np.maximum(x, 1e-6))
                )
                renders['invdepth_gt'] = visualize_cmap(
                    renders['invdepth_gt'][..., 0], renders['alpha_gt'][..., 0],
                    curve_fn = lambda x: np.log(np.maximum(x, 1e-6))
                )

            for key, val in renders.items():
                if val.ndim == 2:
                    val = val[..., None]
                if val.shape[-1] == 1:
                    val = np.repeat(val, 3, axis=-1)
                renders[key] = val

            canva = np.concatenate([
                np.concatenate([
                    renders[f'{k1}_{k2}'] for k1 in ['color', 'mask', 'invdepth', 'alpha']
                ], axis=1) for k2 in ['gt', 'pred']
            ], axis=0)

            if tb_writer is not None:
                tb_writer.add_image(
                    f"{eval_type}/{data_name}",
                    np.transpose(canva, (2,0,1)),
                    self.step
                )
            else:
                for key, val in renders.items():
                    save_image(render_dir / f"{data_name}_{key}.png", val)
                save_image(canva_dir / f"{data_name}.png", canva)

        pbar.close()
        for key, vals in count_dict.items():
            count_dict[key] = np.mean(vals)
        count_dict['point_num'] = self.gaussians_dict[model_key].point_num
        if tb_writer is not None:
            for key, val in count_dict.items():
                tb_writer.add_scalar(f"{eval_type}/{key}_model{model_key}", count_dict[key], self.step)
        else:
            with open(self.stat_dir / f"eval_{eval_type}_step{self.step:07d}_model{model_key}.json", "w") as fp:
                json.dump(count_dict, fp, indent=2)
            with open(self.stat_dir / f"eval_{eval_type}_step{self.step:07d}_model{model_key}_per.json", "w") as fp:
                json.dump(metrics_dict, fp, indent=2)

        self.print_func(f"Eval {eval_type} ({model_key}): {' '.join([f'{key}={val:.4f}' for key, val in count_dict.items()])}")

    @torch.no_grad()
    def save_checkpoint(self, model_keys: None | str | int | list[str | int] = None) -> None:
        if not isinstance(model_keys, list):
            model_keys = list(self.gaussians_dict.keys()) if model_keys is None else [model_keys]
        for model_key in model_keys:
            point_num = self.gaussians_dict[model_key].point_num
            saved_data = {
                "step": self.step,
                "point_num": point_num,
                "gaussians": self.gaussians_dict[model_key].state_dict(),
                "stats": self.stats[model_key],
            }
            torch.save(saved_data, self.ckpt_dir / f"step{self.step:07d}_model{model_key}.pt")
            self.print_func(f"Save Gaussians {model_key}: point_num={point_num}")

    @torch.no_grad()
    def load_checkpoint(self, step: int, model_keys: None | str | int | list[str | int] = None) -> None:
        if not isinstance(model_keys, list):
            model_keys = list(self.gaussians_dict.keys()) if model_keys is None else [model_keys]
        if step == -1:
            step = max([
                int(ckpt_path.stem.split('_')[0][4:]) for ckpt_path in self.ckpt_dir.glob("step*_model*.pt")
            ])

        for model_key in model_keys:
            ckpt_path = self.ckpt_dir / f"step{step:07d}_model{model_key}.pt"
            ckpt_dict = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            point_num = ckpt_dict["point_num"]
            self.gaussians_dict[model_key].resize(point_num)
            self.gaussians_dict[model_key].load_state_dict(ckpt_dict["gaussians"])
            self.stats[model_key] = ckpt_dict["stats"]
            self.step = ckpt_dict["step"]
            self.print_func(f"Load Gaussians {model_key}: step={self.step} point_num={point_num}")
            del ckpt_dict
        torch.cuda.empty_cache()


if __name__ == "__main__":
    config = tyro.cli(TrainConfig, use_underscores = True)
    runner = Runner(config=config, local_rank=0)
    if len(config.test_steps) == 0:
        runner.train()
    else:
        for step in config.test_steps:
            runner.load_checkpoint(step)
            for model_idx in range(config.model_num):
                runner.eval(model_idx, config.test_data_split, None, None)
