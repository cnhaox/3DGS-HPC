from typing import Optional, Callable, Literal, Any
from math import ceil
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import Optimizer

from sklearn.neighbors import NearestNeighbors
from gsplat.rendering import rasterization

from utils.sh_utils import RGB2SH
from utils.scene_utils import knn
from utils.math_utils import normalized_quat_to_rotmat

class GaussianModel(nn.Module):
    def __init__(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        opacities: np.ndarray,
        max_sh_degree: int,
        near_plane: float,
        far_plane: float,
        packed: bool,
        absgrad: bool,
        rasterize_mode: Literal["classic", "antialiased"],
        frame_num: int,
        train_exposure: bool,
        train_appearance: bool,
        appearance_feat_dim: int,
        appearance_embed_dim: int,
        appearance_mlp_width: int,
        appearance_mlp_depth: int,
    ) -> None:
        super().__init__()
        self.max_sh_degree = max_sh_degree
        self.near_plane = near_plane
        self.far_plane = far_plane
        self.packed = packed
        self.absgrad = absgrad
        self.rasterize_mode = rasterize_mode

        self.frame_num = frame_num
        self.train_exposure = train_exposure
        self.train_appearance = train_appearance
        self.appearance_feat_dim = appearance_feat_dim
        self.appearance_embed_dim = appearance_embed_dim
        self.appearance_mlp_width = appearance_mlp_width
        self.appearance_mlp_depth = appearance_mlp_depth

        self.scale_activation: Callable[[Tensor], Tensor] = lambda x: torch.exp(x)
        self.opacity_activation: Callable[[Tensor], Tensor] = lambda x: torch.sigmoid(x)
        self.rotation_activation: Callable[[Tensor], Tensor] = lambda x: F.normalize(x, dim=-1)
        self.inv_scale_activation: Callable[[Tensor], Tensor] = lambda x: torch.log(x)
        self.inv_opacity_activation: Callable[[Tensor], Tensor] = lambda x: torch.logit(x, eps=torch.finfo(x.dtype).eps)

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError()
        if colors.ndim != 2 or colors.shape[1] != 3:
            raise ValueError()
        if opacities.ndim != 1:
            raise ValueError()
        if points.shape[0] != colors.shape[0] or points.shape[0] != opacities.shape[0]:
            raise ValueError()

        dtype = torch.float32
        point_num = points.shape[0]
        param_dict = {}

        coords = torch.tensor(points, dtype=dtype).reshape(point_num, 3)
        shs_dc = RGB2SH(torch.tensor(colors, dtype=dtype)).reshape(point_num, 1, 3)
        shs_rest = torch.zeros(point_num, (self.max_sh_degree + 1) ** 2 - 1, 3, dtype=dtype)
        opas = self.inv_opacity_activation(torch.tensor(opacities, dtype=dtype))

        # Initialize the GS size to be the average dist of the 3 nearest neighbors
        dists = torch.tensor(knn(points, points, 4)[0]).to(coords)
        dist_avg = (dists[:, 1:] ** 2).mean(dim = -1).sqrt()   # [N,]
        scales = torch.log(dist_avg).unsqueeze(-1).repeat(1, 3)         # [N, 3]
        rotations = torch.zeros((point_num, 4), dtype=dtype)
        rotations[:, 0] = 1
        # rotations = torch.rand((point_num, 4), dtype=dtype)

        param_dict = {
            'coords': nn.Parameter(coords.contiguous()),        # [N, 3]
            'scales': nn.Parameter(scales.contiguous()),        # [N, 3]
            'opacities': nn.Parameter(opas.contiguous()),       # [N,]
            'rotations': nn.Parameter(rotations.contiguous()),  # [N, 4]
            'shs_dc': nn.Parameter(shs_dc.contiguous()),        # [N, 1, 3]
            'shs_rest': nn.Parameter(shs_rest.contiguous()),    # [N, S, 3]
        }

        if self.train_exposure:
            self.exposures = nn.Parameter(
                torch.zeros(3, 4, dtype=dtype)[None, ...].repeat(self.frame_num, 1, 1).contiguous()
            )
        else:
            self.exposures = None

        if self.train_appearance:
            layers = []
            last_dim = self.appearance_feat_dim + self.appearance_embed_dim
            for i in range(self.appearance_mlp_depth - 1):
                layers.append(nn.Linear(last_dim, self.appearance_mlp_width))
                layers.append(nn.ReLU())
                last_dim = self.appearance_mlp_width
            layers.append(nn.Linear(last_dim, ((self.max_sh_degree + 1) ** 2) * 6))
            nn.init.zeros_(layers[-1].weight)
            nn.init.zeros_(layers[-1].bias)
            self.appearance_embeddings = nn.Embedding(self.frame_num, self.appearance_embed_dim)
            self.appearance_mlp = nn.Sequential(*layers)
            param_dict['appearance_feats'] = nn.Parameter(torch.randn(point_num, self.appearance_feat_dim, dtype=dtype).contiguous())
        else:
            self.appearance_embeddings = None
            self.appearance_mlp = None

        self.params: dict[str, nn.Parameter] = nn.ParameterDict(param_dict)

    @property
    def point_num(self) -> int:
        return self.params['coords'].shape[0]

    def get_positions(self) -> Tensor:
        return self.params['coords']

    def get_shs(self, scale: Optional[Tensor] = None, shift: Optional[Tensor] = None) -> Tensor:
        shs = torch.cat([self.params['shs_dc'], self.params['shs_rest']], dim = 1)
        if scale is not None:
            shs = scale * shs
        if shift is not None:
            shs = shs + shift
        return shs

    def get_scales(self) -> Tensor:
        return self.scale_activation(self.params['scales'])

    def get_opacities(self) -> Tensor:
        return self.opacity_activation(self.params['opacities'])

    def get_rotations(self) -> Tensor:
        return self.rotation_activation(self.params['rotations'])

    def resize(self, new_num: int) -> None:
        old_num = self.point_num
        repeat_num = ceil(new_num / old_num)
        for key, param in self.params.items():
            repeats = [repeat_num] + [1] * (param.dim() - 1)
            new_param = param.repeat(repeats)[:new_num]
            self.params[key] = nn.Parameter(new_param.contiguous())

    def _operate_param_optim(
        self,
        optimizers: dict[str, Optimizer],
        param_fn: Callable[[str, Tensor], Tensor],
        optim_fn: Callable[[str, Tensor], Tensor],
        names: Optional[list[str]] = None,
    ) -> None:
        if names is None:
            names = list(self.params)
        for name in names:
            optimizer = optimizers[name]
            for i, param_group in enumerate(optimizer.param_groups):
                p = param_group["params"][0]
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key != "step":
                        p_state[key] = optim_fn(key, p_state[key])
                p_new = nn.Parameter(param_fn(name, p))
                param_group["params"][0] = p_new
                optimizer.state[p_new] = p_state
                self.params[name] = p_new

    def clone_gs(
        self,
        optimizers: dict[str, Optimizer],
        stats: dict[str, Tensor],
        mask: Tensor,
        clone_num: int,
        opacity_correction: bool,
    ) -> None:
        selected = torch.where(mask)[0]
        n_clone = mask.sum().item()

        def param_fn(name: str, p: Tensor) -> Tensor:
            repeats = [clone_num] + [1] * (p.dim() - 1)
            p_clone = p[selected]
            if name == "opacities" and opacity_correction:
                p_clone = self.inv_opacity_activation(
                    1 - (1 - self.opacity_activation(p_clone)) ** (1 / (clone_num + 1))
                )
                p[selected] = p_clone
            return torch.cat([p, p_clone.repeat(repeats)], dim=0).contiguous()

        def optim_fn(name: str, v: Tensor) -> Tensor:
            # repeats = [clone_num] + [1] * (v.dim() - 1)
            # return torch.cat([v, v[selected].repeat(repeats)], dim=0).contiguous()
            if name == "opacities" and opacity_correction:
                v[selected] = 0
            return torch.cat([v, torch.zeros(clone_num * n_clone, *v.shape[1:]).to(v)], dim=0).contiguous()

        self._operate_param_optim(optimizers, param_fn, optim_fn)
        for k, v in stats.items():
            repeats = [clone_num] + [1] * (v.dim() - 1)
            stats[k] = torch.cat([v, v[selected].repeat(repeats)], dim=0).contiguous()
            # stats[k] = torch.cat([v, torch.zeros(clone_num * n_clone, *v.shape[1:]).to(v)], dim=0).contiguous()

    def split_gs(
        self,
        optimizers: dict[str, Optimizer],
        stats: dict[str, Tensor],
        mask: Tensor,
        split_num: int,
        opacity_correction: bool,
    ) -> None:
        selected = torch.where(mask)[0]
        rest = torch.where(~mask)[0]
        n_split = mask.sum().item()

        scales = self.get_scales()[selected] # [N, 3]
        rotmats = normalized_quat_to_rotmat(self.get_rotations()[selected]) # [N, 3, 3]
        samples = (rotmats @ (scales * torch.randn(split_num, n_split, 3).to(rotmats)).unsqueeze(-1)).squeeze(-1) # [b, N, 3]

        def param_fn(name: str, p: Tensor) -> Tensor:
            repeats = [split_num] + [1] * (p.dim() - 1)
            if name == "coords":
                p_split = (p[selected] + samples).reshape(-1, 3)
            elif name == "scales":
                p_split = self.inv_scale_activation(scales / (0.8 * split_num)).repeat(repeats)
            elif name == "opacities" and opacity_correction:
                p_split = self.inv_opacity_activation(
                    1 - (1 - self.opacity_activation(p[selected])) ** (1 / split_num)
                ).repeat(repeats)
            else:
                p_split = p[selected].repeat(repeats)
            return torch.cat([p[rest], p_split], dim=0).contiguous()

        def optim_fn(name: str, v: Tensor) -> Tensor:
            # repeats = [split_num] + [1] * (v.dim() - 1)
            # return torch.cat([v[rest], v[selected].repeat(repeats)], dim=0).contiguous()
            return torch.cat([v[rest], torch.zeros(split_num * n_split, *v.shape[1:]).to(v)], dim=0).contiguous()

        self._operate_param_optim(optimizers, param_fn, optim_fn)
        for k, v in stats.items():
            repeats = [split_num] + [1] * (v.dim() - 1)
            stats[k] = torch.cat([v[rest], v[selected].repeat(repeats)], dim=0).contiguous()
            # stats[k] = torch.cat([v[rest], torch.zeros(split_num * n_split, *v.shape[1:]).to(v)], dim=0).contiguous()

    def prune_gs(
        self,
        optimizers: dict[str, Optimizer],
        stats: dict[str, Tensor],
        mask: Tensor,
    ) -> None:
        rest = torch.where(~mask)[0]

        def param_fn(name: str, p: Tensor) -> Tensor:
            return p[rest].contiguous()

        def optim_fn(name: str, v: Tensor) -> Tensor:
            return v[rest].contiguous()

        self._operate_param_optim(optimizers, param_fn, optim_fn)
        for k, v in stats.items():
            stats[k] = v[rest].contiguous()

    def reset_gs(
        self,
        optimizers: dict[str, Optimizer],
        mask: Tensor,
        opacity_reset_sub: float,
        opacity_reset_min: float,
        opacity_reset_max: float
    ) -> None:
        selected = torch.where(mask)[0]
        def param_fn(name: str, p: Tensor) -> Tensor:
            p[selected] = self.inv_opacity_activation(
                (self.opacity_activation(p[selected]) - opacity_reset_sub).clamp(opacity_reset_min, opacity_reset_max)
            )
            return p.contiguous()

        def optim_fn(name: str, v: Tensor) -> Tensor:
            return v # torch.zeros_like(v) will limit the performance

        self._operate_param_optim(optimizers, param_fn, optim_fn, ["opacities"])

    def forward(
        self,
        frame_ids: Tensor,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        sh_degree: int,
        appearance_type: Literal["index", "mean", "zero", "none"],
        exposure_type: Literal["index", "mean", "none"],
        noise_scale: Optional[float],
    ) -> tuple[Tensor, Tensor, Tensor, dict]:
        if self.train_appearance and appearance_type != "none":
            feats = self.params['appearance_feats'] # [N, F]
            if appearance_type == "index":
                batch_shape = frame_ids.shape + feats.shape[:-1] # ((B,) N)
                embed = self.appearance_embeddings(frame_ids).unsqueeze(-2) # [(B,) 1, E]
            elif appearance_type == "mean":
                batch_shape = feats.shape[:-1] # (N,)
                embed = torch.mean(self.appearance_embeddings.weight, dim=0, keepdim=True) # [1, E]
            elif appearance_type == "zero":
                batch_shape = feats.shape[:-1] # (N,)
                embed = torch.zeros(1, self.appearance_embed_dim).to(feats) # [1, E]
            else:
                raise ValueError()
            in_tensor = torch.cat([feats.expand(*batch_shape, -1), embed.expand(*batch_shape, -1)], dim=-1) # [(B,) N, F + E]
            scale, shift = self.appearance_mlp(in_tensor).reshape(*batch_shape, -1, 6).chunk(2, -1)
            scale = torch.exp(scale)
        else:
            scale, shift = None, None

        means = self.get_positions().contiguous()
        quats = self.get_rotations().contiguous()
        scales = self.get_scales().contiguous()
        opacities = self.get_opacities().contiguous()
        colors = self.get_shs(scale, shift).contiguous()
        if noise_scale is not None and noise_scale > 0:
            rotmats = normalized_quat_to_rotmat(quats.detach()) # [N, 3, 3]
            noise = (rotmats @ (scales.detach() * torch.randn_like(means)).unsqueeze(-1)).squeeze(-1) # [N, 3]
            means = means + noise_scale * noise

        colors, alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds).contiguous(),
            Ks=Ks.contiguous(),
            width=width,
            height=height,
            near_plane=self.near_plane,
            far_plane=self.far_plane,
            sh_degree=sh_degree,
            packed=self.packed,
            render_mode="RGB+ED",
            absgrad=self.absgrad,
            rasterize_mode=self.rasterize_mode
        )
        depths = colors[..., -1:] # [B, H, W, 1]
        colors = colors[..., :-1] # [B, H, W, 3]
        if self.train_exposure and exposure_type != "none":
            if exposure_type == "index":
                exposures = self.exposures[frame_ids]
            elif exposure_type == "mean":
                exposures = torch.mean(self.exposures, dim=0, keepdim=True)
            else:
                raise ValueError()
            colors = torch.matmul(colors, exposures[:, None, :3, :3] + torch.eye(3).to(exposures)) + exposures[:, None, :3, 3]
        else:
            exposures = None
        info['exposure'] = exposures
        info['appearance_scale'] = scale
        info['appearance_shift'] = shift
        colors = colors.permute(0, 3, 1, 2) # [B, 3, H, W]
        alphas = alphas.permute(0, 3, 1, 2) # [B, 1, H, W]
        depths = depths.permute(0, 3, 1, 2) # [B, 1, H, W]
        return colors, alphas, depths, info

class GaussianManager():
    def __init__(
        self,
        gaussians: GaussianModel,
        optimizers: dict[str, Optimizer],
        # white_background: bool,
        scene_scale: float,
        absgrad: bool,
        refine_start_step: int,
        refine_stop_step: int,
        refine_every: int,
        reset_start_step: int,
        reset_every: int,
        clone_num: int,
        split_num: int,
        large_point_split: bool,
        large_point_prune: bool,
        error_spawn_threshold: float,
        error_prune_threshold: Optional[float],
        scale_split_percent: float,
        scale_large_percent: float,
        radii_split_threshold: Optional[float],
        radii_large_threshold: Optional[float],
        opacity_clone_correction: bool,
        opacity_split_correction: bool,
        opacity_prune_threshold: float,
        opacity_reset_sub: float,
        opacity_reset_min: float,
        opacity_reset_max: float,
    ) -> None:
        super().__init__()
        self.gaussians = gaussians
        self.optimizers = optimizers
        # self.white_background = white_background
        self.absgrad = absgrad
        self.refine_start_step = refine_start_step
        self.refine_stop_step = refine_stop_step
        self.refine_every = refine_every
        self.reset_start_step = reset_start_step
        self.reset_every = reset_every
        self.clone_num = clone_num
        self.split_num = split_num
        self.large_point_split = large_point_split
        self.large_point_prune = large_point_prune
        self.error_spawn_threshold = error_spawn_threshold
        self.error_prune_threshold = error_prune_threshold
        self.scale_split_threshold = scale_split_percent * scene_scale
        self.scale_large_threshold = scale_large_percent * scene_scale
        self.radii_split_threshold = radii_split_threshold
        self.radii_large_threshold = radii_large_threshold
        self.opacity_clone_correction = opacity_clone_correction
        self.opacity_split_correction = opacity_split_correction
        self.opacity_prune_threshold = opacity_prune_threshold
        self.opacity_reset_sub = opacity_reset_sub
        self.opacity_reset_min = opacity_reset_min
        self.opacity_reset_max = opacity_reset_max

        self.stats: dict[str, Tensor] = {
            'refine_count': torch.zeros_like(self.gaussians.params['coords'][..., 0]),
            'refine_grads': torch.zeros_like(self.gaussians.params['coords'][..., 0]),
            'refine_radii': torch.zeros_like(self.gaussians.params['coords'][..., 0]),
            'reset_count': torch.zeros_like(self.gaussians.params['coords'][..., 0]),
        }

    @torch.no_grad()
    def update_stats(self, info: dict[str, Any]) -> None:
        # grads, absgrads = info['means2d'].grad, info['means2d'].absgrad
        grads = info['means2d'].absgrad.clone() if self.absgrad else info['means2d'].grad.clone()
        if self.gaussians.packed:
            # grads / absgrads is [nnz, 2]
            gs_ids = info['gaussian_ids']   # [nnz]
            radii = info['radii']           # [nnz]
        else:
            # grad / absgrads is [C, N, 2]
            sel = info['radii'] > 0         # [C, N]
            gs_ids = torch.where(sel)[1]    # [nnz]
            grads = grads[sel]              # [nnz, 2]
            radii = info['radii'][sel]      # [nnz]
        grad_scale = torch.tensor([info['width'], info['height']]).to(grads) / 2 * info['n_cameras']
        grads = torch.norm(grads * grad_scale, dim=-1)
        radii = radii / float(max(info['width'], info['height'])) # normalize radii to [0, 1] screen space
        self.stats['refine_count'].index_add_(0, gs_ids, torch.ones_like(grads))
        self.stats['refine_grads'].index_add_(0, gs_ids, grads)
        self.stats['refine_radii'][gs_ids] = torch.maximum(self.stats['refine_radii'][gs_ids], radii)
        self.stats['reset_count'].index_add_(0, gs_ids, torch.ones_like(grads))

    def select_large_points(self, scale_threshold: float, radii_threshold: Optional[float] = None) -> Tensor:
        is_large = self.gaussians.get_scales().max(dim=-1).values > scale_threshold
        if radii_threshold is not None:
            is_large |= self.stats['refine_radii'] > radii_threshold
        return is_large

    @torch.no_grad()
    def update(self, step: int, info: dict[str, Any]) -> dict[str, int | None]:
        result = {}
        if step >= self.refine_stop_step:
            return result

        self.update_stats(info)
        # order: prune -> clone -> split -> reset
        if self.refine_every > 0 and step > self.refine_start_step and step % self.refine_every == 0:
            self.stats['refine_grads'] /= self.stats['refine_count'].clamp_min(1)
            # clone
            is_clone = (
                self.stats['refine_grads'] >= self.error_spawn_threshold
            ) & (
                ~self.select_large_points(self.scale_split_threshold, self.radii_split_threshold)
            )
            clone_count = is_clone.sum().item()
            result['n_clone'] = clone_count
            if clone_count > 0:
                self.gaussians.clone_gs(self.optimizers, self.stats, is_clone, self.clone_num, self.opacity_clone_correction)
            del is_clone

            # split
            is_split = (
                self.stats['refine_grads'] >= self.error_spawn_threshold
            ) & (
                self.select_large_points(self.scale_split_threshold, self.radii_split_threshold)
            )
            if step > self.reset_start_step and self.large_point_split:
                is_split |= (
                    self.stats['refine_grads'] >= self.error_spawn_threshold / 10
                ) & (
                    self.select_large_points(self.scale_large_threshold, self.radii_large_threshold)
                )
            split_count = is_split.sum().item()
            result['n_split'] = split_count
            if split_count > 0:
                self.gaussians.split_gs(self.optimizers, self.stats, is_split, self.split_num, self.opacity_split_correction)
            del is_split

            # prune
            is_prune = self.gaussians.get_opacities() < self.opacity_prune_threshold
            if step > self.reset_start_step and self.large_point_prune:
                is_prune |= self.select_large_points(self.scale_large_threshold, self.radii_large_threshold)
            if self.error_prune_threshold is not None:
                is_prune |= self.stats['refine_grads'] < self.error_prune_threshold
            prune_count = is_prune.sum().item()
            result['n_prune'] = prune_count
            if prune_count > 0:
                self.gaussians.prune_gs(self.optimizers, self.stats, is_prune)
            del is_prune

            self.stats['refine_count'].zero_()
            self.stats['refine_grads'].zero_()
            self.stats['refine_radii'].zero_()

        # if self.reset_every > 0 and (
        #     (step >= self.reset_start_step and step % self.reset_every == 0) \
        #         or (step == self.refine_start_step and self.white_background)
        # ):
        if step >= self.reset_start_step and self.reset_every > 0 and step % self.reset_every == 0:
            # reset
            is_reset = self.stats['reset_count'] > -1
            self.gaussians.reset_gs(self.optimizers, is_reset, self.opacity_reset_sub, self.opacity_reset_min, self.opacity_reset_max)
            del is_reset
            self.stats['reset_count'].zero_()

        return result


class MultiGaussianManager():
    def __init__(
        self,
        gaussians: dict[str, GaussianModel],
        optimizers: dict[str, dict[str, Optimizer]],
        managers: dict[str, GaussianManager],
        regularize: bool,
        regularize_start_step: int,
        regularize_stop_step: int,
        regularize_every: int,
        regularize_distance_quantile: float,
    ) -> None:
        super().__init__()
        self.gaussians = gaussians
        self.optimizers = optimizers
        self.managers = managers
        self.regularize = regularize
        self.regularize_start_step = regularize_start_step
        self.regularize_stop_step = regularize_stop_step
        self.regularize_every = regularize_every
        self.regularize_distance_quantile = regularize_distance_quantile

    @torch.no_grad()
    def update(self, step: int) -> dict[str, int | None]:
        result = {}
        if step >= self.regularize_stop_step or len(self.gaussians) < 2 or not self.regularize:
            return result

        if step > self.regularize_start_step and step % self.regularize_every == 0:
            distances = {key: torch.zeros_like(self.gaussians[key].params['coords'][..., 0]) for key in self.gaussians}
            for key_k, gaussians_k in self.gaussians.items():
                model = NearestNeighbors(n_neighbors=1).fit(gaussians_k.params['coords'].cpu().numpy())
                for key_q, gaussians_q in self.gaussians.items():
                    if key_q == key_k:
                        continue
                    dist, _ = model.kneighbors(gaussians_q.params['coords'].cpu().numpy())
                    distances[key_q] += torch.tensor(dist).to(distances[key_q]).mean(dim=-1)
            for key in self.gaussians:
                gaussians = self.gaussians[key]
                optimizer = self.optimizers[key]
                stat = self.managers[key].stats
                dist = distances[key]
                is_prune = dist > torch.quantile(dist, self.regularize_distance_quantile)
                prune_count = is_prune.sum().item()
                result[f'prune_{key}'] = prune_count
                if prune_count > 0:
                    gaussians.prune_gs(optimizer, stat, is_prune)

        return result
