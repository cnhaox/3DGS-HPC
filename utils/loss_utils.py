from typing import Literal, Optional
import torch
from torch import Tensor
import torch.nn.functional as F
from fused_ssim import FusedSSIMMap

def fused_ssim_func(
    img1: Tensor,
    img2: Tensor,
    padding: Literal['valid', 'same'] = 'same',
    train: bool = True,
    reduction: Literal['none', 'mean', 'sum'] = 'mean',
) -> Tensor:
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    img1 = img1.contiguous()
    map: Tensor = FusedSSIMMap.apply(C1, C2, img1, img2, padding, train)
    if reduction == 'mean':
        map = map.mean()
    elif reduction == 'sum':
        map = map.sum()
    elif reduction == 'none':
        pass
    else:
        raise ValueError(f"Invalid reduction mode: {reduction}. Supported modes are 'none', 'mean', and 'sum'.")
    return map

def get_gaussian_kernel(
    kernel_size: int,
    sigma: float,
    dtype: torch.dtype,
    device: torch.device | str
) -> Tensor:
    dist = torch.arange((1 - kernel_size) / 2, (1 + kernel_size) / 2, 1, dtype=dtype, device=device)
    gauss = torch.exp(-torch.pow(dist / sigma, 2) / 2)
    return gauss / gauss.sum()

def get_ssim_map(
    img1: Tensor,
    img2: Tensor,
    weight: Tensor,
    padding: Literal['valid', 'same'] = 'same',
    kernel_size: int = 11,
    k1: float = 0.01,
    k2: float = 0.03,
    sigma: float = 1.5,
    gaussian_kernel: bool = True,
    divide_components: bool = False
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    C1 = k1 ** 2
    C2 = k2 ** 2
    C3 = C2 / 2
    channel = img1.shape[1]
    weight_ = weight.expand_as(img1)
    if gaussian_kernel:
        kernel = get_gaussian_kernel(kernel_size, sigma, img1.dtype, img1.device).unsqueeze(0) # (1, kernel_size)
        kernel = torch.matmul(kernel.t(), kernel).expand(channel, 1, kernel_size, kernel_size).contiguous()
    else:
        kernel = torch.ones(channel, 1, kernel_size, kernel_size, dtype=img1.dtype, device=img1.device) / (kernel_size ** 2)

    eps = torch.finfo(weight_.dtype).eps
    denom = F.conv2d(weight_, kernel, padding=padding, groups=channel).clamp_min(eps)

    mu1 = F.conv2d(weight_ * img1, kernel, padding=padding, groups=channel) / denom
    mu2 = F.conv2d(weight_ * img2, kernel, padding=padding, groups=channel) / denom
    mu11 = mu1 * mu1
    mu22 = mu2 * mu2
    mu12 = mu1 * mu2

    sigma11 = F.conv2d(weight_ * img1 * img1, kernel, padding=padding, groups=channel) / denom - mu11
    sigma22 = F.conv2d(weight_ * img2 * img2, kernel, padding=padding, groups=channel) / denom - mu22
    sigma12 = F.conv2d(weight_ * img1 * img2, kernel, padding=padding, groups=channel) / denom - mu12
    if divide_components:
        sigma12_prod = (sigma11.clamp_min(0) * sigma22.clamp_min(0)).sqrt()
        l = (2 * mu12 + C1) / (mu11 + mu22 + C1)
        c = (2 * sigma12_prod + C2) / (sigma11 + sigma22 + C2)
        s = (sigma12 + C3) / (sigma12_prod + C3)
        return l, c, s
    else:
        ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / ((mu11 + mu22 + C1) * (sigma11 + sigma22 + C2))
        return ssim_map

def ssim_loss(
    pred: Tensor,
    target: Tensor,
    weight: Optional[Tensor] = None,
    padding: Literal['valid', 'same'] = 'valid',
    kernel_size: int = 11,
    k1: float = 0.01,
    k2: float = 0.03,
    sigma: float = 1.5,
    gaussian_kernel: bool = True,
    divide_components: bool = False,
    reduction: Literal['none', 'mean', 'sum'] = 'mean',
) -> Tensor:
    weight_ = torch.ones_like(target) if weight is None else weight.expand_as(target)
    ssim_map = get_ssim_map(
        pred, target, weight_,
        padding=padding,
        kernel_size=kernel_size,
        k1=k1, k2=k2, sigma=sigma,
        gaussian_kernel=gaussian_kernel,
        divide_components=divide_components
    )
    if divide_components:
        error = (1 - ssim_map[0]) * (1 - ssim_map[1]) * (1 - ssim_map[2])
    else:
        error = 1 - ssim_map
    if reduction == 'mean':
        loss = error.mean()
    elif reduction == 'sum':
        loss = error.sum()
    elif reduction == 'none':
        loss = error
    else:
        raise ValueError()
    return loss
