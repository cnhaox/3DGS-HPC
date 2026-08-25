# The DINOv2 intermediate-layer selection follows Depth Anything V2,
# licensed under Apache-2.0; modified for 3DGS-HPC.
# https://github.com/DepthAnything/Depth-Anything-V2/blob/main/depth_anything_v2/dpt.py

from typing import Literal, Callable
import torch
from torch import Tensor, nn
from torch.nn import functional as F
import torchvision.models as models
import torchvision.transforms.functional as TF
from utils.loss_utils import ssim_loss

class _ColorExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model_type: str = 'color'
        self.patch_size: int = 1
        self.transform: Callable[[Tensor], Tensor] = lambda x: x

    def forward(self, input: Tensor) -> list[Tensor]:
        return [input]


class _VGGExtractor(nn.Module):
    def __init__(self, model_type: Literal['vgg16', 'vgg19']) -> None:
        super().__init__()
        if model_type[:5] == 'vgg16':
            layers = list(models.vgg16(weights=models.VGG16_Weights.DEFAULT).features.children())
            self.blocks = nn.ModuleList([
                nn.Sequential(*layers[:4]),
                nn.Sequential(*layers[4:9]),
                nn.Sequential(*layers[9:16]),
                nn.Sequential(*layers[16:23]),
                nn.Sequential(*layers[23:30]),
            ])
        else:
            layers = list(models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.children())
            self.blocks = nn.ModuleList([
                nn.Sequential(*layers[:4]),
                nn.Sequential(*layers[4:9]),
                nn.Sequential(*layers[9:18]),
                nn.Sequential(*layers[18:27]),
                nn.Sequential(*layers[27:36]),
            ])
        self.model_type: str = model_type
        self.patch_size: int = 16
        self.transform: Callable[[Tensor], Tensor] = lambda x: TF.normalize(x, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def forward(self, input: Tensor) -> list[Tensor]:
        outs: list[Tensor] = []
        for i, block in enumerate(self.blocks):
            input = block(input)
            outs.append(input)
        return outs


class _ResNetExtractor(nn.Module):
    def __init__(
        self,
        model_type: Literal['resnet18', 'resnet50', 'resnet101'],
    ) -> None:
        super().__init__()
        if model_type == 'resnet18':
            self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        elif model_type == 'resnet50':
            self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        elif model_type == 'resnet101':
            self.model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        self.model_type: str = model_type
        self.patch_size: int = 32
        self.transform: Callable[[Tensor], Tensor] = lambda x: TF.normalize(x, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def forward(self, input: Tensor) -> list[Tensor]:
        outs: list[Tensor] = []
        x = self.model.conv1(input)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        outs.append(x)
        x = self.model.layer2(x)
        outs.append(x)
        x = self.model.layer3(x)
        outs.append(x)
        x = self.model.layer4(x)
        outs.append(x)
        return outs


class _DINOv2Extractor(nn.Module):
    def __init__(
        self,
        model_type: Literal[
            'dinov2_vits14', 'dinov2_vits14_reg',
            'dinov2_vitb14', 'dinov2_vitb14_reg',
            'dinov2_vitl14', 'dinov2_vitl14_reg',
            'dinov2_vitg14', 'dinov2_vitg14_reg',
        ],
    ) -> None:
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", model_type)
        if 'vits' in model_type:
            self.layer_indices = [2, 5, 8, 11]
        elif 'vitb' in model_type:
            self.layer_indices = [2, 5, 8, 11]
        elif 'vitl' in model_type:
            self.layer_indices = [4, 11, 17, 23]
        elif 'vitg' in model_type:
            self.layer_indices = [9, 19, 29, 39]
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        self.model_type: str = model_type
        self.patch_size: int = 14
        self.transform: Callable[[Tensor], Tensor] = lambda x: TF.normalize(x, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def forward(self, input: Tensor) -> list[Tensor]:
        outs: list[Tensor] = self.model.get_intermediate_layers(input, self.layer_indices, reshape=True)
        return outs


class FeatureExtractor(nn.Module):
    def __init__(
        self,
        model_type: Literal[
            'color',
            'vgg16', 'vgg19',
            'resnet18', 'resnet50', 'resnet101',
            'dinov2_vits14', 'dinov2_vits14_reg',
            'dinov2_vitb14', 'dinov2_vitb14_reg',
            'dinov2_vitl14', 'dinov2_vitl14_reg',
            'dinov2_vitg14', 'dinov2_vitg14_reg',
        ],
    ) -> None:
        super().__init__()
        if model_type == 'color':
            self.feat_extractor = _ColorExtractor()
        elif model_type[:3] == 'vgg':
            self.feat_extractor = _VGGExtractor(model_type=model_type)
        elif model_type[:6] == 'resnet':
            self.feat_extractor = _ResNetExtractor(model_type=model_type)
        elif model_type[:6] == 'dinov2':
            self.feat_extractor = _DINOv2Extractor(model_type=model_type)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        self.model_type: str = model_type

    def forward(self, images: Tensor) -> list[Tensor]:
        _, _, h, w = images.shape
        patch_size = self.feat_extractor.patch_size
        num_h, num_w = max(round(h / patch_size), 1), max(round(w / patch_size), 1)
        resized_h, resized_w = num_h * patch_size, num_w * patch_size
        if h != resized_h or w != resized_w:
            images = F.interpolate(images, size=(resized_h, resized_w), mode='bilinear', align_corners=False)

        x = self.feat_extractor.transform(images)
        return self.feat_extractor.forward(x)


class ErrorExtractor(nn.Module):
    def __init__(
        self,
        model_type: Literal[
            'color',
            'vgg16', 'vgg19',
            'resnet18', 'resnet50', 'resnet101',
            'dinov2_vits14', 'dinov2_vits14_reg',
            'dinov2_vitb14', 'dinov2_vitb14_reg',
            'dinov2_vitl14', 'dinov2_vitl14_reg',
            'dinov2_vitg14', 'dinov2_vitg14_reg',
        ],
        error_type: Literal[
            'l1', 'l2', 'ssim', 'cosine'
        ]
    ) -> None:
        super().__init__()
        self.model_type = model_type
        self.error_type = error_type
        self.feat_extractor = FeatureExtractor(model_type=model_type)

        if error_type == 'l1':
            self.error_fn = lambda in0, in1: F.l1_loss(in0, in1, reduction='none').mean(dim=1, keepdim=True)
        elif error_type == 'l2':
            self.error_fn = lambda in0, in1: F.mse_loss(in0, in1, reduction='none').mean(dim=1, keepdim=True)
        elif error_type == 'ssim':
            self.error_fn = lambda in0, in1: ssim_loss(in0, in1, padding='same', reduction='none').mean(dim=1, keepdim=True)
        elif error_type == 'cosine':
            self.error_fn = lambda in0, in1: 1 - F.cosine_similarity(in0, in1, dim=1).unsqueeze(1)
        else:
            raise ValueError(f"Unknown error type: {error_type}")

    def forward(self, in0: Tensor, in1: Tensor, upsample_mode: Literal['bilinear', 'nearest'] = 'bilinear') -> Tensor:
        b, c, h, w = in0.shape
        assert in0.shape == in1.shape, f"Input shapes do not match: {in0.shape} vs {in1.shape}"

        feats0, feats1 = self.feat_extractor.forward(in0), self.feat_extractor.forward(in1)
        errors = []
        for f0, f1 in zip(feats0, feats1):
            error = self.error_fn(f0, f1)
            if error.shape[2] != h or error.shape[3] != w:
                align_corners = None if upsample_mode == 'nearest' else False
                error = F.interpolate(error, size=(h, w), mode=upsample_mode, align_corners=align_corners)
            errors.append(error)
        errors = torch.cat(errors, dim=1)
        return errors
