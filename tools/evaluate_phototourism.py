import json
from pathlib import Path

import numpy as np
import torch
import tyro
from PIL import Image
from torchmetrics import MetricCollection
from torchmetrics.image import (
    LearnedPerceptualImagePatchSimilarity,
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
)


SCENE_NAMES = ["brandenburg_gate", "sacre_coeur", "trevi_fountain"]
METRIC_NAMES = ["lpips", "psnr", "ssim"]


def load_image(path: Path, device: str) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.float32)
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    return (tensor * 255 + 0.5).clamp(0, 255).floor() / 255


def main(output_dir: Path, step: int = 33_000, model: int = 0) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metrics = MetricCollection({
        "psnr": PeakSignalNoiseRatio(data_range=1.0),
        "ssim": StructuralSimilarityIndexMeasure(data_range=1.0),
        "lpips": LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True),
    }).to(device)

    render_name = f"test_step{step:07d}_model{model}"
    scene_results = {}

    for scene_name in SCENE_NAMES:
        scene_dir = output_dir / scene_name
        render_dir = scene_dir / "renders" / render_name
        gt_paths = sorted(render_dir.glob("*_color_gt.png"))
        per_image = {}
        values = {name: [] for name in METRIC_NAMES}
        with torch.inference_mode():
            for gt_path in gt_paths:
                data_name = gt_path.name.removesuffix("_color_gt.png")
                gt = load_image(gt_path, device)
                pred = load_image(render_dir / f"{data_name}_color_pred.png", device)
                width = gt.shape[-1]
                metrics.reset()
                output = metrics(pred[..., width // 2:], gt[..., width // 2:])
                per_image[data_name] = {
                    name: output[name].item() for name in METRIC_NAMES
                }
                for name in METRIC_NAMES:
                    values[name].append(per_image[data_name][name])

        scene_result = {
            name: float(np.mean(values[name])) for name in METRIC_NAMES
        }
        scene_results[scene_name] = scene_result

        stats_dir = scene_dir / "stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        stats_name = f"eval_{render_name}_right"
        with open(stats_dir / f"{stats_name}.json", "w") as fp:
            json.dump(scene_result, fp, indent=2)
        with open(stats_dir / f"{stats_name}_per.json", "w") as fp:
            json.dump(per_image, fp, indent=2)

    print(f"{'scene':20s} {'PSNR':>10s} {'SSIM':>10s} {'LPIPS':>10s}")
    for scene_name in SCENE_NAMES:
        result = scene_results[scene_name]
        print(
            f"{scene_name:20s} {result['psnr']:10.4f} "
            f"{result['ssim']:10.4f} {result['lpips']:10.4f}"
        )

    average = {
        name: float(np.mean([scene_results[scene][name] for scene in SCENE_NAMES]))
        for name in METRIC_NAMES
    }
    print(
        f"{'average':20s} {average['psnr']:10.4f} "
        f"{average['ssim']:10.4f} {average['lpips']:10.4f}"
    )


if __name__ == "__main__":
    tyro.cli(main, use_underscores=True)
