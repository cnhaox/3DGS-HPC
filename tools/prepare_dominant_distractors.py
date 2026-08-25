"""Prepare the dominant-distractor benchmark used in Appendix B.4."""

import shutil
from pathlib import Path

import numpy as np
import tyro
from PIL import Image, ImageDraw


SCENE_NAMES = ["android", "crab2", "statue", "yoda"]


def add_occlusions(image: Image.Image, seed: int) -> tuple[Image.Image, Image.Image]:
    """Cover over half of an image with randomly colored square patches."""
    draw = ImageDraw.Draw(image)
    np.random.seed(seed)

    image_width, image_height = image.size
    block_region = image_width * image_height * 0.5
    block_size = int(np.sqrt(block_region)) // 10
    mask = np.zeros((image_height, image_width, 3), dtype=np.uint8)

    while np.sum(mask[..., 0].astype(np.float32)) / 255 < block_region:
        left = np.random.randint(0, image_width - block_size)
        top = np.random.randint(0, image_height - block_size)
        random_color = tuple(int(value) for value in np.random.choice(range(256), 3))
        draw.rectangle(
            ((left, top), (left + block_size, top + block_size)),
            fill=random_color,
        )
        mask[top : top + block_size, left : left + block_size] = 255

    return image, Image.fromarray(mask)


def main(data_dir: Path):
    """Create the four ``*_occ`` scenes used for dominant-distractor evaluation.

    Args:
        data_dir: SpotLessSplats dataset root containing android, crab2, statue,
            and yoda.
    """
    for scene_name in SCENE_NAMES:
        source_dir = data_dir / scene_name
        target_dir = data_dir / f"{scene_name}_occ"
        shutil.copytree(source_dir, target_dir)

        source_image_dir = source_dir / "images_8"
        target_image_dir = target_dir / "images_8"
        dynamic_mask_dir = target_dir / "dynamics_8"
        static_mask_dir = target_dir / "dynamic_masks_8"

        shutil.rmtree(target_image_dir)
        target_image_dir.mkdir()
        dynamic_mask_dir.mkdir()
        static_mask_dir.mkdir()

        num_clean_images = 0
        for image_path in sorted(source_image_dir.iterdir()):
            image = Image.open(image_path)
            if image_path.stem.startswith("0clean"):
                seed = int(image_path.stem[6:])
                image, dynamic_mask = add_occlusions(image, seed)
                static_mask = Image.fromarray(255 - np.asarray(dynamic_mask))

                dynamic_mask.save(dynamic_mask_dir / f"{image_path.stem}.png")
                static_mask.save(static_mask_dir / f"{image_path.stem}.png")
                num_clean_images += 1

            image.save(target_image_dir / f"{image_path.stem}.png")

        print(
            f"Prepared {target_dir}: {num_clean_images} distractor images and masks"
        )


if __name__ == "__main__":
    tyro.cli(main, use_underscores=True)
