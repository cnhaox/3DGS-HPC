import json
from pathlib import Path

import tyro


def main(data_dir: Path) -> None:
    """Convert the official PhotoTourism TSV splits to 3DGS-HPC split.json files."""
    for scene_dir in sorted(data_dir.iterdir()):
        if not scene_dir.is_dir():
            continue

        tsv_path = next(scene_dir.glob("*.tsv"))
        split = {"clutter": [], "clean": [], "extra": []}

        with open(tsv_path) as fp:
            lines = fp.readlines()
        for line in lines[1:]:
            items = line.strip().split("\t")
            if len(items) != 4:
                continue
            filename, _, split_name, _ = items
            image_name = Path(filename).stem
            if split_name == "train":
                split["clutter"].append(image_name)
            elif split_name == "test":
                split["extra"].append(image_name)

        split_path = scene_dir / "split.json"
        with open(split_path, "w") as fp:
            json.dump(split, fp, indent=2)
        print(
            f"{scene_dir.name}: {len(split['clutter'])} training images, "
            f"{len(split['extra'])} test images -> {split_path}"
        )


if __name__ == "__main__":
    tyro.cli(main, use_underscores=True)
