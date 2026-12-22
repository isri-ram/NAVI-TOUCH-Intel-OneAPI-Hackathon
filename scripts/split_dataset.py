"""Split data/center, data/left and data/right into train, val and test folders.

Neighbouring video frames are nearly identical. Splitting them at random would put copies of the
training images in the test set and make any model look perfect, so each folder is split by time:
the first part for training, the next for validation and the last for testing.
"""

import argparse
import re
import shutil
from pathlib import Path

DIRECTIONS = ("center", "left", "right")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def by_number(path: Path) -> list:
    """Sort key that puts frame_2 before frame_10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def split_dataset(source: Path, target: Path, val: float = 0.1, test: float = 0.1) -> dict[str, int]:
    counts = {"train": 0, "val": 0, "test": 0}
    for direction in DIRECTIONS:
        images = sorted(
            (p for p in (source / direction).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=by_number
        )
        train_end = round(len(images) * (1 - val - test))
        val_end = round(len(images) * (1 - test))
        parts = {"train": images[:train_end], "val": images[train_end:val_end], "test": images[val_end:]}
        for part, files in parts.items():
            folder = target / part / direction
            folder.mkdir(parents=True, exist_ok=True)
            for file in files:
                shutil.copy2(file, folder)
            counts[part] += len(files)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, nargs="?", default=Path("data"))
    parser.add_argument("target", type=Path, nargs="?", default=Path("dataset"))
    args = parser.parse_args()
    print(split_dataset(args.source, args.target))
