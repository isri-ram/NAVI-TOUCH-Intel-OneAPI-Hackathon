"""Save the frames of a video as images: python scripts/extract_frames.py walk.mp4 data/left"""

import argparse
from pathlib import Path

import cv2


def extract_frames(video: Path, folder: Path, every: int = 1) -> int:
    """Save every `every`-th frame. Names keep the order, so the frames can be split by time."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {video}")
    folder.mkdir(parents=True, exist_ok=True)
    index = saved = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % every == 0:
            cv2.imwrite(str(folder / f"{video.stem}_{index:06d}.jpg"), frame)
            saved += 1
        index += 1
    capture.release()
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("folder", type=Path, help="where to save, such as data/left")
    parser.add_argument("--every", type=int, default=1, help="keep one frame in this many (default: all)")
    args = parser.parse_args()
    print(f"Saved {extract_frames(args.video, args.folder, args.every)} frames in {args.folder}")
