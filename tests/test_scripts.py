import cv2
import numpy as np
import pytest

from extract_frames import extract_frames
from split_dataset import by_number, split_dataset


def test_split_keeps_neighbouring_frames_together(tmp_path):
    for direction in ("center", "left", "right"):
        (tmp_path / "data" / direction).mkdir(parents=True)
        for i in range(20):
            (tmp_path / "data" / direction / f"frame_{i}.jpg").touch()
    assert split_dataset(tmp_path / "data", tmp_path / "out") == {"train": 48, "val": 6, "test": 6}
    names = {
        part: {by_number(path)[1] for path in (tmp_path / "out" / part / "left").iterdir()}
        for part in ("train", "val", "test")
    }
    assert names == {"train": set(range(16)), "val": {16, 17}, "test": {18, 19}}


def test_extract_frames(tmp_path):
    video = tmp_path / "walk.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(10):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    assert extract_frames(video, tmp_path / "left", every=3) == 4
    assert sorted(p.name for p in (tmp_path / "left").iterdir())[1] == "walk_000003.jpg"


def test_path_model_trains_and_classifies(tmp_path, monkeypatch):
    pytest.importorskip("keras")
    import train_path_model
    from navi_touch.path import DIRECTIONS, PathClassifier

    assert tuple(train_path_model.DIRECTIONS) == DIRECTIONS
    # A bright patch in the middle, on the left or on the right stands in for the path.
    rng = np.random.default_rng(0)
    frames = {}
    for direction, x in (("center", 80), ("left", 0), ("right", 160)):
        for part in ("train", "val", "test"):
            folder = tmp_path / part / direction
            folder.mkdir(parents=True)
            for i in range(8):
                frame = rng.integers(0, 60, (224, 224, 3), np.uint8)
                frame[:, x : x + 64] = 220
                cv2.imwrite(str(folder / f"{i}.png"), frame)
        frames[direction] = frame
    output = tmp_path / "path.keras"
    train_path_model.main([str(tmp_path), "--output", str(output), "--epochs", "4", "--batch-size", "8"])
    classifier = PathClassifier(output)
    assert {name: classifier.predict(frame) for name, frame in frames.items()} == {n: n for n in DIRECTIONS}
