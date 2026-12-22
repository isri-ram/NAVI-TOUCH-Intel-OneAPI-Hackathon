"""Finds people and vehicles in a camera frame, using YOLOX through OpenCV."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "models" / "yolox_nano.onnx"
INPUT_SIZE = 416
STRIDES = (8, 16, 32)

# COCO class number -> name. The model knows 80 classes; the others are not obstacles on a road.
OBSTACLES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass(frozen=True)
class Detection:
    name: str
    confidence: float
    box: tuple[int, int, int, int]  # left, top, width, height in pixels


def letterbox(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a frame into the top-left of a grey square without distorting it."""
    height, width = frame.shape[:2]
    scale = INPUT_SIZE / max(height, width)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    square = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
    square[: resized.shape[0], : resized.shape[1]] = resized
    return square, scale


def _grid() -> tuple[np.ndarray, np.ndarray]:
    """Cell positions and strides matching the rows of the network output."""
    cells, strides = [], []
    for stride in STRIDES:
        y, x = np.mgrid[: INPUT_SIZE // stride, : INPUT_SIZE // stride]
        cells.append(np.stack([x.ravel(), y.ravel()], axis=1))
        strides.append(np.full((x.size, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)


CELLS, CELL_STRIDES = _grid()


def decode(output: np.ndarray, scale: float, min_confidence: float, max_overlap: float) -> list[Detection]:
    """Turn raw network output (one row per cell) into obstacles in frame coordinates."""
    centers = (output[:, :2] + CELLS) * CELL_STRIDES
    sizes = np.exp(output[:, 2:4]) * CELL_STRIDES
    boxes = np.concatenate([centers - sizes / 2, sizes], axis=1) / scale
    scores = output[:, 4:5] * output[:, 5:]
    classes, confidences = scores.argmax(axis=1), scores.max(axis=1)

    wanted = (confidences >= min_confidence) & np.isin(classes, list(OBSTACLES))
    boxes, classes, confidences = boxes[wanted], classes[wanted], confidences[wanted]
    if len(boxes) == 0:
        return []
    kept = cv2.dnn.NMSBoxesBatched(boxes.tolist(), confidences.tolist(), classes.tolist(), min_confidence, max_overlap)
    return [
        Detection(OBSTACLES[int(classes[i])], float(confidences[i]), tuple(int(v) for v in boxes[i].round()))
        for i in np.array(kept).ravel()
    ]


class ObstacleDetector:
    def __init__(self, model: str | Path = MODEL, min_confidence: float = 0.4, max_overlap: float = 0.45):
        self.network = cv2.dnn.readNetFromONNX(str(model))
        self.min_confidence = min_confidence
        self.max_overlap = max_overlap

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Find obstacles in an OpenCV (BGR) frame."""
        square, scale = letterbox(frame)
        self.network.setInput(cv2.dnn.blobFromImage(square))
        return decode(self.network.forward()[0], scale, self.min_confidence, self.max_overlap)
