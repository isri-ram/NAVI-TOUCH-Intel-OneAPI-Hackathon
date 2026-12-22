from pathlib import Path

import cv2
import numpy as np
import pytest

from navi_touch.detector import CELL_STRIDES, CELLS, OBSTACLES, ObstacleDetector, decode, letterbox

PHOTO = Path(__file__).parent / "data" / "person.jpg"


@pytest.fixture(scope="module")
def detector():
    return ObstacleDetector()


def test_finds_the_person_in_a_photo(detector):
    detections = detector.detect(cv2.imread(str(PHOTO)))
    assert [d.name for d in detections] == ["person"]
    left, top, width, height = detections[0].box
    assert left < 100 and top < 60 and width > 280 and height > 420


def test_boxes_scale_with_the_frame(detector):
    photo = cv2.imread(str(PHOTO))
    small, large = detector.detect(photo)[0].box, detector.detect(cv2.resize(photo, None, fx=2, fy=2))[0].box
    assert np.allclose(np.array(large) / 2, small, atol=8)


def test_an_empty_scene_has_no_obstacles(detector):
    assert detector.detect(np.full((480, 640, 3), 127, np.uint8)) == []


@pytest.mark.parametrize(("class_number", "name"), OBSTACLES.items())
def test_every_obstacle_keeps_its_own_name(class_number, name):
    # The original script reported every vehicle as a person, which made its distance wrong.
    output = np.zeros((len(CELLS), 85), np.float32)
    row = 1500
    output[row, 2:4] = np.log(4)
    output[row, 4] = output[row, 5 + class_number] = 0.9
    [detection] = decode(output, scale=0.5, min_confidence=0.4, max_overlap=0.45)
    assert detection.name == name
    assert detection.box[2] == round(4 * CELL_STRIDES[row, 0] / 0.5)


def test_other_classes_are_ignored():
    output = np.zeros((len(CELLS), 85), np.float32)
    output[1500, 4] = output[1500, 5 + 16] = 0.9  # a dog
    assert decode(output, 1.0, 0.4, 0.45) == []


@pytest.mark.parametrize("shape", [(480, 640, 3), (1080, 607, 3), (300, 300, 3)])
def test_letterbox_keeps_proportions(shape):
    square, scale = letterbox(np.zeros(shape, np.uint8))
    assert square.shape == (416, 416, 3)
    used_height, used_width = (square[:, 0, 0] == 0).sum(), (square[0, :, 0] == 0).sum()
    assert (used_height, used_width) == (round(shape[0] * scale), round(shape[1] * scale))
