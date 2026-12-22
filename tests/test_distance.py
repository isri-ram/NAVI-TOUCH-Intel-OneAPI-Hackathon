import pytest

from navi_touch.detector import OBSTACLES
from navi_touch.distance import (
    STOP_DISTANCE,
    TYPICAL_WIDTH,
    estimate_distance,
    focal_length_from_photo,
    focal_length_from_view,
    is_too_close,
)


def test_calibration_photo_gives_back_its_own_distance():
    focal = focal_length_from_photo(width_in_pixels=200, distance=45, real_width=TYPICAL_WIDTH["person"])
    assert estimate_distance("person", 200, focal) == pytest.approx(45)
    assert estimate_distance("person", 100, focal) == pytest.approx(90)


def test_a_car_is_further_away_than_a_person_of_the_same_apparent_width():
    assert estimate_distance("car", 200, 550) > 4 * estimate_distance("person", 200, 550)


def test_angle_of_view():
    assert focal_length_from_view(640, 90) == pytest.approx(320)


def test_stop_limits():
    assert is_too_close("person", 30) and not is_too_close("person", 31)
    assert is_too_close("car", 50) and not is_too_close("car", 51)


def test_every_obstacle_has_a_width_and_a_limit():
    assert set(OBSTACLES.values()) == set(TYPICAL_WIDTH) == set(STOP_DISTANCE)
