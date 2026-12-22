"""Estimates how far away an obstacle is from how wide it looks.

An object of known width appears smaller in proportion to its distance:
distance = real width x focal length / width in pixels.
"""

import math

# Typical widths in inches. Real ones vary, and a car seen from the side is much wider,
# so treat every distance as a rough estimate.
TYPICAL_WIDTH = {"person": 16, "bicycle": 24, "motorcycle": 30, "car": 70, "bus": 100, "truck": 100}

# Warn when an obstacle is closer than this, in inches.
STOP_DISTANCE = {"person": 30, "bicycle": 50, "motorcycle": 50, "car": 50, "bus": 50, "truck": 50}


def focal_length_from_view(frame_width: int, view_degrees: float) -> float:
    """Approximate focal length, in pixels, of a camera with this horizontal angle of view."""
    return frame_width / (2 * math.tan(math.radians(view_degrees) / 2))


def focal_length_from_photo(width_in_pixels: float, distance: float, real_width: float) -> float:
    """Exact focal length from a photo of something whose width and distance are known."""
    return width_in_pixels * distance / real_width


def estimate_distance(name: str, width_in_pixels: float, focal_length: float) -> float:
    """Distance to an obstacle in inches."""
    return TYPICAL_WIDTH[name] * focal_length / max(width_in_pixels, 1)


def is_too_close(name: str, distance: float) -> bool:
    return distance <= STOP_DISTANCE[name]
