"""Tells whether the path ahead continues straight, left or right."""

from pathlib import Path

import cv2
import numpy as np

DIRECTIONS = ("center", "left", "right")  # the order of the training folders
IMAGE_SIZE = 224


class PathClassifier:
    """A model made by scripts/train_path_model.py. Needs TensorFlow."""

    def __init__(self, model: str | Path):
        if Path(model).suffix != ".keras":
            raise ValueError(f"{model} is not a .keras file. Make one with scripts/train_path_model.py")
        try:
            import keras  # large, so only loaded when a path model is used
        except ImportError:
            raise ValueError("The path model needs TensorFlow: pip install -r requirements-path.txt") from None

        self.model = keras.models.load_model(model, compile=False)

    def predict(self, frame: np.ndarray) -> str:
        """Classify an OpenCV (BGR) frame."""
        rgb = cv2.cvtColor(cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2RGB)
        scores = self.model.predict_on_batch(rgb[np.newaxis].astype("float32"))
        return DIRECTIONS[int(np.argmax(scores))]
