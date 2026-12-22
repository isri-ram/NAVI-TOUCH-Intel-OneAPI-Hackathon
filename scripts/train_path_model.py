"""Train the path classifier: python scripts/train_path_model.py dataset"""

import argparse
from pathlib import Path

import keras
from keras import layers

DIRECTIONS = ["center", "left", "right"]
IMAGE_SIZE = (224, 224)


def load(folder: Path, batch_size: int, shuffle: bool):
    return keras.utils.image_dataset_from_directory(
        folder, class_names=DIRECTIONS, image_size=IMAGE_SIZE, batch_size=batch_size, shuffle=shuffle
    )


def build_model(weights: str | None = "imagenet") -> keras.Model:
    """MobileNetV2 with a new output layer. Takes RGB pixels from 0 to 255."""
    backbone = keras.applications.MobileNetV2(input_shape=(*IMAGE_SIZE, 3), include_top=False, weights=weights)
    backbone.trainable = False
    return keras.Sequential(
        [
            layers.Input((*IMAGE_SIZE, 3)),
            # Do not mirror images here: a mirrored path to the left is a path to the right.
            layers.RandomZoom(0.2),
            layers.RandomBrightness(0.2),
            layers.Rescaling(1 / 127.5, offset=-1),
            backbone,
            layers.Flatten(),  # keeps where things are in the frame, which is what tells left from right
            layers.Dense(len(DIRECTIONS), activation="softmax"),
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="folder made by split_dataset.py")
    parser.add_argument("--output", type=Path, default=Path("models/path_model.keras"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    train = load(args.dataset / "train", args.batch_size, shuffle=True)
    val = load(args.dataset / "val", args.batch_size, shuffle=False)
    model.fit(train, validation_data=val, epochs=args.epochs)
    _, accuracy = model.evaluate(load(args.dataset / "test", args.batch_size, shuffle=False), verbose=0)
    print(f"Test accuracy: {accuracy:.1%}")
    model.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
