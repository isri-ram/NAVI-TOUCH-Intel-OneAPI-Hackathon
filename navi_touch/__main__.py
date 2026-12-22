"""Command line: python -m navi_touch [camera number, video or photo]"""

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .detector import Detection, ObstacleDetector
from .distance import TYPICAL_WIDTH, estimate_distance, focal_length_from_photo, focal_length_from_view, is_too_close

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Not "clear": the detector knows people and vehicles, but not walls, steps or poles.
NOTHING_CLOSE = "Nothing detected nearby"
GREEN, RED, WHITE, BLACK = (0, 160, 0), (0, 0, 220), (255, 255, 255), (0, 0, 0)


def read_frames(source: str) -> Iterator[np.ndarray]:
    """Yield frames from a camera number, a video file or a single photo."""
    if Path(source).suffix.lower() in IMAGE_SUFFIXES:
        image = cv2.imread(source)
        if image is None:
            raise ValueError(f"Could not read an image from {source}")
        yield image
        return
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not capture.isOpened():
        raise ValueError(f"Could not open camera or video {source}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame
    finally:
        capture.release()


def put_label(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Write text on a coloured background, moved if needed to stay inside the frame."""
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    x = max(0, min(x, frame.shape[1] - width - 8))
    y = max(0, min(y, frame.shape[0] - height - baseline - 6))
    cv2.rectangle(frame, (x, y), (x + width + 8, y + height + baseline + 6), color, thickness=-1)
    cv2.putText(frame, text, (x + 4, y + height + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)


def annotate(frame: np.ndarray, obstacles: list[tuple[Detection, float]], message: str, stop: bool) -> np.ndarray:
    """Return a copy of the frame with boxes, distances and the current advice."""
    drawn = frame.copy()
    for detection, distance in obstacles:
        x, y, width, height = detection.box
        color = RED if is_too_close(detection.name, distance) else GREEN
        cv2.rectangle(drawn, (x, y), (x + width, y + height), color, thickness=2)
        put_label(drawn, f"{detection.name} {distance:.0f} in", x, y - 22, color)
    put_label(drawn, message, 0, drawn.shape[0], RED if stop else BLACK)
    return drawn


def calibrate(photo: str, distance: float, detector: ObstacleDetector) -> None:
    """Work out the camera's focal length from a photo of a person at a known distance."""
    people = [d for d in detector.detect(next(read_frames(photo))) if d.name == "person"]
    if not people:
        raise ValueError(f"No person found in {photo}")
    width = max(people, key=lambda d: d.confidence).box[2]
    print(f"--focal {focal_length_from_photo(width, distance, TYPICAL_WIDTH['person']):.0f}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m navi_touch", description="Warn about obstacles ahead.")
    parser.add_argument("source", nargs="?", default="0", help="camera number, video or photo (default: camera 0)")
    parser.add_argument("-o", "--output", help="save an annotated copy (.mp4, or an image for a photo)")
    parser.add_argument("--no-window", action="store_true", help="do not open a preview window")
    parser.add_argument("--path-model", help="model that recognises the direction of the path (.keras)")
    parser.add_argument("--serial", metavar="PORT", help="Arduino port, such as COM11 or /dev/ttyUSB0")
    parser.add_argument("--focal", type=float, help="focal length in pixels, from --calibrate")
    parser.add_argument("--view", type=float, default=60, help="camera's angle of view if --focal is not known (60)")
    parser.add_argument(
        "--calibrate",
        type=float,
        metavar="INCHES",
        help="print the focal length, from a photo of a person this far away",
    )
    args = parser.parse_args(argv)
    if args.serial and not args.path_model:
        parser.error("--serial needs --path-model, because the servo points along the path")
    return args


def run(args: argparse.Namespace) -> None:
    detector = ObstacleDetector()
    if args.calibrate:
        calibrate(args.source, args.calibrate, detector)
        return

    path_classifier = servo = writer = None
    if args.path_model:
        from .path import PathClassifier

        path_classifier = PathClassifier(args.path_model)
    if args.serial:
        from .servo import Servo

        servo = Servo(args.serial)

    is_photo = Path(args.source).suffix.lower() in IMAGE_SUFFIXES
    last_message = None
    try:
        for frame in read_frames(args.source):
            focal = args.focal or focal_length_from_view(frame.shape[1], args.view)
            obstacles = [(d, estimate_distance(d.name, d.box[2], focal)) for d in detector.detect(frame)]
            too_close = [(distance, d.name) for d, distance in obstacles if is_too_close(d.name, distance)]
            message = f"Stop: {min(too_close)[1]} ahead" if too_close else NOTHING_CLOSE
            if path_classifier:
                direction = path_classifier.predict(frame)
                message += f", path {direction}"
                if servo:
                    servo.point(direction)
            if message != last_message:
                print(message, flush=True)
                last_message = message

            if args.output or not args.no_window:
                drawn = annotate(frame, obstacles, message, bool(too_close))
                if args.output and is_photo:
                    cv2.imwrite(args.output, drawn)
                elif args.output:
                    if writer is None:
                        size = (frame.shape[1], frame.shape[0])
                        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
                    writer.write(drawn)
                if not args.no_window:
                    cv2.imshow("Navi-Touch (press q to quit)", drawn)
                    if cv2.waitKey(0 if is_photo else 1) & 0xFF == ord("q"):
                        break
    finally:
        if writer:
            writer.release()
        if servo:
            servo.close()


def main(argv: list[str] | None = None) -> int:
    try:
        run(parse_args(argv))
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
