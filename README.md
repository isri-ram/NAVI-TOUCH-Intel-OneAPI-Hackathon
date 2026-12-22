# Navi-Touch

Smart glasses that help blind people walk along a road. A camera warns when a person or vehicle is too close, and a small servo on the arm of the glasses moves to show which way the path goes.

<p align="center">
<img src="https://github.com/isri-ram/NAVI-TOUCH-Intel-OneAPI-Hackathon/assets/81283720/2b9f44a6-c153-4295-abcb-4987c980d9f1" alt="The glasses on a table, with a servo on one arm, connected to an Arduino Nano and a Jetson Nano">
</p>

Built for the Intel oneAPI hackathon in 2023. It is a prototype. It recognises people and vehicles, but not walls, steps, holes or poles, so nobody should rely on it to stay safe.

## Try it

You need Python 3.10 or newer and a webcam.

```bash
git clone https://github.com/isri-ram/NAVI-TOUCH-Intel-OneAPI-Hackathon.git
cd NAVI-TOUCH-Intel-OneAPI-Hackathon
pip install -r requirements.txt
python -m navi_touch
```

A window shows the camera picture with every person and vehicle marked. A line is printed each time the situation changes:

```
Nothing detected nearby
Stop: person ahead
```

A video or photo works too, and `--output` saves the marked version:

```bash
python -m navi_touch walk.mp4 --output result.mp4
```

### Make the distances more accurate

Distance is worked out from how wide something looks compared with how wide it usually is. That depends on the camera, so the program assumes a common webcam until you calibrate it. Take a photo of a person standing 45 inches from the camera, then run:

```bash
python -m navi_touch photo.jpg --calibrate 45
```

It prints the option to add from then on, such as `--focal 554`.

## Add path directions

Recognising where the path goes needs a model trained on videos of real paths. The one from the hackathon was not published, so train your own. Record one video each of paths that go straight on, left and right, then:

```bash
pip install -r requirements-path.txt
python scripts/extract_frames.py straight.mp4 data/center
python scripts/extract_frames.py left.mp4 data/left
python scripts/extract_frames.py right.mp4 data/right
python scripts/split_dataset.py data dataset
python scripts/train_path_model.py dataset
python -m navi_touch --path-model models/path_model.keras
```

## Add the servo

Connect the servo's signal wire to pin 9 of an Arduino, and upload [`navi_touch_servo.ino`](firmware/navi_touch_servo/navi_touch_servo.ino) with the Arduino IDE. Then add the port it is connected to, such as `COM3` on Windows or `/dev/ttyUSB0` on Linux:

```bash
python -m navi_touch --path-model models/path_model.keras --serial /dev/ttyUSB0
```

| Path | Servo |
|---|---|
| Straight on | sweeps across and back |
| Left | turns 5° one way for each reading |
| Right | turns 5° the other way for each reading |

## How it works

1. **Obstacles.** [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), a small neural network, finds people, bicycles, motorcycles, cars, buses and trucks in each frame.
2. **Distance.** The width of each one in the picture gives a rough distance. The program says stop within 30 inches of a person or 50 inches of a vehicle.
3. **Path.** A MobileNetV2 network, retrained on your videos, sorts each frame into center, left or right.
4. **Touch.** The Arduino moves the servo, and confirms each movement before it gets the next one.

## What is in this repository

| Folder | Contents |
|---|---|
| `navi_touch/` | The program |
| `scripts/` | Prepare videos and train the path model |
| `firmware/` | The Arduino sketch |
| `models/` | The obstacle detector, ready to use |
| `notebooks/` | The original training notebooks, run on Intel's oneAPI cloud |
| `tests/` | Automated tests |

The hackathon build used an NVIDIA Jetson Nano, an Arduino Nano, a servo motor and an optional 3D-printed frame. This version has been tested on a PC but not yet on a Jetson Nano, which comes with an older Python.

## About the hackathon results

The notebooks report 99.8% accuracy for MobileNetV2 and 100% for DenseNet121. Do not expect that on a new road. The video frames were divided at random, so the test pictures were nearly identical to the training pictures. The training also mirrored some pictures without swapping their left and right labels. The scripts here fix both.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Team

Sri Ram M S, Isaac Ritharson, Shree Hari B and Dakshnakumar G S. Read the story in our [Medium article](https://medium.com/@isaacritharson/revolutionizing-blind-navigation-with-oneapi-e621b8cad0bf).

Questions? Email sriram.mssn@gmail.com or find me on [LinkedIn](https://www.linkedin.com/in/sriramms/).

## Credits

- The obstacle detector is YOLOX-Nano by Megvii, under the [Apache License 2.0](models/YOLOX-LICENSE.txt).
- The test photo is a NASA portrait of Eileen Collins, in the public domain.
- Helpful guides: [Jetson Nano](https://developer.nvidia.com/embedded/learn/get-started-jetson-nano-devkit), [Arduino Nano](https://store.arduino.cc/products/arduino-nano), [servo motors](https://docs.arduino.cc/learn/electronics/servo-motors).
