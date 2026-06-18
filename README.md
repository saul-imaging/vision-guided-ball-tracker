# Real-Time Vision-Guided Ball Tracker

Computer vision and embedded-control prototype for detecting a red ball in a live camera feed and sending tracking error values to a servo controller.

## What it does

- Detects red objects in video using HLS thresholding.
- Applies Gaussian filtering, binary thresholding, connected-component labeling, and centroid extraction.
- Computes the horizontal image error between the target centroid and the camera center.
- Sends the error through serial communication for Arduino-based servo actuation.
- Includes a short demo video in `media/demo.mp4`.

## Repository structure

```text
src/ball_tracker.py
arduino/servo_controller/servo_controller.ino
media/demo.mp4
requirements.txt
```

## Requirements

- Python 3.10+
- OpenCV
- NumPy
- pySerial
- Arduino IDE or arduino-cli for the optional servo controller

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python src/ball_tracker.py
```

Press `k` in the OpenCV window to stop the program.

## Notes

- The serial write line in `src/ball_tracker.py` is commented by default so the vision pipeline can be tested without hardware.
- The Arduino sketch reads signed integer error values from serial input and maps them to a pan-servo correction.
- Camera index, serial port, and thresholds may need adjustment depending on the setup.
