
# Task 3 - Real-time Facial Expression Recognition

## Overview
Explain the purpose of the real-time application.

## Technologies
- Python 3.11.9
- PyTorch
- OpenCV
- NumPy

## Implementation
Explain the following stages:
- Webcam capture
- Haar Cascade face detection
- Image preprocessing
- CNN model prediction
- FPS and inference time monitoring

## Installation

pip install -r realtime/requirements.txt

## Running the Application

python realtime/realtime_detection.py

Press Q to exit.

## Performance Results

| Metric | Result |
|---|---:|
| Total frames | 1263 |
| Total predictions | 1358 |
| Testing duration | 45.45 seconds |
| Average FPS | 27.79 |
| Average inference time | 1.232 ms |
| Minimum inference time | 0.495 ms |
| Maximum inference time | 60.077 ms |
| Baseline test accuracy | 51.91% |

## Limitations
Discuss lighting conditions, incorrect predictions,
model accuracy and face detection limitations.

## Conclusion
Summarise the implementation and observed performance.
