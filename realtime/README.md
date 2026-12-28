
# Task 3 - Real-time Facial Expression Recognition

## Overview

The purpose of this application is to recognise facial expressions in real time using a webcam and a trained CNN model. The system detects faces and classifies facial expressions into seven different categories.

## Technologies

- Python 3.11.9
- PyTorch
- OpenCV
- NumPy

## Implementation

The application uses OpenCV to capture live video from the webcam. Faces are detected using the Haar Cascade classifier. Each detected face is converted to grayscale, resized to 48 x 48 pixels and normalised before being passed to the trained CNN model.

The predicted expression and confidence score are displayed on the screen. The application also monitors FPS and inference time.

## Installation

```bash
pip install -r realtime/requirements.txt
```

## Running the Application

```bash
python realtime/realtime_detection.py
```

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

The performance of the system can be affected by poor lighting, different face angles and incorrect face detection. The baseline model achieved a test accuracy of 51.91%, which means incorrect classifications can occur.

Additionally, a predicted facial expression does not necessarily represent a person's actual emotional state.

## Conclusion

The real-time facial expression recognition application was successfully implemented and tested. The system achieved an average frame rate of 27.79 FPS and an average inference time of 1.232 ms during testing.

These results demonstrate that the application can operate in real time. However, further improvements are needed to increase classification accuracy.
