# Real-Time Intelligent Object Detection System

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![YOLO11](https://img.shields.io/badge/YOLO-11-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

## Project Overview

The **Real-Time Intelligent Object Detection System** is a robust computer vision application engineered to detect and track objects in real time. Leveraging the state-of-the-art **YOLO11** architecture, this project delivers high-speed, accurate inference across various input modalities including static images, prerecorded video files, and live webcam feeds. It is designed for production readiness, focusing on clean architecture, optimal performance, and modular extensibility.

## Key Features

- **Real-Time Webcam Inference**: Streamlined live object detection using your device's camera.
- **Image & Video Processing**: Robust pipelines for analyzing static media and video files.
- **State-of-the-Art Accuracy**: Powered by Ultralytics YOLO11 and optimized via PyTorch.
- **Production-Ready Architecture**: Modular components separating configuration, utilities, and execution logic.
- **Configurable Thresholds**: Easily adjustable confidence and IoU thresholds for tailored detection precision.

## Project Architecture & Folder Structure

```text
.
├── src/                     # Source code directory
│   ├── core/                # Core detection engine and model handlers
│   ├── utils/               # Helper functions and processing tools
│   ├── config.py            # Global configuration parameters
│   ├── image_detection.py   # CLI entry point for image inference
│   ├── video_detection.py   # CLI entry point for video inference
│   └── webcam_detection.py  # CLI entry point for live webcam inference
├── models/                  # Directory for storing downloaded or custom YOLO weights
├── notebooks/               # Jupyter notebooks for experimentation and analysis
├── outputs/                 # Directory for storing generated inferences
│   ├── images/
│   ├── videos/
│   ├── logs/
│   └── screenshots/
├── requirements.txt         # Runtime dependencies
└── README.md                # Project documentation
```

## Installation & Requirements

Ensure you have Python 3.8 or higher installed on your system. 

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/real-time-object-detection.git
   cd real-time-object-detection
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # On Windows
   .venv\Scripts\activate
   # On Linux/MacOS
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

The system provides three independent entry points depending on your input source. All scripts are located in the `src/` directory.

### Webcam Detection
To run inference on your live webcam feed:
```bash
python src/webcam_detection.py
```
*(Press `q` to exit the webcam stream).*

### Image Detection
To detect objects in a static image:
```bash
python src/image_detection.py --source path/to/your/image.jpg
```

### Video Detection
To process a pre-recorded video file:
```bash
python src/video_detection.py --source path/to/your/video.mp4
```

### CLI Arguments
Most detection scripts support standard arguments for customization:
- `--source`: Path to the input file (image or video).
- `--weights`: Path to custom YOLO weights (default is usually `yolo11n.pt`).
- `--conf`: Confidence threshold (e.g., `0.5`).
- `--iou`: NMS IoU threshold.

*(Use `python src/<script_name>.py --help` for specific details per module).*

## Screenshots Section
*(Add screenshots of your application running here to showcase the UI or detection bounding boxes).*

![Webcam Detection Example](outputs/screenshots/placeholder.png)

## Technologies Used

- **Python**: Core programming language.
- **YOLO11 & Ultralytics**: Foundation for the object detection model.
- **PyTorch**: Deep learning backend for neural network operations.
- **OpenCV**: Computer vision library for image and video I/O and processing.
- **NumPy**: High-performance array manipulation.

## Future Improvements

- Implementation of multi-object tracking (e.g., DeepSORT, ByteTrack).
- Web-based dashboard (using FastAPI and React) for remote monitoring.
- Optimization via TensorRT or ONNX for edge device deployment.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

- **Baljit Singh ** - Software Engineer

## Acknowledgements

- The [Ultralytics](https://github.com/ultralytics/ultralytics) team for the YOLO framework.
- The open-source community for developing PyTorch and OpenCV.
