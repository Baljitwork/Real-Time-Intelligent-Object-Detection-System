"""Project configuration values."""

from pathlib import Path

# Root directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Folders
IMAGES_DIR: Path = PROJECT_ROOT / "images"
VIDEOS_DIR: Path = PROJECT_ROOT / "videos"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"

# YOLO Model
# MODEL_NAME: str = "D:\\BALJIT YOLO PROJECT\\models\\yolo11n.pt"

# YOLO Model

MODELS_DIR: Path = PROJECT_ROOT / "models"

MODEL_NAME: str = "yolo11n.pt"

MODEL_PATH: Path = MODELS_DIR / MODEL_NAME



# Detection
CONFIDENCE_THRESHOLD: float = 0.5

# Webcam
CAMERA_INDEX: int = 0

# Display
WINDOW_NAME: str = "YOLO11 Object Detection"
SHOW_FPS: bool = True
SHOW_CONFIDENCE: bool = True
SHOW_LABELS: bool = True
