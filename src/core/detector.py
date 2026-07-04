"""Object detection utilities built on Ultralytics YOLO11."""

from __future__ import annotations

import cv2
import numpy as np
from cv2.typing import MatLike
from ultralytics import YOLO
from ultralytics.engine.results import Results

try:
    from config import MODEL_NAME, SHOW_CONFIDENCE, SHOW_LABELS
    from utils.logger import get_logger
except ImportError:
    from src.config import MODEL_NAME, SHOW_CONFIDENCE, SHOW_LABELS
    from src.utils.logger import get_logger

logger = get_logger(__name__)


class ObjectDetector:
    """Run object detection on image frames using YOLO11.

    The model is loaded during initialization. If the model file is not
    available locally, Ultralytics will download it automatically.
    """

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None) -> None:
        """Initialize the YOLO11 detector."""
        self.model_name = model_name
        self.device = device

        try:
            self.model = YOLO(self.model_name)
            if self.device:
                self.model.to(self.device)
            logger.info("Loaded YOLO model: %s", self.model_name)
        except Exception:
            logger.exception("Failed to load YOLO model: %s", self.model_name)
            raise

    def predict(self, frame: MatLike, confidence: float) -> tuple[MatLike, list[Results]]:
        """Detect objects in a frame and return annotated output.

        Args:
            frame: OpenCV image frame in BGR format.
            confidence: Minimum confidence threshold for detections.

        Returns:
            A tuple containing the annotated frame and raw Ultralytics results.

        Raises:
            TypeError: If ``frame`` is not a valid OpenCV frame.
            ValueError: If ``confidence`` is outside the inclusive range 0.0-1.0.
            RuntimeError: If inference or annotation fails.
        """
        if frame is None:
            raise TypeError("frame must be a valid OpenCV image, not None")

        if not isinstance(confidence, (int, float)):
            raise TypeError("confidence must be a numeric value")

        confidence_value = float(confidence)
        if not 0.0 <= confidence_value <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")

        try:
            frame_array = frame.get() if isinstance(frame, cv2.UMat) else frame
            if not isinstance(frame_array, np.ndarray) or frame_array.size == 0:
                raise TypeError("frame must be a non-empty OpenCV image")

            predict_kwargs = {
                "source": frame,
                "conf": confidence_value,
                "verbose": False,
            }
            if self.device:
                predict_kwargs["device"] = self.device

            results = self.model.predict(**predict_kwargs)

            annotated_frame = results[0].plot(
                conf=SHOW_CONFIDENCE,
                labels=SHOW_LABELS,
            )
            logger.debug("YOLO prediction completed with confidence=%s", confidence_value)

            return annotated_frame, results
        except (TypeError, ValueError):
            raise
        except Exception as exc:
            logger.exception("Object detection failed")
            raise RuntimeError("Object detection failed") from exc
