"""Run YOLO11 object detection on webcam frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

try:
    from config import (
        CAMERA_INDEX,
        CONFIDENCE_THRESHOLD,
        MODEL_PATH,
        OUTPUT_DIR,
        SHOW_FPS,
        WINDOW_NAME,
    )
    from core.detector import ObjectDetector
    from utils.fps import FPS
    from utils.logger import get_logger
    from utils.runtime import (
        RuntimeStats,
        count_detected_classes,
        draw_runtime_overlay,
        predict_with_timing,
        save_screenshot,
    )
except ImportError:
    from src.config import (
        CAMERA_INDEX,
        CONFIDENCE_THRESHOLD,
        MODEL_PATH,
        OUTPUT_DIR,
        SHOW_FPS,
        WINDOW_NAME,
    )
    from src.core.detector import ObjectDetector
    from src.utils.fps import FPS
    from src.utils.logger import get_logger
    from src.utils.runtime import (
        RuntimeStats,
        count_detected_classes,
        draw_runtime_overlay,
        predict_with_timing,
        save_screenshot,
    )

logger = get_logger(__name__)
SCREENSHOTS_DIR: Path = OUTPUT_DIR / "screenshots"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run YOLO11 object detection on webcam frames."
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Detection confidence threshold. Default: {CONFIDENCE_THRESHOLD}",
    )
    parser.add_argument(
        "--model",
        default=str(MODEL_PATH),
        help=f"YOLO model file to use. Default: {MODEL_PATH}",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
        help="Inference device to use: cpu or cuda.",
    )
    return parser.parse_args()


def resolve_device(requested_device: str | None) -> str | None:
    """Return a valid inference device, falling back to CPU when needed."""
    if requested_device == "cuda" and not torch.cuda.is_available():
        warning = "CUDA was requested but is not available. Falling back to CPU."
        print(f"Warning: {warning}")
        logger.warning(warning)
        return "cpu"

    return requested_device


def get_display_device(device: str | None) -> str:
    """Return the device value shown in logs and the startup banner."""
    return device if device else "auto"


def display_startup_banner(
    model_name: str,
    device: str | None,
    confidence: float,
    input_source: str,
) -> None:
    """Display application startup settings."""
    border = "=" * 52
    print(border)
    print("Real-Time Intelligent Object Detection System")
    print(border)
    print(f"Model: {Path(model_name).name}")
    print(f"Device: {get_display_device(device)}")
    print(f"Confidence: {confidence}")
    print(f"Input Source: {input_source}")
    print(border)


def log_application_start(
    model_name: str,
    device: str | None,
    confidence: float,
    input_source: str,
) -> None:
    """Log application startup settings."""
    logger.info("Application Started")
    logger.info("Model Used: %s", Path(model_name).name)
    logger.info("Device Used: %s", get_display_device(device))
    logger.info("Confidence Threshold: %s", confidence)
    logger.info("Input Source: %s", input_source)


def get_key_char(key_code: int) -> str:
    """Return a normalized keyboard shortcut character.

    Args:
        key_code: OpenCV key code.

    Returns:
        Lowercase key character, or an empty string when no key was pressed.
    """
    if key_code == 255:
        return ""

    return chr(key_code).lower()


def run_webcam_detection(
    model_name: str = str(MODEL_PATH),
    confidence: float = CONFIDENCE_THRESHOLD,
    device: str | None = None,
) -> None:
    """Open the webcam and run object detection until the user presses q."""
    device = resolve_device(device)
    input_source = f"webcam index {CAMERA_INDEX}"
    display_startup_banner(
        model_name=model_name,
        device=device,
        confidence=confidence,
        input_source=input_source,
    )
    log_application_start(
        model_name=model_name,
        device=device,
        confidence=confidence,
        input_source=input_source,
    )

    capture = cv2.VideoCapture(CAMERA_INDEX)
    stats = RuntimeStats()

    try:
        if not capture.isOpened():
            logger.error("Camera unavailable at index %s", CAMERA_INDEX)
            return

        try:
            print("=" * 60)
            print("MODEL NAME PASSED TO DETECTOR:")
            print(model_name)
            print("=" * 60)
            detector = ObjectDetector(model_name=model_name, device=device)
            logger.info("Model loaded: %s", model_name)
        except Exception:
            logger.exception("Model load failure")
            return

        fps_counter = FPS()
        paused = False
        current_frame: cv2.typing.MatLike | None = None

        while True:
            if not paused:
                success, frame = capture.read()

                if not success or frame is None:
                    logger.error("Frame read failure")
                    break

                annotated_frame, results, inference_time_seconds = predict_with_timing(
                    detector=detector,
                    frame=frame,
                    confidence=confidence,
                )
                class_counts = count_detected_classes(results)
                stats.update(
                    class_counts=class_counts,
                    inference_time_seconds=inference_time_seconds,
                )
                fps_counter.update()
                current_frame = draw_runtime_overlay(
                    frame=annotated_frame,
                    class_counts=class_counts,
                    model_name=model_name,
                    fps_value=fps_counter.get_fps() if SHOW_FPS else None,
                )

            if current_frame is not None:
                cv2.imshow(WINDOW_NAME, current_frame)

            key = get_key_char(cv2.waitKey(1) & 0xFF)

            if key == "q":
                logger.info("Webcam detection stopped by user")
                break
            if key == "s" and current_frame is not None:
                screenshot_path = save_screenshot(
                    frame=current_frame,
                    screenshots_dir=SCREENSHOTS_DIR,
                    stats=stats,
                )
                logger.info("Screenshot saved: %s", screenshot_path)
            elif key == "p" and not paused:
                paused = True
                logger.info("Processing paused")
            elif key == "r" and paused:
                paused = False
                logger.info("Processing resumed")
    except Exception:
        logger.exception("Unexpected webcam detection failure")
    finally:
        capture.release()
        cv2.destroyAllWindows()
        logger.info(stats.format_summary())
        logger.info("Application Finished")


if __name__ == "__main__":
    args = parse_args()
    run_webcam_detection(
        model_name=args.model,
        confidence=args.confidence,
        device=args.device,
    )
