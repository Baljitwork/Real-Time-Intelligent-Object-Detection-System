"""Run YOLO11 object detection on images from the images folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

try:
    from config import CONFIDENCE_THRESHOLD, IMAGES_DIR, MODEL_NAME,MODEL_PATH , OUTPUT_DIR
    from core.detector import ObjectDetector
    from utils.logger import get_logger
    from utils.runtime import (
        RuntimeStats,
        count_detected_classes,
        draw_runtime_overlay,
        predict_with_timing,
    )
except ImportError:
    from src.config import CONFIDENCE_THRESHOLD, IMAGES_DIR, MODEL_NAME,MODEL_PATH , OUTPUT_DIR
    from src.core.detector import ObjectDetector
    from src.utils.logger import get_logger
    from src.utils.runtime import (
        RuntimeStats,
        count_detected_classes,
        draw_runtime_overlay,
        predict_with_timing,
    )

logger = get_logger(__name__)

SUPPORTED_IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp"}
OUTPUT_IMAGES_DIR: Path = OUTPUT_DIR / "images"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run YOLO11 object detection on images from the images folder."
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Detection confidence threshold. Default: {CONFIDENCE_THRESHOLD}",
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help=f"YOLO model file to use. Default: {MODEL_NAME , MODEL_PATH}",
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
    print(f"Model: {model_name}")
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
    logger.info("Model Used: %s", model_name)
    logger.info("Device Used: %s", get_display_device(device))
    logger.info("Confidence Threshold: %s", confidence)
    logger.info("Input Source: %s", input_source)


def get_image_files(images_dir: Path) -> list[Path]:
    """Return supported image files from a directory.

    Args:
        images_dir: Directory to scan.

    Returns:
        Sorted list of supported image paths.
    """
    if not images_dir.exists():
        return []

    return sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def get_output_path(image_path: Path, output_dir: Path) -> Path:
    """Build the detected-image output path.

    Args:
        image_path: Source image path.
        output_dir: Directory where results are written.

    Returns:
        Output image path using the original stem plus ``_detected``.
    """
    return output_dir / f"{image_path.stem}_detected{image_path.suffix}"


def process_image(
    image_path: Path,
    detector: ObjectDetector,
    output_dir: Path,
    stats: RuntimeStats,
    confidence: float,
    model_name: str,
) -> None:
    """Run object detection on one image and save the annotated result.

    Args:
        image_path: Image file to process.
        detector: Initialized object detector.
        output_dir: Directory where the annotated image is saved.
        stats: Runtime statistics tracker.
        confidence: Minimum confidence threshold.
        model_name: YOLO model name displayed in the runtime overlay.

    Raises:
        ValueError: If the image cannot be read.
        RuntimeError: If the annotated image cannot be saved.
    """
    logger.info("Processing image: %s", image_path)

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    annotated_image, results, inference_time_seconds = predict_with_timing(
        detector=detector,
        frame=image,
        confidence=confidence,
    )
    class_counts = count_detected_classes(results)
    stats.update(
        class_counts=class_counts,
        inference_time_seconds=inference_time_seconds,
    )
    annotated_image = draw_runtime_overlay(
        frame=annotated_image,
        class_counts=class_counts,
        model_name=model_name,
    )

    output_path = get_output_path(image_path=image_path, output_dir=output_dir)
    if not cv2.imwrite(str(output_path), annotated_image):
        raise RuntimeError(f"Unable to save image: {output_path}")

    logger.info("Saved detected image: %s", output_path)


def run_image_detection(
    model_name: str = MODEL_NAME,
    confidence: float = CONFIDENCE_THRESHOLD,
    device: str | None = None,
) -> None:
    """Scan the images folder and run object detection on each image."""
    device = resolve_device(device)
    input_source = str(IMAGES_DIR)
    stats = RuntimeStats()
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

    try:
        OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

        image_files = get_image_files(IMAGES_DIR)
        if not image_files:
            logger.info("No supported images found in %s", IMAGES_DIR)
            return

        try:
            detector = ObjectDetector(model_name=model_name, device=device)
            logger.info("Model loaded: %s", model_name)
        except Exception:
            logger.exception("Model load failure")
            return

        logger.info("Found %s image(s) to process", len(image_files))

        for image_path in image_files:
            try:
                process_image(
                    image_path=image_path,
                    detector=detector,
                    output_dir=OUTPUT_IMAGES_DIR,
                    stats=stats,
                    confidence=confidence,
                    model_name=model_name,
                )
            except Exception:
                logger.exception("Failed to process image: %s", image_path)

        logger.info("Image detection completed")
        logger.info(stats.format_summary())
    finally:
        logger.info("Application Finished")


if __name__ == "__main__":
    args = parse_args()
    run_image_detection(
        model_name=args.model,
        confidence=args.confidence,
        device=args.device,
    )
