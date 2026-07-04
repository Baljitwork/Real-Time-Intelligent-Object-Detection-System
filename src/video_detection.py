"""Run YOLO11 object detection on videos from the videos folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

try:
    from config import CONFIDENCE_THRESHOLD, MODEL_NAME,  MODEL_PATH, OUTPUT_DIR, VIDEOS_DIR
    from core.detector import ObjectDetector
    from utils.logger import get_logger
    from utils.runtime import (
        RuntimeStats,
        count_detected_classes,
        draw_runtime_overlay,
        predict_with_timing,
    )
except ImportError:
    from src.config import CONFIDENCE_THRESHOLD, MODEL_NAME,  MODEL_PATH , OUTPUT_DIR, VIDEOS_DIR
    from src.core.detector import ObjectDetector
    from src.utils.logger import get_logger
    from src.utils.runtime import (
        RuntimeStats,
        count_detected_classes,
        draw_runtime_overlay,
        predict_with_timing,
    )

logger = get_logger(__name__)

SUPPORTED_VIDEO_EXTENSIONS: set[str] = {".mp4", ".avi", ".mov", ".mkv"}
OUTPUT_VIDEOS_DIR: Path = OUTPUT_DIR / "videos"
DEFAULT_FPS: float = 30.0
PROGRESS_LOG_INTERVAL: int = 30


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run YOLO11 object detection on videos from the videos folder."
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
        help=f"YOLO model file to use. Default: {MODEL_NAME,  MODEL_PATH}",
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


def get_video_files(videos_dir: Path) -> list[Path]:
    """Return supported video files from a directory.

    Args:
        videos_dir: Directory to scan.

    Returns:
        Sorted list of supported video paths.
    """
    if not videos_dir.exists():
        return []

    return sorted(
        path
        for path in videos_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )


def get_output_path(video_path: Path, output_dir: Path) -> Path:
    """Build the detected-video output path.

    Args:
        video_path: Source video path.
        output_dir: Directory where results are written.

    Returns:
        Output video path using the original stem plus ``_detected``.
    """
    return output_dir / f"{video_path.stem}_detected{video_path.suffix}"


def get_video_writer_fourcc(video_path: Path) -> int:
    """Return a VideoWriter codec for the output video extension.

    Args:
        video_path: Output video path.

    Returns:
        OpenCV fourcc integer.
    """
    if video_path.suffix.lower() in {".mp4", ".mov", ".mkv"}:
        return cv2.VideoWriter_fourcc(*"mp4v")

    return cv2.VideoWriter_fourcc(*"XVID")


def get_capture_fps(capture: cv2.VideoCapture) -> float:
    """Return the source FPS or a sensible fallback.

    Args:
        capture: OpenCV video capture.

    Returns:
        Frames per second for output writing.
    """
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps and fps > 0:
        return float(fps)

    logger.warning("Unable to read source FPS; using %.2f FPS", DEFAULT_FPS)
    return DEFAULT_FPS


def log_video_progress(frame_index: int, total_frames: int, video_path: Path) -> None:
    """Log video processing progress.

    Args:
        frame_index: Number of processed frames.
        total_frames: Total frame count if available.
        video_path: Source video path.
    """
    if frame_index == 1 or frame_index % PROGRESS_LOG_INTERVAL != 0:
        return

    if total_frames > 0:
        progress = (frame_index / total_frames) * 100
        logger.info(
            "Processing %s: frame %s/%s (%.1f%%)",
            video_path.name,
            frame_index,
            total_frames,
            progress,
        )
        return

    logger.info("Processing %s: frame %s", video_path.name, frame_index)


def process_video(
    video_path: Path,
    detector: ObjectDetector,
    output_dir: Path,
    stats: RuntimeStats,
    confidence: float,
    model_name: str,
) -> None:
    """Run object detection on one video and save the annotated result.

    Args:
        video_path: Video file to process.
        detector: Initialized object detector.
        output_dir: Directory where the annotated video is saved.
        stats: Runtime statistics tracker.
        confidence: Minimum confidence threshold.
        model_name: YOLO model name displayed in the runtime overlay.

    Raises:
        RuntimeError: If the video cannot be opened, read, or written.
    """
    logger.info("Processing video: %s", video_path)

    capture = cv2.VideoCapture(str(video_path))
    writer: cv2.VideoWriter | None = None
    frame_index = 0

    try:
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        fps = get_capture_fps(capture)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        output_path = get_output_path(video_path=video_path, output_dir=output_dir)

        while True:
            success, frame = capture.read()
            if not success:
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
            annotated_frame = draw_runtime_overlay(
                frame=annotated_frame,
                class_counts=class_counts,
                model_name=model_name,
                fps_value=fps,
            )

            if writer is None:
                height, width = annotated_frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    get_video_writer_fourcc(output_path),
                    fps,
                    (width, height),
                )

                if not writer.isOpened():
                    raise RuntimeError(f"Unable to create video writer: {output_path}")

            writer.write(annotated_frame)
            frame_index += 1
            log_video_progress(
                frame_index=frame_index,
                total_frames=total_frames,
                video_path=video_path,
            )

        if frame_index == 0:
            raise RuntimeError(f"No frames were read from video: {video_path}")

        logger.info("Saved detected video: %s (%s frame(s))", output_path, frame_index)
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def run_video_detection(
    model_name: str = MODEL_NAME,
    confidence: float = CONFIDENCE_THRESHOLD,
    device: str | None = None,
) -> None:
    """Scan the videos folder and run object detection on each video."""
    device = resolve_device(device)
    input_source = str(VIDEOS_DIR)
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
        OUTPUT_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

        video_files = get_video_files(VIDEOS_DIR)
        if not video_files:
            logger.info("No supported videos found in %s", VIDEOS_DIR)
            return

        try:
            detector = ObjectDetector(model_name=model_name, device=device)
            logger.info("Model loaded: %s", model_name)
        except Exception:
            logger.exception("Model load failure")
            return

        logger.info("Found %s video(s) to process", len(video_files))

        for video_path in video_files:
            try:
                process_video(
                    video_path=video_path,
                    detector=detector,
                    output_dir=OUTPUT_VIDEOS_DIR,
                    stats=stats,
                    confidence=confidence,
                    model_name=model_name,
                )
            except Exception:
                logger.exception("Failed to process video: %s", video_path)

        logger.info("Video detection completed")
        logger.info(stats.format_summary())
    finally:
        logger.info("Application Finished")


if __name__ == "__main__":
    args = parse_args()
    run_video_detection(
        model_name=args.model,
        confidence=args.confidence,
        device=args.device,
    )
