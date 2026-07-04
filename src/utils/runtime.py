"""Runtime object counting, overlays, summaries, and screenshots."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2


OVERLAY_X: int = 10
OVERLAY_Y: int = 30
OVERLAY_LINE_HEIGHT: int = 24
OVERLAY_FONT_SCALE: float = 0.65
OVERLAY_THICKNESS: int = 2
OVERLAY_TEXT_COLOR: tuple[int, int, int] = (0, 255, 0)
OVERLAY_SHADOW_COLOR: tuple[int, int, int] = (0, 0, 0)


class RuntimeStats:
    """Track runtime performance statistics across processed frames."""

    def __init__(self) -> None:
        """Initialize runtime counters."""
        self.frames_processed = 0
        self.total_inference_time_seconds = 0.0
        self.maximum_objects_in_one_frame = 0
        self.total_objects_detected = 0
        self.screenshots_saved = 0
        self.session_start_time = datetime.now()
        self.session_end_time: datetime | None = None

    def update(
        self,
        class_counts: Counter[str],
        inference_time_seconds: float,
    ) -> None:
        """Record one processed frame.

        Args:
            class_counts: Object counts detected in the current frame.
            inference_time_seconds: Detector inference time for the frame.
        """
        object_count = sum(class_counts.values())
        self.frames_processed += 1
        self.total_inference_time_seconds += inference_time_seconds
        self.total_objects_detected += object_count
        self.maximum_objects_in_one_frame = max(
            self.maximum_objects_in_one_frame,
            object_count,
        )

    def record_screenshot(self) -> None:
        """Record one saved screenshot."""
        self.screenshots_saved += 1

    def finish(self) -> None:
        """Mark the session as finished."""
        if self.session_end_time is None:
            self.session_end_time = datetime.now()

    def get_runtime_duration_seconds(self) -> float:
        """Return total session duration in seconds."""
        end_time = self.session_end_time or datetime.now()
        return max((end_time - self.session_start_time).total_seconds(), 0.0)

    def get_average_fps(self) -> float:
        """Return average frames per second for the session."""
        duration_seconds = self.get_runtime_duration_seconds()
        if duration_seconds <= 0 or self.frames_processed == 0:
            return 0.0

        return self.frames_processed / duration_seconds

    def get_average_inference_time_ms(self) -> float:
        """Return average inference time in milliseconds."""
        if self.frames_processed == 0:
            return 0.0

        return (self.total_inference_time_seconds / self.frames_processed) * 1000

    def get_average_objects_per_frame(self) -> float:
        """Return average object detections per processed frame."""
        if self.frames_processed == 0:
            return 0.0

        return self.total_objects_detected / self.frames_processed

    def format_duration(self) -> str:
        """Return total runtime duration as HH:MM:SS."""
        total_seconds = int(round(self.get_runtime_duration_seconds()))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def format_summary(self) -> str:
        """Return a formatted runtime summary."""
        self.finish()
        border = "=" * 50
        lines = [
            "Application finished successfully.",
            "",
            border,
            "SESSION SUMMARY",
            border,
            f"Frames Processed : {self.frames_processed}",
            f"Average FPS : {self.get_average_fps():.2f}",
            f"Average Inference Time : {self.get_average_inference_time_ms():.1f} ms",
            f"Maximum Objects In One Frame : {self.maximum_objects_in_one_frame}",
            f"Average Objects Per Frame : {self.get_average_objects_per_frame():.2f}",
            f"Screenshots Saved : {self.screenshots_saved}",
            f"Runtime Duration : {self.format_duration()}",
            border,
        ]

        return "\n".join(lines)


def predict_with_timing(
    detector: Any,
    frame: cv2.typing.MatLike,
    confidence: float,
) -> tuple[cv2.typing.MatLike, list[Any], float]:
    """Run detector prediction and return elapsed inference time.

    Args:
        detector: Initialized object detector.
        frame: OpenCV frame in BGR format.
        confidence: Minimum confidence threshold.

    Returns:
        Annotated frame, raw detector results, and inference time in seconds.
    """
    start_time = perf_counter()
    annotated_frame, results = detector.predict(
        frame=frame,
        confidence=confidence,
    )
    inference_time_seconds = perf_counter() - start_time
    return annotated_frame, results, inference_time_seconds


def normalize_class_name(class_name: str) -> str:
    """Return a display-friendly class name.

    Args:
        class_name: Raw class name from the detector model.

    Returns:
        Title-cased class name for overlays and summaries.
    """
    return class_name.replace("_", " ").title()


def count_detected_classes(results: list[Any]) -> Counter[str]:
    """Count detected object classes from YOLO results.

    Args:
        results: Ultralytics detection results.

    Returns:
        Counts by display-friendly class name.
    """
    class_counts: Counter[str] = Counter()

    for result in results:
        names = getattr(result, "names", {})
        boxes = getattr(result, "boxes", None)
        class_ids = getattr(boxes, "cls", None) if boxes is not None else None

        if class_ids is None:
            continue

        for class_id in class_ids:
            class_index = int(class_id.item() if hasattr(class_id, "item") else class_id)
            class_name = names.get(class_index, str(class_index))
            class_counts[normalize_class_name(str(class_name))] += 1

    return class_counts


def draw_text_line(
    frame: cv2.typing.MatLike,
    text: str,
    y_position: int,
) -> None:
    """Draw one readable overlay text line on a frame.

    Args:
        frame: OpenCV frame to annotate.
        text: Text to draw.
        y_position: Baseline y-coordinate.
    """
    cv2.putText(
        frame,
        text,
        (OVERLAY_X, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        OVERLAY_FONT_SCALE,
        OVERLAY_SHADOW_COLOR,
        OVERLAY_THICKNESS + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (OVERLAY_X, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        OVERLAY_FONT_SCALE,
        OVERLAY_TEXT_COLOR,
        OVERLAY_THICKNESS,
        cv2.LINE_AA,
    )


def draw_runtime_overlay(
    frame: cv2.typing.MatLike,
    class_counts: Counter[str],
    model_name: str,
    fps_value: float | None = None,
) -> cv2.typing.MatLike:
    """Draw runtime information and current-frame object counts.

    Args:
        frame: OpenCV frame to annotate.
        class_counts: Object counts detected in the current frame.
        model_name: YOLO model name.
        fps_value: Current frames per second, if available.

    Returns:
        The annotated frame.
    """
    height, width = frame.shape[:2]
    total_objects = sum(class_counts.values())
    fps_text = f"{fps_value:.2f}" if fps_value is not None else "N/A"
    lines = [
        f"YOLO Model: {model_name}",
        f"FPS: {fps_text}",
        f"Resolution: {width}x{height}",
        f"Total Objects In Current Frame: {total_objects}",
        "Objects",
    ]

    if class_counts:
        lines.extend(
            f"{class_name} : {count}"
            for class_name, count in sorted(class_counts.items())
        )
    else:
        lines.append("None : 0")

    for index, line in enumerate(lines):
        draw_text_line(
            frame=frame,
            text=line,
            y_position=OVERLAY_Y + (index * OVERLAY_LINE_HEIGHT),
        )

    return frame


def save_screenshot(
    frame: cv2.typing.MatLike,
    screenshots_dir: Path,
    stats: RuntimeStats | None = None,
) -> Path:
    """Save the current frame as a timestamped screenshot.

    Args:
        frame: OpenCV frame to save.
        screenshots_dir: Output screenshot directory.
        stats: Runtime statistics tracker.

    Returns:
        Path to the saved screenshot.

    Raises:
        RuntimeError: If the screenshot cannot be saved.
    """
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    screenshot_path = screenshots_dir / f"Screenshot_{timestamp}.jpg"

    if not cv2.imwrite(str(screenshot_path), frame):
        raise RuntimeError(f"Unable to save screenshot: {screenshot_path}")

    if stats is not None:
        stats.record_screenshot()

    return screenshot_path
