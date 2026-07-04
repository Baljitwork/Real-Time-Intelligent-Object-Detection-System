"""Frames-per-second tracking utilities."""

from __future__ import annotations

import time


class FPS:
    """Calculate frames per second using a monotonic high-resolution clock."""

    def __init__(self) -> None:
        """Initialize FPS counters."""
        self._frame_count = 0
        self._fps = 0.0
        self._last_time = time.perf_counter()

    def update(self) -> None:
        """Register a processed frame and refresh the FPS value once per second."""
        self._frame_count += 1
        current_time = time.perf_counter()
        elapsed_time = current_time - self._last_time

        if elapsed_time >= 1.0:
            self._fps = self._frame_count / elapsed_time
            self._frame_count = 0
            self._last_time = current_time

    def get_fps(self) -> float:
        """Return the most recently calculated FPS value."""
        return self._fps
