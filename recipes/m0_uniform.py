"""M0: Uniform-N baseline.

Place N evenly-spaced boundaries across the video duration. No model, no
signals beyond the duration. Acts as a floor baseline: any reasonable method
should beat it.
"""

from __future__ import annotations

from eval.grace import Chapter
from recipes.shared import VideoSignals


class M0Uniform:
    """Predict N equally-sized chapters covering the full video."""

    def __init__(self, n_chapters: int = 10):
        if n_chapters <= 0:
            raise ValueError("n_chapters must be positive")
        self.n_chapters = n_chapters

    def __call__(self, signals: VideoSignals) -> list[Chapter]:
        if signals.duration_ms <= 0:
            return []

        boundaries = [
            int(round(i * signals.duration_ms / self.n_chapters))
            for i in range(self.n_chapters + 1)
        ]
        # Defensive: ensure strictly increasing
        for i in range(1, len(boundaries)):
            if boundaries[i] <= boundaries[i - 1]:
                boundaries[i] = boundaries[i - 1] + 1

        return [
            Chapter(
                start=boundaries[i],
                end=boundaries[i + 1],
                title=f"chapter {i + 1}",
            )
            for i in range(self.n_chapters)
        ]
