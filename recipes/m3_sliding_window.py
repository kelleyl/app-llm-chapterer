"""M3: Sliding-window LLM boundary classifier.

For each window of size W (default 120s) stepped by S (default 60s), assemble
the multi-modal signals overlapping the window into a "narrative log" and ask
an LLM to decide whether a chapter boundary occurs within the window.
Predicted boundaries are post-processed into a chapter list.

This is the modernized version of the early experimentation in
`app-llm-chapterer`. It uses DSPy modules (Qwen 3.5 by default), is not
hardcoded to PBS-news structure, and exposes the prompt/optimizer surface
through `dspy.ChainOfThought` for later GEPA tuning.
"""

from __future__ import annotations

from typing import Optional

import dspy

from eval.grace import Chapter
from recipes.shared import (
    TimedItem,
    VideoSignals,
    format_timed_items_for_prompt,
    items_in_window,
)


class WindowBoundaryDecision(dspy.Signature):
    """Decide whether a chapter boundary occurs within the given window of a
    broadcast video, and if so where.

    A "chapter" is a coherent program segment: a news story, a game-show round,
    a sponsor message, a sign-off, or similar. Boundaries occur where one such
    segment ends and another begins.

    Use the multi-modal signals (ASR transcript, visual scene labels and OCR,
    audio events) jointly. Strong cues include: speaker change, station ID
    overlay, "we'll be right back" / "back after this" / "and now to..."
    transitions, music or applause stings, and chyron text changes.
    """

    window_start_ms: int = dspy.InputField()
    window_end_ms: int = dspy.InputField()
    asr_in_window: str = dspy.InputField(
        desc="ASR sentences in this window, formatted as [start_ms-end_ms] text"
    )
    visual_in_window: str = dspy.InputField(
        desc="Visual signals (chyron OCR, scene labels, captions) in this window"
    )

    has_boundary: bool = dspy.OutputField(
        desc="True if a chapter boundary occurs strictly inside this window"
    )
    boundary_timestamp_ms: int = dspy.OutputField(
        desc="If has_boundary, the millisecond timestamp of the boundary; else 0"
    )
    segment_before_type: str = dspy.OutputField(
        desc="Short label for the segment ending at the boundary (e.g., 'news_story', 'commercial', 'sign_off')"
    )
    segment_after_type: str = dspy.OutputField(
        desc="Short label for the segment starting at the boundary"
    )


class M3SlidingWindow(dspy.Module):
    """M3: sliding-window boundary classifier."""

    def __init__(
        self,
        window_size_ms: int = 120_000,
        step_ms: int = 60_000,
        deduplication_window_ms: int = 15_000,
    ):
        super().__init__()
        self.window_size_ms = window_size_ms
        self.step_ms = step_ms
        self.deduplication_window_ms = deduplication_window_ms
        self.classify = dspy.ChainOfThought(WindowBoundaryDecision)

    def forward(self, signals: VideoSignals) -> list[Chapter]:
        if signals.duration_ms <= 0:
            return []

        boundary_timestamps: list[int] = []

        start_ms = 0
        while start_ms < signals.duration_ms:
            end_ms = min(start_ms + self.window_size_ms, signals.duration_ms)

            asr_in_window = format_timed_items_for_prompt(
                items_in_window(signals.asr, start_ms, end_ms)
            )
            visual_text = format_timed_items_for_prompt(
                items_in_window(
                    list(signals.chyron_ocr) + list(signals.visual_captions) + list(signals.swt_timeframes),
                    start_ms,
                    end_ms,
                )
            )

            result = self.classify(
                window_start_ms=start_ms,
                window_end_ms=end_ms,
                asr_in_window=asr_in_window,
                visual_in_window=visual_text,
            )

            if getattr(result, "has_boundary", False):
                ts = int(getattr(result, "boundary_timestamp_ms", 0))
                if start_ms <= ts <= end_ms:
                    boundary_timestamps.append(ts)

            if end_ms >= signals.duration_ms:
                break
            start_ms += self.step_ms

        return self._boundaries_to_chapters(boundary_timestamps, signals.duration_ms)

    def _boundaries_to_chapters(
        self, boundaries: list[int], duration_ms: int
    ) -> list[Chapter]:
        """Deduplicate near-coincident boundaries and convert to a chapter list."""
        sorted_b = sorted(set(boundaries))
        deduped: list[int] = []
        for b in sorted_b:
            if deduped and b - deduped[-1] < self.deduplication_window_ms:
                continue
            deduped.append(b)

        # Always start at 0 and end at duration
        all_breaks = [0] + [b for b in deduped if 0 < b < duration_ms] + [duration_ms]
        all_breaks = sorted(set(all_breaks))

        return [
            Chapter(
                start=all_breaks[i],
                end=all_breaks[i + 1],
                title="",
            )
            for i in range(len(all_breaks) - 1)
        ]
