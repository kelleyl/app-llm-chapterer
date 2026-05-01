"""M4-rec: Recursive Language Model approach to description-conditioned alignment.

Following Zhang, Kraska, Khattab (MIT CSAIL, arXiv 2512.24601, Dec 2025).

Instead of stuffing the full multi-modal video signals into a single
long-context LLM call (the M4-flat path), the root LM has access to a Python
sandbox containing the structured signals as variables. It calls a worker LM
on chosen snippets to align specific description bullets to time ranges. The
recursion is bounded by a maximum depth and total worker-call budget.

This module provides a working, paper-faithful-but-simplified scaffold:

  - The "sandbox" is implemented as in-memory data structures the recipe
    accesses directly via Python (no actual sandboxed code execution).
  - The "root" is an iterative greedy controller that decides where to look
    next based on which bullets remain to align and the time cursor.
  - The "worker" is a `dspy.Predict` over `WorkerSnippetAlignment` that
    examines a localized snippet and returns an alignment.

For Phase 1, this scaffold is the M4-rec primary path. A more elaborate
controller using `dspy.ReAct` with explicit tools (`fetch_window`,
`describe_chunk`, `narrow_range`) is a likely follow-on if the simple
greedy controller leaves performance on the table.
"""

from __future__ import annotations

from typing import Optional

import dspy
from pydantic import BaseModel, Field

from eval.grace import Chapter
from recipes.shared import (
    TimedItem,
    VideoSignals,
    format_timed_items_for_prompt,
    items_in_window,
)


class WorkerAlignment(BaseModel):
    """Result of a worker-LM call on a snippet."""

    found: bool
    aligned_start_ms: int = 0
    aligned_end_ms: int = 0


class WorkerSnippetAlignment(dspy.Signature):
    """Worker LM: align ONE named broadcast segment within a snippet of video.

    Given a description bullet (the segment we are looking for) and a
    time-bounded snippet of the video signals (ASR, chyron OCR, captions),
    return your best-effort estimate of where this segment occurs in the
    snippet.

    Default to found=True with a best-effort time range whenever the snippet
    plausibly contains the segment. The named segment was definitely produced
    by the broadcaster in this program, and the snippet may contain only
    partial evidence (the start, the end, or a transition cue rather than the
    whole segment). Use any cue you have: speaker change, anchor sign-off,
    chyron text, brand names in commercials, music or applause stings.

    Only return found=False when the snippet's content is clearly about a
    different segment (e.g., a different commercial, a different news story,
    or a long stretch of unrelated dialogue). When unsure, prefer found=True
    with a wider time range.

    The aligned time range MUST fall within [snippet_start_ms, snippet_end_ms].
    """

    description_bullet: str = dspy.InputField(
        desc="the named broadcast segment we are trying to align"
    )
    snippet_start_ms: int = dspy.InputField()
    snippet_end_ms: int = dspy.InputField()
    snippet_signals: str = dspy.InputField(
        desc="ASR + visual signals from this time range, formatted as [start_ms-end_ms] text per line"
    )

    found: bool = dspy.OutputField(
        desc="True if the snippet plausibly contains the segment; only False when content clearly belongs to a different segment"
    )
    aligned_start_ms: int = dspy.OutputField(
        desc="Best-effort start timestamp within [snippet_start_ms, snippet_end_ms]; 0 only if found=False"
    )
    aligned_end_ms: int = dspy.OutputField(
        desc="Best-effort end timestamp within [snippet_start_ms, snippet_end_ms]; 0 only if found=False"
    )


class M4RecRecipe(dspy.Module):
    """M4-rec: recursive description-conditioned alignment.

    Args:
        max_calls_per_video: hard cap on worker LM calls per video. Prevents
            runaway recursion on hard-to-align bullets. Default 20.
        snippet_size_ms: size of each snippet window the worker examines.
            Default 5 minutes (300_000 ms).
        snippet_overlap_ms: overlap between consecutive snippets when the
            controller advances. Default 30s.
        max_recursion_depth: reserved for a future tree-of-thought variant
            that subdivides snippets when the worker reports ambiguity.
            Currently unused but stored for ablation logging.
    """

    def __init__(
        self,
        max_calls_per_video: int = 20,
        snippet_size_ms: int = 300_000,
        snippet_overlap_ms: int = 30_000,
        max_recursion_depth: int = 3,
    ):
        super().__init__()
        if snippet_size_ms <= 0:
            raise ValueError("snippet_size_ms must be positive")
        self.max_calls_per_video = max_calls_per_video
        self.snippet_size_ms = snippet_size_ms
        self.snippet_overlap_ms = snippet_overlap_ms
        self.max_recursion_depth = max_recursion_depth
        self.worker = dspy.Predict(WorkerSnippetAlignment)

    def forward(self, signals: VideoSignals) -> list[Chapter]:
        if signals.description_bullets is None:
            raise ValueError("M4-rec requires VideoSignals.description_bullets")
        if signals.duration_ms <= 0:
            return []

        bullets = list(signals.description_bullets)
        if not bullets:
            return []

        chapters: list[Chapter] = []
        cursor_ms = 0
        call_count = 0

        bullet_idx = 0
        while bullet_idx < len(bullets) and call_count < self.max_calls_per_video:
            bullet = bullets[bullet_idx]

            snippet_start = cursor_ms
            snippet_end = min(snippet_start + self.snippet_size_ms, signals.duration_ms)

            snippet_signals = self._format_snippet(signals, snippet_start, snippet_end)
            result = self.worker(
                description_bullet=bullet,
                snippet_start_ms=snippet_start,
                snippet_end_ms=snippet_end,
                snippet_signals=snippet_signals,
            )
            call_count += 1

            found = bool(getattr(result, "found", False))
            aligned_start = int(getattr(result, "aligned_start_ms", 0))
            aligned_end = int(getattr(result, "aligned_end_ms", 0))

            # Validate the alignment falls within the snippet and is non-degenerate
            if (
                found
                and aligned_start < aligned_end
                and snippet_start <= aligned_start
                and aligned_end <= snippet_end
            ):
                chapters.append(
                    Chapter(start=aligned_start, end=aligned_end, title=bullet)
                )
                cursor_ms = aligned_end
                bullet_idx += 1
            else:
                # Worker said the bullet isn't here, OR returned a degenerate
                # alignment. Advance the snippet window and try again. If we've
                # exhausted snippets up to end of video without finding the
                # bullet, skip this bullet AND reset the cursor to the last
                # successful alignment so subsequent bullets aren't poisoned by
                # a cursor stuck near the video end.
                next_cursor = snippet_end - self.snippet_overlap_ms
                if next_cursor <= cursor_ms or snippet_end >= signals.duration_ms:
                    bullet_idx += 1
                    cursor_ms = chapters[-1].end if chapters else 0
                else:
                    cursor_ms = next_cursor

        chapters.sort(key=lambda c: c.start)
        return chapters

    def _format_snippet(
        self, signals: VideoSignals, start_ms: int, end_ms: int
    ) -> str:
        """Concatenate ASR + visual signals overlapping the snippet window."""
        items: list[TimedItem] = []
        items.extend(items_in_window(signals.asr, start_ms, end_ms))
        items.extend(items_in_window(signals.chyron_ocr, start_ms, end_ms))
        items.extend(items_in_window(signals.visual_captions, start_ms, end_ms))
        items.extend(items_in_window(signals.swt_timeframes, start_ms, end_ms))
        return format_timed_items_for_prompt(items)
