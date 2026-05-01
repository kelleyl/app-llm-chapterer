"""Shared types for chaptering recipes (M0-M7).

A recipe is a callable that consumes a `VideoSignals` bundle for one video and
returns a `list[Chapter]` (predicted chapter list, sorted by start time). All
methods compared in Phase 1 share this interface so they can be evaluated by
the same harness without per-method special cases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence, runtime_checkable

from eval.grace import Chapter


@dataclass(frozen=True)
class TimedItem:
    """A single time-stamped signal item.

    Used uniformly for ASR sentences, chyron OCR results, visual captions, and
    SWT timeframes. `text` holds the human-readable content (transcript text,
    OCR text, caption text, or scene-type label).
    """

    start_ms: int
    end_ms: int
    text: str


@dataclass
class VideoSignals:
    """All inputs available to a chaptering recipe for a single video.

    Description bullets are optional because not every video has a parsed
    FuzzyMemoriesTV-style description. M4-flat and M4-rec require it; M0/M1/M2/M3
    do not.
    """

    video_id: str
    duration_ms: int
    asr: list[TimedItem] = field(default_factory=list)
    chyron_ocr: list[TimedItem] = field(default_factory=list)
    visual_captions: list[TimedItem] = field(default_factory=list)
    swt_timeframes: list[TimedItem] = field(default_factory=list)
    description_bullets: Optional[list[str]] = None


@runtime_checkable
class ChapteringRecipe(Protocol):
    """Common interface for all candidate chaptering methods.

    Implementations are typically `dspy.Module` subclasses or plain callables.
    They consume a `VideoSignals` bundle and produce an ordered list of
    `Chapter` predictions.
    """

    def __call__(self, signals: VideoSignals) -> list[Chapter]: ...


# ---------- helpers ----------


def items_in_window(
    items: Sequence[TimedItem], window_start_ms: int, window_end_ms: int
) -> list[TimedItem]:
    """Filter timed items to those overlapping a given time window."""
    return [
        item
        for item in items
        if item.end_ms >= window_start_ms and item.start_ms <= window_end_ms
    ]


def format_timed_items_for_prompt(items: Sequence[TimedItem]) -> str:
    """Render a sequence of timed items as a textual log for LLM prompts.

    Format: `[start_ms-end_ms] text` per line, sorted by start_ms.
    """
    sorted_items = sorted(items, key=lambda it: it.start_ms)
    return "\n".join(
        f"[{it.start_ms}-{it.end_ms}] {it.text}" for it in sorted_items if it.text.strip()
    )
