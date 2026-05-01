"""M4-flat: Description-conditioned single-shot chapter alignment.

Given the parsed FuzzyMemoriesTV uploader description (an ordered list of
named segment bullets) and the multi-modal video signals, ask a long-context
LLM in a single call to align each bullet to a [start_ms, end_ms] interval.

This is the **chapter alignment** formulation (rather than chapter detection):
the model does not invent chapters from scratch. It takes the gold-quality
ordered segment list from the uploader and only places it in time.

Distinguishes our recipe from VidChapters-7M / VidAtlas / Chapter-Llama,
which all condition on uploader timestamps as gold rather than uploader prose.
"""

from __future__ import annotations

from typing import Optional

import dspy
from pydantic import BaseModel, Field

from eval.grace import Chapter
from recipes.shared import (
    VideoSignals,
    format_timed_items_for_prompt,
)


class AlignedBullet(BaseModel):
    """A single description bullet aligned to a video time range."""

    bullet_index: int = Field(description="zero-based index of the description bullet")
    start_ms: int
    end_ms: int


class ChapterAlignment(dspy.Signature):
    """Align an ordered list of named broadcast segments to time ranges in the video.

    The description bullets are taken verbatim from the broadcaster's uploader
    description (e.g., "Commercial: Geritol", "Bob reads the following
    headlines: <story>", "Segment 2 begins with..."). They appear in broadcast
    order. Your job is to find the temporal range in which each bullet's
    content occurs.

    Constraints:
      - Output one alignment per input bullet, in input order.
      - Time ranges must respect order (a later bullet's start_ms >= an earlier
        bullet's end_ms).
      - Time ranges must be within [0, duration_ms].
      - Use ASR text to anchor speech-bearing bullets (story content,
        anchor lead-ins, sign-offs).
      - Use chyron OCR and visual captions to anchor non-speech bullets
        (sponsor billboards, station IDs, commercials with brand text).
      - When a bullet describes a commercial, expect duration roughly 15-60s.
      - When a bullet describes a news story, expect 60-300s.
    """

    duration_ms: int = dspy.InputField(desc="total video duration in ms")
    description_bullets: list[str] = dspy.InputField(
        desc="ordered list of named broadcast segments from the uploader description"
    )
    asr_text: str = dspy.InputField(
        desc="full ASR transcript with timestamps inline (one sentence per line)"
    )
    visual_text: str = dspy.InputField(
        desc="visual signals (chyron OCR, scene labels, captions) with timestamps"
    )

    aligned_bullets: list[AlignedBullet] = dspy.OutputField(
        desc="one entry per input bullet, in order, with the aligned time range"
    )


class M4FlatRecipe(dspy.Module):
    """M4-flat: single-shot description-conditioned chapter alignment."""

    def __init__(self):
        super().__init__()
        # Full-broadcast alignment already needs a large output budget for the
        # alignment list. Avoid ChainOfThought here: on real broadcasts it tends
        # to spend thousands of tokens narrating the whole transcript before
        # emitting `aligned_bullets`, which causes truncation.
        self.align = dspy.Predict(ChapterAlignment)

    def forward(self, signals: VideoSignals) -> list[Chapter]:
        if signals.description_bullets is None:
            raise ValueError("M4-flat requires VideoSignals.description_bullets")
        if signals.duration_ms <= 0:
            return []

        bullets = list(signals.description_bullets)
        if not bullets:
            return []

        asr_text = format_timed_items_for_prompt(signals.asr)
        visual_text = format_timed_items_for_prompt(
            list(signals.chyron_ocr) + list(signals.visual_captions) + list(signals.swt_timeframes)
        )

        result = self.align(
            duration_ms=signals.duration_ms,
            description_bullets=bullets,
            asr_text=asr_text,
            visual_text=visual_text,
        )

        chapters: list[Chapter] = []
        seen: set[int] = set()
        for entry in getattr(result, "aligned_bullets", []) or []:
            idx = int(entry.bullet_index) if hasattr(entry, "bullet_index") else int(entry["bullet_index"])
            if idx in seen or idx < 0 or idx >= len(bullets):
                continue
            seen.add(idx)
            start_ms = int(entry.start_ms) if hasattr(entry, "start_ms") else int(entry["start_ms"])
            end_ms = int(entry.end_ms) if hasattr(entry, "end_ms") else int(entry["end_ms"])
            chapters.append(
                Chapter(
                    start=max(0, start_ms),
                    end=min(signals.duration_ms, end_ms),
                    title=bullets[idx],
                )
            )

        chapters.sort(key=lambda c: c.start)
        return chapters
