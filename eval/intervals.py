"""Interval arithmetic for chapter evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    """A closed-open time interval [start, end). Units are caller-defined (typically ms)."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")

    @property
    def duration(self) -> int:
        return self.end - self.start


def iou(a: Interval, b: Interval) -> float:
    """Intersection-over-Union for two intervals. Returns 0 for disjoint intervals.

    Edge case: identical zero-duration intervals (e.g., gold annotations with
    start == end at the same point) return 1.0 by convention. This makes
    self-IoU equal to 1 for every interval.
    """
    if a.start == b.start and a.end == b.end:
        return 1.0

    intersect_start = max(a.start, b.start)
    intersect_end = min(a.end, b.end)
    if intersect_end <= intersect_start:
        return 0.0

    intersection = intersect_end - intersect_start
    union = a.duration + b.duration - intersection
    if union <= 0:
        return 0.0
    return intersection / union
