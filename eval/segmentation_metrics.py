"""
Pk and WindowDiff metrics for chapter boundary evaluation.

  Pk         : Beeferman, Berger, Lafferty 1999. Probability that two
               positions k apart disagree on same-segment-or-not between
               reference and hypothesis. Asymmetric: penalizes false
               negatives more than false positives, and ignores extra
               boundaries within a window.

  WindowDiff : Pevzner & Hearst 2002. For each window of size k, compares
               the number of reference boundaries to the number of
               hypothesis boundaries. Symmetric, penalizes over-segmentation.

Both are error rates in [0, 1], lower is better. By convention `k` defaults
to half the mean reference segment length (Beeferman 1999).

Inputs are chapter lists (`Chapter` objects from eval.grace). Each chapter has
a `[start, end)` interval in milliseconds. The timeline is discretized at
1-second resolution by default (configurable). Positions outside any chapter
are assigned a sentinel "gap" id so they remain comparable.
"""

from __future__ import annotations

from typing import Optional, Sequence

from eval.grace import Chapter


def _to_segment_ids(chapters: Sequence[Chapter], length_units: int, ms_per_unit: int) -> list[int]:
    """Discretize the timeline into segment ids.

    Position p (in units) is assigned the id of the chapter whose interval
    contains the timestamp `p * ms_per_unit`. Positions not contained in any
    chapter get the sentinel id `-1` (a "gap" between annotations).
    """
    ids = [-1] * length_units
    for idx, ch in enumerate(chapters):
        start_unit = ch.start // ms_per_unit
        end_unit = (ch.end + ms_per_unit - 1) // ms_per_unit  # ceil
        start_unit = max(0, start_unit)
        end_unit = min(length_units, end_unit)
        for p in range(start_unit, end_unit):
            ids[p] = idx
    return ids


def _document_length_units(chapters: Sequence[Chapter], ms_per_unit: int) -> int:
    if not chapters:
        return 0
    end_ms = max(ch.end for ch in chapters)
    return (end_ms + ms_per_unit - 1) // ms_per_unit


def _default_k(gold_ids: list[int]) -> int:
    """Default k = half the mean reference segment length, per Beeferman 1999."""
    if not gold_ids:
        return 1
    seg_lengths: list[int] = []
    current_id = gold_ids[0]
    current_len = 1
    for v in gold_ids[1:]:
        if v == current_id:
            current_len += 1
        else:
            seg_lengths.append(current_len)
            current_id = v
            current_len = 1
    seg_lengths.append(current_len)
    if not seg_lengths:
        return 1
    mean_len = sum(seg_lengths) / len(seg_lengths)
    return max(1, int(round(mean_len / 2)))


def _aligned_ids(
    predicted: Sequence[Chapter],
    gold: Sequence[Chapter],
    ms_per_unit: int,
) -> tuple[list[int], list[int]]:
    """Discretize both chapter lists into aligned per-unit segment id sequences."""
    pred_len = _document_length_units(predicted, ms_per_unit)
    gold_len = _document_length_units(gold, ms_per_unit)
    length = max(pred_len, gold_len)
    if length == 0:
        return [], []

    gold_ids = _to_segment_ids(gold, length, ms_per_unit)
    pred_ids = _to_segment_ids(predicted, length, ms_per_unit)
    return pred_ids, gold_ids


def pk(
    predicted: Sequence[Chapter],
    gold: Sequence[Chapter],
    k: Optional[int] = None,
    ms_per_unit: int = 1000,
) -> float:
    """
    Compute Pk (Beeferman, Berger, Lafferty 1999).

    Lower is better. 0 means perfect, 1 means consistent disagreement at
    distance k. Random baselines are typically around 0.5.

    Args:
        predicted: predicted chapter list.
        gold: gold chapter list.
        k: window size in units (default ms). If None, set to half the mean
           reference segment length.
        ms_per_unit: discretization granularity. 1000 = per-second (default).

    Returns:
        Error rate in [0, 1].
    """
    pred_ids, gold_ids = _aligned_ids(predicted, gold, ms_per_unit)
    if not gold_ids:
        return 0.0
    if k is None:
        k = _default_k(gold_ids)
    if k <= 0 or k >= len(gold_ids):
        return 0.0

    n_windows = len(gold_ids) - k
    errors = 0
    for i in range(n_windows):
        same_in_gold = gold_ids[i] == gold_ids[i + k]
        same_in_pred = pred_ids[i] == pred_ids[i + k]
        if same_in_gold != same_in_pred:
            errors += 1
    return errors / n_windows


def windowdiff(
    predicted: Sequence[Chapter],
    gold: Sequence[Chapter],
    k: Optional[int] = None,
    ms_per_unit: int = 1000,
) -> float:
    """
    Compute WindowDiff (Pevzner & Hearst 2002).

    Lower is better. Counts windows where the number of reference boundaries
    inside the window differs from the number of hypothesis boundaries inside
    the window. Symmetric in over- and under-segmentation, unlike Pk.

    Args:
        predicted: predicted chapter list.
        gold: gold chapter list.
        k: window size in units. Defaults to half the mean reference segment length.
        ms_per_unit: discretization granularity (default 1000 = per-second).

    Returns:
        Error rate in [0, 1] (technically can exceed 1 in pathological cases).
    """
    pred_ids, gold_ids = _aligned_ids(predicted, gold, ms_per_unit)
    if not gold_ids:
        return 0.0
    if k is None:
        k = _default_k(gold_ids)
    if k <= 0 or k >= len(gold_ids):
        return 0.0

    n_windows = len(gold_ids) - k
    errors = 0
    for i in range(n_windows):
        gold_boundaries = sum(
            1 for j in range(i, i + k) if gold_ids[j] != gold_ids[j + 1]
        )
        pred_boundaries = sum(
            1 for j in range(i, i + k) if pred_ids[j] != pred_ids[j + 1]
        )
        if gold_boundaries != pred_boundaries:
            errors += 1
    return errors / n_windows


def boundary_f1(
    predicted: Sequence[Chapter],
    gold: Sequence[Chapter],
    tolerance_seconds: float,
) -> tuple[float, float, float]:
    """
    Compute boundary precision/recall/F1 with a temporal tolerance.

    A predicted boundary at time t is correct if there exists a gold boundary
    within [t - tolerance, t + tolerance]. Each gold boundary can match at
    most one predicted boundary (greedy nearest-match).

    Boundaries are taken to be the start times of chapters 1..N (the start of
    chapter 0 is the document start and is not counted as a boundary).

    Args:
        predicted: predicted chapter list.
        gold: gold chapter list.
        tolerance_seconds: half-window for matching, in seconds.

    Returns:
        (precision, recall, f1) in [0, 1].
    """
    tol_ms = tolerance_seconds * 1000

    pred_boundaries = [c.start for c in predicted[1:]] if len(predicted) > 1 else []
    gold_boundaries = [c.start for c in gold[1:]] if len(gold) > 1 else []

    if not pred_boundaries and not gold_boundaries:
        return 1.0, 1.0, 1.0

    # Greedy match: each predicted boundary tries to claim the nearest unclaimed gold.
    matched_gold: set[int] = set()
    tp = 0
    for p in pred_boundaries:
        best_idx = -1
        best_dist = tol_ms + 1
        for j, g in enumerate(gold_boundaries):
            if j in matched_gold:
                continue
            dist = abs(p - g)
            if dist <= tol_ms and dist < best_dist:
                best_dist = dist
                best_idx = j
        if best_idx >= 0:
            matched_gold.add(best_idx)
            tp += 1

    precision = tp / len(pred_boundaries) if pred_boundaries else 0.0
    recall = tp / len(gold_boundaries) if gold_boundaries else 0.0
    if precision + recall == 0:
        return precision, recall, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1
