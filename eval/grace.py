"""
GRACE: Granularity-robust evaluation metric for video chaptering.

Reference: ARC-Chapter (Pu, Wang, Ge, Ge, Li, Shan, 2025; arXiv 2511.14349).
The paper proposes GRACE to address the granularity ambiguity in chapter
annotations: different annotators may segment the same video at coarser or
finer levels of detail, and a strict one-to-one matching (as in SODA) penalizes
predictions that differ in granularity but agree in semantic coverage.

GRACE is a many-to-one metric. For each gold chapter G_i, a *set* of predicted
chapters P_i may be matched to it (DTW preserves temporal order). The score is

    GRACE = Σ_{(P_i, G_i) ∈ M(P, G)} φ(P_i, G_i) · BERTScore(P_i, G_i)

where φ is the average pairwise interval IoU over the matched set,

    φ(P_i, G_i) = (1 / (|P_i| * |G_i|)) Σ_{p ∈ P_i, g ∈ G_i} IoU(p, g)

In our case |G_i| = 1 (each gold is a single chapter), so φ reduces to the
average IoU between predictions in P_i and the gold chapter g_i.

This module provides a reference implementation. The paper does not release
official code, so the BERTScore encoder choice and DTW formulation are
explicit choices documented here:

  - BERTScore: F1 of bert-score with `roberta-large` is the default, matching
    the bert-score library default for English. The encoder is configurable
    via the `similarity` parameter.
  - DTW: many-to-one alignment with two transitions per state: "stay" (assign
    the next prediction to the current gold) or "advance" (assign the next
    prediction to a new gold). This forces every gold to receive at least one
    matched prediction. Predictions whose best-match IoU falls below
    `iou_threshold` (default 0) can be reported as unmatched in the result
    object but they still participate in the DTW alignment by default.

The metric is normalized: `GraceResult.grace` is the mean of the per-pair
contributions, divided by the number of gold chapters. Range [0, 1]. Higher
is better.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Protocol, Sequence

from eval.intervals import Interval, iou


@dataclass(frozen=True)
class Chapter:
    """A predicted or gold chapter: temporal interval plus title text."""

    start: int  # ms
    end: int  # ms
    title: str

    @property
    def interval(self) -> Interval:
        return Interval(self.start, self.end)


class TitleSimilarity(Protocol):
    """Callable that scores semantic similarity between paired title strings.

    Implementations receive lists of (candidate, reference) pairs and return
    a list of similarity scores in [0, 1] of the same length.
    """

    def __call__(self, candidates: Sequence[str], references: Sequence[str]) -> list[float]: ...


class JaccardSimilarity:
    """Word-level Jaccard similarity. Cheap, deterministic, no model dependency.

    Useful as a default fallback and for unit testing GRACE without requiring
    bert-score and a downloaded transformer model. Lexical overlap, lowercased,
    punctuation stripped to alphanumeric tokens.
    """

    def __call__(
        self, candidates: Sequence[str], references: Sequence[str]
    ) -> list[float]:
        if len(candidates) != len(references):
            raise ValueError("candidates and references must be the same length")
        return [self._score(c, r) for c, r in zip(candidates, references)]

    @staticmethod
    def _tokenize(s: str) -> set[str]:
        return {t for t in "".join(c.lower() if c.isalnum() else " " for c in s).split() if t}

    @classmethod
    def _score(cls, a: str, b: str) -> float:
        ta, tb = cls._tokenize(a), cls._tokenize(b)
        if not ta and not tb:
            return 1.0
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)


class BERTScoreSimilarity:
    """BERTScore F1 wrapper. Lazy-imports bert-score to avoid the dependency cost
    when callers prefer a lighter similarity (e.g., JaccardSimilarity for tests).
    """

    def __init__(self, model_type: str = "roberta-large", lang: str = "en") -> None:
        try:
            from bert_score import score as _bert_score  # type: ignore
        except ImportError as e:
            raise ImportError(
                "BERTScoreSimilarity requires `bert-score` (pip install bert-score)."
            ) from e
        self._score = _bert_score
        self.model_type = model_type
        self.lang = lang

    def __call__(
        self, candidates: Sequence[str], references: Sequence[str]
    ) -> list[float]:
        if not candidates:
            return []
        _, _, f1 = self._score(
            list(candidates),
            list(references),
            model_type=self.model_type,
            lang=self.lang,
            verbose=False,
        )
        return f1.tolist()


@dataclass
class GraceResult:
    """Output of compute_grace."""

    grace: float
    """Headline score in [0, 1]. Mean over gold chapters of φ(P_i, G_i) * sim(P_i, G_i)."""

    matched_pairs: list[tuple[list[int], int]] = field(default_factory=list)
    """List of (predicted_indices, gold_index) for each matched pair."""

    per_pair_iou: list[float] = field(default_factory=list)
    """φ(P_i, G_i) for each matched pair, in the same order as matched_pairs."""

    per_pair_similarity: list[float] = field(default_factory=list)
    """Title similarity for each matched pair, in the same order."""

    unmatched_gold: list[int] = field(default_factory=list)
    """Indices of gold chapters that received no matched prediction."""

    unmatched_predicted: list[int] = field(default_factory=list)
    """Indices of predicted chapters whose best-match IoU fell below iou_threshold."""


# ----------------------------------------------------------------------
# Many-to-one DTW alignment
# ----------------------------------------------------------------------


def _dtw_many_to_one_alignment(
    pred: Sequence[Chapter], gold: Sequence[Chapter]
) -> list[int]:
    """
    Run many-to-one DTW to align predicted chapters to gold chapters.

    Returns a list of length `len(pred)` where the i-th entry is the gold index
    that prediction i was assigned to. Temporal order is preserved (predictions
    are consumed in order, gold indices monotonically non-decreasing).

    Cost = -IoU between the prediction and gold interval. DTW minimizes cost,
    so this maximizes total IoU subject to the temporal-order constraint.
    """
    n = len(pred)
    m = len(gold)
    if n == 0 or m == 0:
        return [-1] * n

    inf = math.inf
    # D[i][j] = best cumulative cost reaching the state where prediction i has
    # just been assigned to gold j. Two transitions:
    #   from D[i-1][j]   ("stay": prediction i and i-1 share gold j)
    #   from D[i-1][j-1] ("advance": prediction i starts a new gold j)
    D = [[inf] * m for _ in range(n)]
    back = [[(-1, -1)] * m for _ in range(n)]

    # Base case: prediction 0 must be assigned to gold 0 (preserve order).
    cost00 = -iou(pred[0].interval, gold[0].interval)
    D[0][0] = cost00
    back[0][0] = (-1, -1)

    for i in range(1, n):
        # Prediction i can only advance to gold j if i has had time to traverse
        # the previous golds. The earliest gold prediction i can land on is 0,
        # the latest is min(i, m-1).
        for j in range(min(i + 1, m)):
            cost_ij = -iou(pred[i].interval, gold[j].interval)
            best = inf
            best_back = (-1, -1)

            # Transition from D[i-1][j]: stay on gold j
            if D[i - 1][j] < best:
                best = D[i - 1][j]
                best_back = (i - 1, j)

            # Transition from D[i-1][j-1]: advance to gold j
            if j > 0 and D[i - 1][j - 1] < best:
                best = D[i - 1][j - 1]
                best_back = (i - 1, j - 1)

            if best == inf:
                continue
            D[i][j] = best + cost_ij
            back[i][j] = best_back

    # Find the best terminal state. We require ending at gold m-1 (all golds
    # must have been visited because each "advance" increments j by 1 and we
    # must reach the last gold).
    end_j = m - 1
    if D[n - 1][end_j] == inf:
        # Pathological: too few predictions to reach all gold. Fall back to
        # greedy max-IoU assignment per prediction.
        return [_greedy_assign(p, gold) for p in pred]

    # Backtrace
    assignment = [-1] * n
    i, j = n - 1, end_j
    while i >= 0:
        assignment[i] = j
        prev_i, prev_j = back[i][j]
        if prev_i < 0:
            break
        i, j = prev_i, prev_j
    return assignment


def _greedy_assign(prediction: Chapter, gold: Sequence[Chapter]) -> int:
    """Greedy fallback: best-IoU gold for a single prediction. Returns -1 if all zero."""
    best = 0.0
    best_idx = -1
    for j, g in enumerate(gold):
        score = iou(prediction.interval, g.interval)
        if score > best:
            best = score
            best_idx = j
    return best_idx


# ----------------------------------------------------------------------
# GRACE
# ----------------------------------------------------------------------


def compute_grace(
    predicted: Sequence[Chapter],
    gold: Sequence[Chapter],
    similarity: Optional[TitleSimilarity] = None,
    iou_threshold: float = 0.0,
    title_separator: str = " ",
) -> GraceResult:
    """
    Compute GRACE for a single video's predicted vs gold chapter list.

    Args:
        predicted: predicted chapters in temporal order.
        gold: gold chapters in temporal order.
        similarity: callable to score title similarity (defaults to JaccardSimilarity).
            For paper-comparable numbers use BERTScoreSimilarity.
        iou_threshold: predictions whose match IoU falls below this are reported as
            unmatched in the result. They still participate in DTW alignment but
            do not contribute meaningfully.
        title_separator: used to join multiple predicted titles when a gold chapter
            has more than one prediction matched to it.

    Returns:
        GraceResult with the headline score and per-pair diagnostics.
    """
    if similarity is None:
        similarity = JaccardSimilarity()

    if not gold:
        return GraceResult(grace=0.0)

    if not predicted:
        return GraceResult(
            grace=0.0,
            unmatched_gold=list(range(len(gold))),
        )

    # Many-to-one DTW alignment.
    assignment = _dtw_many_to_one_alignment(predicted, gold)

    # Group predicted indices by their assigned gold index.
    groups: dict[int, list[int]] = {}
    for pred_idx, gold_idx in enumerate(assignment):
        if gold_idx < 0:
            continue
        groups.setdefault(gold_idx, []).append(pred_idx)

    # Build matched pairs in gold-index order for stable output.
    matched_pairs: list[tuple[list[int], int]] = []
    per_pair_iou: list[float] = []
    candidate_titles: list[str] = []
    reference_titles: list[str] = []
    unmatched_gold: list[int] = []
    unmatched_predicted: list[int] = []

    for gold_idx in range(len(gold)):
        pred_indices = groups.get(gold_idx, [])
        if not pred_indices:
            unmatched_gold.append(gold_idx)
            continue

        # φ(P_i, G_i): mean IoU over predictions in the group with gold_idx.
        # |G_i| = 1, so this is just mean IoU of the prediction set with the gold.
        phi = sum(
            iou(predicted[p].interval, gold[gold_idx].interval) for p in pred_indices
        ) / len(pred_indices)

        # If the group is below threshold, mark its predictions as unmatched and skip.
        if phi < iou_threshold:
            unmatched_predicted.extend(pred_indices)
            unmatched_gold.append(gold_idx)
            continue

        matched_pairs.append((pred_indices, gold_idx))
        per_pair_iou.append(phi)
        candidate_titles.append(
            title_separator.join(predicted[p].title for p in pred_indices).strip()
        )
        reference_titles.append(gold[gold_idx].title)

    # Compute title similarity in a single batched call (BERTScore benefits).
    per_pair_similarity = (
        similarity(candidate_titles, reference_titles) if candidate_titles else []
    )

    # GRACE = mean over gold chapters of (φ * sim).
    # Unmatched gold contribute 0.
    contributions = [
        phi * sim for phi, sim in zip(per_pair_iou, per_pair_similarity)
    ]
    grace = sum(contributions) / len(gold) if gold else 0.0

    return GraceResult(
        grace=grace,
        matched_pairs=matched_pairs,
        per_pair_iou=per_pair_iou,
        per_pair_similarity=per_pair_similarity,
        unmatched_gold=sorted(set(unmatched_gold)),
        unmatched_predicted=sorted(set(unmatched_predicted)),
    )
