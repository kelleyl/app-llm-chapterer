"""
Unified evaluation harness: load gold + predicted MMIFs, run all metrics,
emit structured result.

Usage as library:
    from eval.harness import evaluate_pair, evaluate_batch

Usage as script:
    python -m eval.harness --gold-mmif G.mmif --pred-mmif P.mmif
    python -m eval.harness --gold-dir G/ --pred-dir P/ --output results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from eval.grace import (
    Chapter,
    JaccardSimilarity,
    TitleSimilarity,
    compute_grace,
)
from eval.segmentation_metrics import boundary_f1, pk, windowdiff


F1_TOLERANCES = (5, 10, 30, 60)


@dataclass
class EvalResult:
    video_id: str
    gold_segment_count: int
    pred_segment_count: int
    pk: float
    windowdiff: float
    boundary_f1: dict[str, dict[str, float]]
    """Keyed by tolerance label (e.g., '5s'); each value has 'precision'/'recall'/'f1'."""
    grace: float
    grace_unmatched_gold: int
    grace_unmatched_predicted: int
    notes: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# MMIF -> Chapter list
# ----------------------------------------------------------------------


def chapters_from_mmif(
    mmif_path: Path, swap_inverted: bool = False
) -> tuple[list[Chapter], list[str]]:
    """Extract chapter intervals from an MMIF file.

    Currently supports MMIFs that store chapters as TimeFrame annotations with
    `start`, `end`, and either `text`, `title`, or `label` properties for the
    chapter title. Spans across all views are concatenated and sorted by start.
    Time unit is assumed to be milliseconds (ms); seconds are auto-converted.

    Args:
        mmif_path: path to the MMIF file.
        swap_inverted: if True, annotations where end < start are auto-corrected
            (start and end swapped). If False (default), they are skipped and
            recorded in the returned warnings list.

    Returns:
        (chapters, warnings) where warnings describe any skipped or corrected
        annotations. Empty warnings list means clean parse.
    """
    with mmif_path.open() as f:
        doc = json.load(f)

    chapters: list[Chapter] = []
    warnings: list[str] = []

    for view in doc.get("views", []):
        view_meta = view.get("metadata", {})
        contains = view_meta.get("contains", {})

        # Determine timeUnit for this view (default ms)
        time_unit = "ms"
        for at_type, props in contains.items():
            if "TimeFrame" in at_type:
                time_unit = props.get("timeUnit", "ms")
                break

        for ann in view.get("annotations", []):
            if "TimeFrame" not in ann.get("@type", ""):
                continue
            props = ann.get("properties", {})
            start = props.get("start")
            end = props.get("end")
            if start is None or end is None:
                continue

            # Convert if not already ms
            if time_unit in ("seconds", "second"):
                start = int(start * 1000)
                end = int(end * 1000)
            elif time_unit in ("ms", "milliseconds", "millisecond"):
                start = int(start)
                end = int(end)
            else:
                # Frame units would need fps; we don't try to resolve here.
                continue

            ann_id = props.get("id", "?")
            if end < start:
                if swap_inverted:
                    warnings.append(
                        f"swapped inverted interval ann={ann_id} (was start={start}, end={end})"
                    )
                    start, end = end, start
                else:
                    warnings.append(
                        f"skipped inverted interval ann={ann_id} (start={start}, end={end})"
                    )
                    continue

            title = (
                props.get("text")
                or props.get("title")
                or props.get("label")
                or ""
            )
            if isinstance(title, str):
                title = title.strip()

            chapters.append(Chapter(start=start, end=end, title=title))

    chapters.sort(key=lambda c: c.start)
    return chapters, warnings


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------


def evaluate_pair(
    gold: Sequence[Chapter],
    predicted: Sequence[Chapter],
    video_id: str = "",
    similarity: Optional[TitleSimilarity] = None,
) -> EvalResult:
    """Compute all metrics for a single (gold, predicted) chapter pair."""
    notes: list[str] = []
    if not gold:
        notes.append("empty gold")
    if not predicted:
        notes.append("empty prediction")

    pk_score = pk(predicted, gold)
    wd_score = windowdiff(predicted, gold)

    bf1: dict[str, dict[str, float]] = {}
    for tol in F1_TOLERANCES:
        p, r, f = boundary_f1(predicted, gold, tolerance_seconds=tol)
        bf1[f"{tol}s"] = {"precision": p, "recall": r, "f1": f}

    grace_result = compute_grace(predicted, gold, similarity=similarity)

    return EvalResult(
        video_id=video_id,
        gold_segment_count=len(gold),
        pred_segment_count=len(predicted),
        pk=pk_score,
        windowdiff=wd_score,
        boundary_f1=bf1,
        grace=grace_result.grace,
        grace_unmatched_gold=len(grace_result.unmatched_gold),
        grace_unmatched_predicted=len(grace_result.unmatched_predicted),
        notes=notes,
    )


def evaluate_pair_from_mmif(
    gold_mmif: Path,
    pred_mmif: Path,
    similarity: Optional[TitleSimilarity] = None,
) -> EvalResult:
    """Convenience: load both MMIFs and run evaluate_pair."""
    gold, gold_warnings = chapters_from_mmif(gold_mmif)
    pred, pred_warnings = chapters_from_mmif(pred_mmif)
    video_id = gold_mmif.stem
    result = evaluate_pair(gold, pred, video_id=video_id, similarity=similarity)
    for w in gold_warnings:
        result.notes.append(f"gold MMIF: {w}")
    for w in pred_warnings:
        result.notes.append(f"pred MMIF: {w}")
    return result


def evaluate_batch(
    gold_dir: Path,
    pred_dir: Path,
    similarity: Optional[TitleSimilarity] = None,
    pred_suffix: str = ".mmif",
) -> list[EvalResult]:
    """Evaluate every gold MMIF against the same-stemmed file in pred_dir."""
    results: list[EvalResult] = []
    for gold_mmif in sorted(gold_dir.glob("*.mmif")):
        pred_mmif = pred_dir / (gold_mmif.stem + pred_suffix)
        if not pred_mmif.exists():
            results.append(
                EvalResult(
                    video_id=gold_mmif.stem,
                    gold_segment_count=0,
                    pred_segment_count=0,
                    pk=math.nan,
                    windowdiff=math.nan,
                    boundary_f1={
                        f"{t}s": {"precision": math.nan, "recall": math.nan, "f1": math.nan}
                        for t in F1_TOLERANCES
                    },
                    grace=math.nan,
                    grace_unmatched_gold=0,
                    grace_unmatched_predicted=0,
                    notes=[f"prediction file not found: {pred_mmif}"],
                )
            )
            continue
        results.append(
            evaluate_pair_from_mmif(gold_mmif, pred_mmif, similarity=similarity)
        )
    return results


# ----------------------------------------------------------------------
# CSV output
# ----------------------------------------------------------------------


def results_to_csv(results: Sequence[EvalResult], path: Path) -> None:
    """Write results as a flat CSV (one row per video, columns per metric)."""
    if not results:
        path.write_text("")
        return

    fieldnames = [
        "video_id",
        "gold_segment_count",
        "pred_segment_count",
        "pk",
        "windowdiff",
        "grace",
        "grace_unmatched_gold",
        "grace_unmatched_predicted",
    ]
    for tol in F1_TOLERANCES:
        fieldnames.extend([f"f1_{tol}s_precision", f"f1_{tol}s_recall", f"f1_{tol}s"])
    fieldnames.append("notes")

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {
                "video_id": r.video_id,
                "gold_segment_count": r.gold_segment_count,
                "pred_segment_count": r.pred_segment_count,
                "pk": r.pk,
                "windowdiff": r.windowdiff,
                "grace": r.grace,
                "grace_unmatched_gold": r.grace_unmatched_gold,
                "grace_unmatched_predicted": r.grace_unmatched_predicted,
                "notes": "; ".join(r.notes),
            }
            for tol in F1_TOLERANCES:
                tol_data = r.boundary_f1[f"{tol}s"]
                row[f"f1_{tol}s_precision"] = tol_data["precision"]
                row[f"f1_{tol}s_recall"] = tol_data["recall"]
                row[f"f1_{tol}s"] = tol_data["f1"]
            writer.writerow(row)


def summary(results: Sequence[EvalResult]) -> dict[str, float]:
    """Mean of each metric across results, ignoring NaN entries."""

    def _mean(values: Sequence[float]) -> float:
        finite = [v for v in values if not math.isnan(v)]
        return sum(finite) / len(finite) if finite else math.nan

    out: dict[str, float] = {
        "n": float(len(results)),
        "pk_mean": _mean([r.pk for r in results]),
        "windowdiff_mean": _mean([r.windowdiff for r in results]),
        "grace_mean": _mean([r.grace for r in results]),
    }
    for tol in F1_TOLERANCES:
        out[f"f1_{tol}s_mean"] = _mean(
            [r.boundary_f1[f"{tol}s"]["f1"] for r in results]
        )
    return out


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chaptering evaluation harness")
    p.add_argument("--gold-mmif", type=Path, help="Single gold MMIF")
    p.add_argument("--pred-mmif", type=Path, help="Single predicted MMIF")
    p.add_argument("--gold-dir", type=Path, help="Directory of gold MMIFs")
    p.add_argument("--pred-dir", type=Path, help="Directory of predicted MMIFs")
    p.add_argument("--output", type=Path, help="CSV output path (batch mode)")
    p.add_argument(
        "--similarity",
        choices=("jaccard", "bertscore"),
        default="jaccard",
        help="Title similarity for GRACE (default: jaccard, no model dependency)",
    )
    return p


def _resolve_similarity(name: str) -> TitleSimilarity:
    if name == "bertscore":
        from eval.grace import BERTScoreSimilarity

        return BERTScoreSimilarity()
    return JaccardSimilarity()


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)
    sim = _resolve_similarity(args.similarity)

    if args.gold_mmif and args.pred_mmif:
        result = evaluate_pair_from_mmif(args.gold_mmif, args.pred_mmif, similarity=sim)
        json.dump(asdict(result), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    if args.gold_dir and args.pred_dir:
        results = evaluate_batch(args.gold_dir, args.pred_dir, similarity=sim)
        if args.output:
            results_to_csv(results, args.output)
        s = summary(results)
        print(f"=== batch summary (n={int(s['n'])}) ===", file=sys.stderr)
        print(f"  Pk mean         : {s['pk_mean']:.4f}", file=sys.stderr)
        print(f"  WindowDiff mean : {s['windowdiff_mean']:.4f}", file=sys.stderr)
        print(f"  GRACE mean      : {s['grace_mean']:.4f}", file=sys.stderr)
        for tol in F1_TOLERANCES:
            print(f"  F1@{tol}s mean    : {s[f'f1_{tol}s_mean']:.4f}", file=sys.stderr)
        if not args.output:
            json.dump([asdict(r) for r in results], sys.stdout, indent=2)
            sys.stdout.write("\n")
        return 0

    print("error: provide either --gold-mmif/--pred-mmif or --gold-dir/--pred-dir", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
