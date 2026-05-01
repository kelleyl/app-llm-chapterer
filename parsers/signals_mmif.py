"""Extract VideoSignals from a pipeline-output MMIF.

Looks across views for:
  - Parakeet ASR (Sentence + Token + TimeFrame alignments) → asr
  - TransNet shot boundaries (TimePoint annotations) → swt_timeframes (treated as
    shot-change events; each carries a "shot change" text marker so the
    sliding-window M3 prompt has something to attend to)
  - SWT scene labels (TimeFrame with `label` property like "chyron", "credits") → swt_timeframes
  - Qwen captions (TextDocument or TimeFrame with text per shot/window) → visual_captions
  - Chyron OCR (TextDocument linked to chyron TimeFrames) → chyron_ocr

App detection is by URI substring. The schema for each app's output follows
CLAMS conventions but exact property names vary, so this module tolerates
several common patterns. Future apps can be added by extending the dispatch
in `_dispatch_view_to_signal`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from recipes.shared import TimedItem, VideoSignals


def _resolve_time_unit(view: dict, at_type_substring: str = "") -> str:
    """Return 'ms' or 'seconds' or whatever the view declares for the given annotation type."""
    contains = view.get("metadata", {}).get("contains", {})
    for at_type, props in contains.items():
        if at_type_substring and at_type_substring not in at_type:
            continue
        return props.get("timeUnit", "ms")
    return "ms"


def _to_ms(value: float, unit: str) -> int:
    if unit in ("seconds", "second"):
        return int(value * 1000)
    return int(value)


def _video_duration_ms(mmif_doc: dict) -> int:
    """Best-effort duration extraction from MMIF metadata or annotations.

    Falls back to the maximum end-time across all timed annotations.
    """
    # Direct metadata if present
    for d in mmif_doc.get("documents", []):
        props = d.get("properties", {})
        for key in ("duration", "durationMs", "duration_ms"):
            v = props.get(key)
            if v is not None:
                return int(v) if v > 1000 else int(v * 1000)

    max_end = 0
    for view in mmif_doc.get("views", []):
        unit = _resolve_time_unit(view)
        for ann in view.get("annotations", []):
            props = ann.get("properties", {})
            end = props.get("end")
            if end is not None:
                end_ms = _to_ms(end, unit)
                if end_ms > max_end:
                    max_end = end_ms
    return max_end


def _is_view_from_app(view: dict, app_substring: str) -> bool:
    app_uri = str(view.get("metadata", {}).get("app", ""))
    return app_substring.lower() in app_uri.lower()


# ----------------------------------------------------------------------
# App-specific extractors
# ----------------------------------------------------------------------


def _extract_parakeet_asr(view: dict, mmif_doc: dict) -> list[TimedItem]:
    """Walk Parakeet's annotation graph to extract sentence-level ASR with timestamps.

    The CLAMS Parakeet wrapper emits five annotation types per view:
      - TextDocument (1): full transcript with character offsets
      - Token (per word): start/end in *character* offsets, text in `word`
      - TimeFrame (per word, label='speech'): start/end in ms
      - Alignment (per word): links Token <-> TimeFrame and Token <-> TextDocument
      - Sentence: a list of Token IDs in `targets`, plus the joined `text`

    Sentences have no direct timestamps. To get sentence start/end in ms:
      1. Build map token_id → TimeFrame (via Alignments where one side is Token, other TimeFrame)
      2. For each Sentence, look up its tokens' TimeFrames, take min(start) and max(end).
    """
    unit = _resolve_time_unit(view, "TimeFrame")

    # Index annotations by id (within-view ids look like "tf_1"; alignments and
    # cross-view refs may carry "v_0:tf_1" — strip the view prefix for matching).
    def _local_id(s: str) -> str:
        return s.split(":")[-1] if isinstance(s, str) else s

    by_id: dict[str, dict] = {}
    timeframes_by_id: dict[str, dict] = {}
    tokens_by_id: dict[str, dict] = {}
    sentences: list[dict] = []
    alignments: list[dict] = []

    for ann in view.get("annotations", []):
        at_type = ann.get("@type", "")
        props = ann.get("properties", {})
        ann_id = _local_id(props.get("id", ""))
        by_id[ann_id] = ann

        if "TimeFrame" in at_type:
            timeframes_by_id[ann_id] = ann
        elif "Token" in at_type:
            tokens_by_id[ann_id] = ann
        elif "Sentence" in at_type:
            sentences.append(ann)
        elif "Alignment" in at_type:
            alignments.append(ann)

    # Build token_id → timeframe_id map from alignments where one side is Token
    # and the other is TimeFrame.
    token_to_tf: dict[str, str] = {}
    for align in alignments:
        p = align.get("properties", {})
        src = _local_id(p.get("source"))
        tgt = _local_id(p.get("target"))
        if src in tokens_by_id and tgt in timeframes_by_id:
            token_to_tf[src] = tgt
        elif tgt in tokens_by_id and src in timeframes_by_id:
            token_to_tf[tgt] = src

    items: list[TimedItem] = []
    for sent in sentences:
        p = sent.get("properties", {})
        text = (p.get("text") or "").strip()
        targets = p.get("targets") or []
        if not text or not targets:
            continue

        starts: list[int] = []
        ends: list[int] = []
        for token_ref in targets:
            token_id = _local_id(token_ref)
            tf_id = token_to_tf.get(token_id)
            if not tf_id:
                continue
            tf_props = timeframes_by_id[tf_id].get("properties", {})
            s = tf_props.get("start")
            e = tf_props.get("end")
            if s is not None:
                starts.append(_to_ms(s, unit))
            if e is not None:
                ends.append(_to_ms(e, unit))

        if not starts or not ends:
            continue
        items.append(TimedItem(start_ms=min(starts), end_ms=max(ends), text=text))

    items.sort(key=lambda it: it.start_ms)
    return items


def _extract_transnet_shots(view: dict) -> list[TimedItem]:
    """TransNet view: shot boundaries as TimePoint or TimeFrame.

    Each boundary becomes a TimedItem with text 'shot change' and an instant
    duration (start == end). For TimeFrame-style outputs (one TimeFrame per
    shot), we also emit shot-start markers.
    """
    items: list[TimedItem] = []
    unit = _resolve_time_unit(view)

    for ann in view.get("annotations", []):
        at_type = ann.get("@type", "")
        props = ann.get("properties", {})

        if "TimePoint" in at_type:
            ts = props.get("timePoint")
            if ts is not None:
                t_ms = _to_ms(ts, unit)
                items.append(TimedItem(start_ms=t_ms, end_ms=t_ms, text="shot change"))

        elif "TimeFrame" in at_type:
            # Treat the start of each shot's TimeFrame as a shot change event.
            start = props.get("start")
            if start is not None:
                t_ms = _to_ms(start, unit)
                items.append(TimedItem(start_ms=t_ms, end_ms=t_ms, text="shot change"))

    items.sort(key=lambda it: it.start_ms)
    return items


def _extract_swt_timeframes(view: dict) -> list[TimedItem]:
    """SWT view: TimeFrames with label property (e.g., 'chyron', 'credits')."""
    items: list[TimedItem] = []
    unit = _resolve_time_unit(view)

    for ann in view.get("annotations", []):
        at_type = ann.get("@type", "")
        props = ann.get("properties", {})

        if "TimeFrame" in at_type:
            label = props.get("label") or ""
            start = props.get("start")
            end = props.get("end")
            if start is not None and end is not None and label:
                items.append(
                    TimedItem(
                        start_ms=_to_ms(start, unit),
                        end_ms=_to_ms(end, unit),
                        text=f"scene: {label}",
                    )
                )

    items.sort(key=lambda it: it.start_ms)
    return items


# ----------------------------------------------------------------------
# Public entrypoint
# ----------------------------------------------------------------------


def signals_from_mmif(
    mmif_path: Path,
    video_id: Optional[str] = None,
    description_bullets: Optional[list[str]] = None,
) -> VideoSignals:
    """Build a VideoSignals bundle from a pipeline-output MMIF.

    Args:
        mmif_path: pipeline output (typically the merged signals MMIF).
        video_id: optional override; defaults to mmif_path.stem.
        description_bullets: optional parsed FuzzyMemoriesTV description bullets,
            required for M4-flat / M4-rec recipes.

    Returns:
        VideoSignals populated from whichever signal types the MMIF contains.
    """
    with mmif_path.open() as f:
        doc = json.load(f)

    duration_ms = _video_duration_ms(doc)

    asr: list[TimedItem] = []
    swt_timeframes: list[TimedItem] = []
    chyron_ocr: list[TimedItem] = []
    visual_captions: list[TimedItem] = []

    for view in doc.get("views", []):
        if _is_view_from_app(view, "parakeet"):
            asr.extend(_extract_parakeet_asr(view, doc))
        elif _is_view_from_app(view, "transnet"):
            swt_timeframes.extend(_extract_transnet_shots(view))
        elif _is_view_from_app(view, "swt-detection") or _is_view_from_app(view, "swt_detection"):
            swt_timeframes.extend(_extract_swt_timeframes(view))
        elif _is_view_from_app(view, "qwen") and "vl" in str(view.get("metadata", {}).get("app", "")).lower():
            # Qwen VL captioner outputs vary; for now treat all timed annotations
            # with a 'text' property as visual captions.
            unit = _resolve_time_unit(view)
            for ann in view.get("annotations", []):
                props = ann.get("properties", {})
                text = props.get("text")
                start = props.get("start")
                end = props.get("end")
                if text and start is not None and end is not None:
                    visual_captions.append(
                        TimedItem(
                            start_ms=_to_ms(start, unit),
                            end_ms=_to_ms(end, unit),
                            text=str(text).strip(),
                        )
                    )

    return VideoSignals(
        video_id=video_id or mmif_path.stem,
        duration_ms=duration_ms,
        asr=asr,
        chyron_ocr=chyron_ocr,
        visual_captions=visual_captions,
        swt_timeframes=swt_timeframes,
        description_bullets=description_bullets,
    )
