"""
LLM Chapterer CLAMS app.

Wraps the chaptering recipes (M0, M3, M4-flat, M4-rec) from the ChicagoTV+
thesis work as a single CLAMS app. The recipe is selected at run time via the
``recipe`` parameter. The app reads a video document and any upstream
Parakeet ASR / TransNet shot views from the input MMIF, optionally pulls a
parsed uploader description (from a TextDocument in the MMIF or a sibling
file), runs the selected recipe, and writes one TimeFrame per predicted
chapter into a fresh view.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import dspy
from clams import ClamsApp, Restifier
from mmif import AnnotationTypes, DocumentTypes, Mmif, View

from parsers.description_parser import candidate_with_type_prefix, parse_description
from parsers.signals_mmif import (
    _extract_parakeet_asr,
    _extract_swt_timeframes,
    _extract_transnet_shots,
    _is_view_from_app,
    _video_duration_ms,
)
from recipes.m0_uniform import M0Uniform
from recipes.m3_sliding_window import M3SlidingWindow
from recipes.m4_flat import M4FlatRecipe
from recipes.m4_rec import M4RecRecipe
from recipes.shared import TimedItem, VideoSignals


APP_VERSION = "v0.2"
APP_URI_BY_RECIPE = {
    "m0": f"chaptering-llm-chapterer/{APP_VERSION}#recipe=m0",
    "m3": f"chaptering-llm-chapterer/{APP_VERSION}#recipe=m3",
    "m4-flat": f"chaptering-llm-chapterer/{APP_VERSION}#recipe=m4-flat",
    "m4-rec": f"chaptering-llm-chapterer/{APP_VERSION}#recipe=m4-rec",
}


class LlmChapterer(ClamsApp):
    """Recipe-dispatching chaptering app."""

    def __init__(self) -> None:
        super().__init__()
        self.logger = logging.getLogger(__name__)

    def _appmetadata(self):
        # metadata.py is the source of truth; CLAMS calls it directly.
        pass

    # ----- MMIF -> VideoSignals adapter -----

    def _build_video_signals(
        self,
        mmif: Mmif,
        description_bullets: Optional[list[str]],
        video_id: str,
    ) -> VideoSignals:
        """Walk the input MMIF to assemble a VideoSignals bundle.

        Reuses the parsing helpers from `parsers/signals_mmif.py` but operates
        on an in-memory MMIF object rather than re-reading from disk.
        """
        # Convert the live MMIF to a plain dict for the helpers.
        doc = json.loads(mmif.serialize())

        duration_ms = _video_duration_ms(doc)

        asr: list[TimedItem] = []
        swt_tfs: list[TimedItem] = []
        chyron_ocr: list[TimedItem] = []
        visual_captions: list[TimedItem] = []

        for view in doc.get("views", []):
            if _is_view_from_app(view, "parakeet"):
                asr.extend(_extract_parakeet_asr(view, doc))
            elif _is_view_from_app(view, "transnet"):
                swt_tfs.extend(_extract_transnet_shots(view))
            elif _is_view_from_app(view, "swt-detection") or _is_view_from_app(view, "swt_detection"):
                swt_tfs.extend(_extract_swt_timeframes(view))

        return VideoSignals(
            video_id=video_id,
            duration_ms=duration_ms,
            asr=asr,
            chyron_ocr=chyron_ocr,
            visual_captions=visual_captions,
            swt_timeframes=swt_tfs,
            description_bullets=description_bullets,
        )

    # ----- description loading -----

    def _load_description_text(self, mmif: Mmif, fallback_path: str) -> Optional[str]:
        """Find description text in the input MMIF or a fallback file path.

        Search order:
          1. The first TextDocument in the MMIF whose `mime` starts with `text/`
             (skipping ASR transcript documents).
          2. The fallback file path if non-empty and exists.
        """
        for doc in mmif.documents:
            if "TextDocument" not in str(doc.at_type):
                continue
            mime = (getattr(doc.properties, "mime", None) or "")
            if mime and not mime.startswith("text"):
                continue
            # Skip ASR-derived transcripts: they're typically much shorter
            # per-line and produced by the Parakeet wrapper.
            role = str(doc.properties.get("role", "") or "").lower()
            if role and role not in {"description", "uploader", "metadata"}:
                continue
            text = getattr(doc, "text_value", None)
            if text:
                return text

        if fallback_path:
            path = Path(fallback_path)
            if path.exists():
                return path.read_text()

        return None

    # ----- LM configuration -----

    def _configure_lm(self, params: dict[str, Any]) -> None:
        lm = dspy.LM(
            f"openai/{params['lmModel']}",
            api_base=params["lmBaseUrl"],
            api_key=params.get("lmApiKey", "EMPTY"),
            max_tokens=int(params["lmMaxTokens"]),
            temperature=0.0,
            timeout=float(params["lmTimeoutS"]),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        dspy.configure(lm=lm)

    # ----- recipe dispatch -----

    def _build_recipe(self, recipe_name: str, params: dict[str, Any]):
        if recipe_name == "m0":
            return M0Uniform(n_chapters=int(params["nChapters"]))
        if recipe_name == "m3":
            return M3SlidingWindow(
                window_size_ms=int(params["windowSizeMs"]),
                step_ms=int(params["stepMs"]),
                deduplication_window_ms=int(params["deduplicationWindowMs"]),
            )
        if recipe_name == "m4-flat":
            return M4FlatRecipe()
        if recipe_name == "m4-rec":
            return M4RecRecipe(
                max_calls_per_video=int(params["maxCallsPerVideo"]),
                snippet_size_ms=int(params["snippetSizeMs"]),
                snippet_overlap_ms=int(params["snippetOverlapMs"]),
            )
        raise ValueError(f"unsupported recipe: {recipe_name}")

    def _video_basename(self, mmif: Mmif) -> str:
        for doc in mmif.documents:
            if "VideoDocument" not in str(doc.at_type):
                continue
            # MMIF DocumentProperties exposes location via a dedicated attribute,
            # NOT the generic .get() API (which only sees additional properties).
            location = getattr(doc, "location", None) or ""
            if location:
                parsed = urllib.parse.urlparse(location)
                return Path(parsed.path or location).stem
        return "video"

    # ----- main entry point -----

    def _resolve_params(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """Merge runtime parameters with metadata defaults.

        Modern clams-python passes parameters directly to ``_annotate``; this
        helper only fills in any defaults the caller didn't supply, so the
        recipe code can rely on every parameter being present.
        """
        defaults: dict[str, Any] = {}
        for param in self.metadata.parameters:
            if param.default is not None:
                defaults[param.name] = param.default
        defaults.update({k: v for k, v in parameters.items() if v is not None})
        return defaults

    def _annotate(self, mmif: Mmif, **parameters) -> Mmif:
        params = self._resolve_params(parameters)
        recipe_name = params["recipe"]
        self.logger.info(f"chaptering recipe={recipe_name}")

        video_id = self._video_basename(mmif)

        # Description bullets for description-conditioned recipes. Pass an
        # empty list (rather than None) when no description is available so
        # M4-flat / M4-rec short-circuit cleanly with an empty chapter list
        # instead of raising.
        description_bullets: Optional[list[str]] = None
        description_warnings: list[str] = []
        if recipe_name in {"m4-flat", "m4-rec"}:
            description_bullets = []
            text = self._load_description_text(mmif, params.get("descriptionPath", ""))
            if not text:
                self.logger.warning(
                    "recipe %s requires description text; none found in MMIF or fallback path",
                    recipe_name,
                )
                description_warnings.append("no description text available")
            else:
                parsed = parse_description(text)
                if params.get("prefixBulletTypes"):
                    description_bullets = [
                        candidate_with_type_prefix(c) for c in parsed.chapter_candidates
                    ]
                else:
                    description_bullets = [c.text for c in parsed.chapter_candidates]
                description_warnings.extend(parsed.parse_warnings)

        signals = self._build_video_signals(mmif, description_bullets, video_id)

        # Configure the LM (only needed for LLM-based recipes)
        if recipe_name in {"m3", "m4-flat", "m4-rec"}:
            self._configure_lm(params)

        recipe = self._build_recipe(recipe_name, params)

        self.logger.info(
            f"running {recipe_name} on {video_id}: duration={signals.duration_ms}ms "
            f"asr={len(signals.asr)} shots={len(signals.swt_timeframes)} "
            f"description_bullets={len(description_bullets) if description_bullets else 0}"
        )

        chapters = recipe(signals)
        self.logger.info(f"{recipe_name} produced {len(chapters)} chapters")

        # Build the output view. sign_view() expects parameters as lists of
        # strings (one entry per multivalued slot, JSON-serializable scalars
        # inside). Wrap and stringify so direct test invocations and REST/CLI
        # paths both work.
        signing_conf = {
            k: [str(item) for item in (v if isinstance(v, list) else [v])]
            for k, v in parameters.items()
        }
        view: View = mmif.new_view()
        self.sign_view(view, signing_conf)
        view.new_contain(
            AnnotationTypes.TimeFrame,
            timeUnit="ms",
            labelset=["chapter"],
        )

        for i, chapter in enumerate(chapters):
            tf = view.new_annotation(AnnotationTypes.TimeFrame)
            tf.add_property("start", int(chapter.start))
            tf.add_property("end", int(chapter.end))
            tf.add_property("label", "chapter")
            tf.add_property("text", chapter.title)
            tf.add_property("chapterIndex", i)

        # Stash provenance for downstream debugging via add_app_configuration
        # (the supported way to attach arbitrary key-value pairs to a view).
        view.metadata.add_app_configuration("predictedChapterCount", len(chapters))
        if description_bullets is not None:
            view.metadata.add_app_configuration(
                "descriptionBulletCount", len(description_bullets)
            )
        if description_warnings:
            view.metadata.add_app_configuration(
                "descriptionWarnings", "; ".join(description_warnings)
            )

        return mmif


def get_app() -> LlmChapterer:
    return LlmChapterer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()

    app = get_app()
    http_app = Restifier(app, port=args.port)

    if args.production:
        http_app.serve_production()
    else:
        http_app.run()
