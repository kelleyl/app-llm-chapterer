"""Smoke test for the integrated LlmChapterer CLAMS app.

These tests exercise the MMIF -> recipe -> MMIF round-trip without hitting
an actual LM endpoint. The M0 baseline is deterministic and needs no LM,
which makes it the cleanest happy-path check. M3/M4 paths are tested by
construction; their per-recipe correctness is covered by the chaptering
package's own test suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mmif import Mmif

from app import LlmChapterer


VIDEO_DOC_TYPE = "http://mmif.clams.ai/vocabulary/VideoDocument/v1"
TIMEFRAME_TYPE = "http://mmif.clams.ai/vocabulary/TimeFrame/v5"


def _minimal_mmif_with_video(duration_ms: int = 600_000) -> str:
    payload = {
        "metadata": {"mmif": "http://mmif.clams.ai/1.0"},
        "documents": [
            {
                "@type": VIDEO_DOC_TYPE,
                "properties": {
                    "id": "d1",
                    "mime": "video/mp4",
                    "location": "file:///tmp/test.mp4",
                    "durationMs": duration_ms,
                },
            }
        ],
        "views": [],
    }
    return json.dumps(payload)


def test_app_builds_with_metadata():
    """The app should construct cleanly and expose the standard ClamsApp surface."""
    app = LlmChapterer()
    assert hasattr(app, "_annotate")
    md = app.metadata
    # CLAMS auto-prefixes identifier with the apps.clams.ai URL; check the suffix.
    assert str(md.identifier).rstrip("/").endswith("llm-chapterer") or str(md.identifier).rstrip("/").endswith("llm-chapterer/unresolvable")
    param_names = {p.name for p in md.parameters}
    assert {"recipe", "lmBaseUrl", "lmModel", "windowSizeMs", "nChapters"}.issubset(param_names)


def test_m0_recipe_end_to_end():
    """M0 uniform requires no LM; the full annotate path should succeed."""
    app = LlmChapterer()
    mmif_in = Mmif(_minimal_mmif_with_video(duration_ms=600_000))

    mmif_out = app._annotate(mmif_in, recipe="m0", nChapters=5)

    out_doc = json.loads(mmif_out.serialize())
    new_views = [v for v in out_doc["views"] if any(
        "TimeFrame" in t for t in v.get("metadata", {}).get("contains", {})
    )]
    assert new_views, "expected a view containing TimeFrame annotations"
    chapters = [a for a in new_views[-1]["annotations"] if "TimeFrame" in a["@type"]]
    assert len(chapters) == 5
    assert chapters[0]["properties"]["start"] == 0
    assert chapters[0]["properties"]["chapterIndex"] == 0
    assert chapters[0]["properties"]["label"] == "chapter"


def test_m4_flat_requires_description():
    """M4-flat without a description in the MMIF or fallback path should still
    return a valid MMIF (with zero chapters), not crash."""
    app = LlmChapterer()
    mmif_in = Mmif(_minimal_mmif_with_video(duration_ms=600_000))

    # No description text and no fallback file. The recipe sees an empty
    # description_bullets list and returns []. The app must not crash.
    mmif_out = app._annotate(
        mmif_in,
        recipe="m4-flat",
        descriptionPath="",
        # The LM endpoint is unreachable in the test env but with empty bullets
        # the recipe short-circuits before any LM call.
    )
    out_doc = json.loads(mmif_out.serialize())
    new_views = [v for v in out_doc["views"] if any(
        "TimeFrame" in t for t in v.get("metadata", {}).get("contains", {})
    )]
    assert new_views, "expected a view to be created even with no chapters"
    chapters = [a for a in new_views[-1]["annotations"] if "TimeFrame" in a["@type"]]
    assert len(chapters) == 0


def test_load_description_from_fallback_path(tmp_path: Path):
    """When no TextDocument is in the MMIF, the descriptionPath fallback should be read."""
    desc_path = tmp_path / "uploader.txt"
    desc_path.write_text(
        "Framing paragraph.\n\nIncludes:\n\nIntro\nStory\nOutro\n"
    )

    app = LlmChapterer()
    mmif = Mmif(_minimal_mmif_with_video())
    text = app._load_description_text(mmif, str(desc_path))
    assert text is not None
    assert "Includes:" in text


def test_video_basename_resolution():
    payload = json.loads(_minimal_mmif_with_video())
    payload["documents"][0]["properties"]["location"] = (
        "file:///mnt/data/CBS_News_-_1975_-_A_Television_Album.webm"
    )
    mmif = Mmif(json.dumps(payload))
    app = LlmChapterer()
    assert app._video_basename(mmif) == "CBS_News_-_1975_-_A_Television_Album"
