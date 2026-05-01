"""Write a list of predicted Chapter objects to an MMIF file.

The output schema mirrors the cas-2024 gold MMIFs: each chapter is a TimeFrame
annotation with `start`, `end`, `text` properties in millisecond units, in a
single view tagged with the recipe's app URI.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Sequence

from eval.grace import Chapter


MMIF_VERSION = "http://mmif.clams.ai/1.0.5"
TIMEFRAME_TYPE = "http://mmif.clams.ai/vocabulary/TimeFrame/v5"
VIDEO_DOCUMENT_TYPE = "http://mmif.clams.ai/vocabulary/VideoDocument/v1"


def write_chapters_mmif(
    chapters: Sequence[Chapter],
    output_path: Path,
    video_location: str,
    app_uri: str,
    parameters: dict | None = None,
) -> None:
    """Write a fresh MMIF file with the predicted chapters as a single view.

    Args:
        chapters: predicted chapter list (start/end in ms).
        output_path: target path. Parent dirs are created if needed.
        video_location: file:// URI for the source video.
        app_uri: identifier for the recipe that produced these chapters
            (becomes the view's `metadata.app` field).
        parameters: optional dict of recipe parameters for provenance.
    """
    parameters = parameters or {}
    payload = {
        "metadata": {"mmif": MMIF_VERSION},
        "documents": [
            {
                "@type": VIDEO_DOCUMENT_TYPE,
                "properties": {
                    "id": "d1",
                    "mime": "video",
                    "location": video_location,
                },
            }
        ],
        "views": [
            {
                "id": "v_0",
                "metadata": {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "app": app_uri,
                    "parameters": parameters,
                    "contains": {
                        TIMEFRAME_TYPE: {"timeUnit": "ms"},
                    },
                },
                "annotations": [
                    {
                        "@type": TIMEFRAME_TYPE,
                        "properties": {
                            "id": f"tf_{i + 1}",
                            "start": int(c.start),
                            "end": int(c.end),
                            "text": c.title,
                        },
                    }
                    for i, c in enumerate(chapters)
                ],
            }
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
