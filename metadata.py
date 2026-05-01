"""
App metadata for the LLM Chapterer CLAMS app.

DO NOT CHANGE the filename. The CLAMS SDK loads metadata via this module.

This app wraps the chaptering recipes from the ChicagoTV+ thesis work
(M0 uniform, M3 sliding-window, M4-flat description-conditioned single-shot,
M4-rec recursive description-conditioned). It consumes a MMIF document
containing a VideoDocument and (typically) a Parakeet ASR view + a TransNet
shot view, and produces a new view with chapter TimeFrame annotations.

For description-conditioned recipes (m4-flat, m4-rec) the app reads the
uploader description from a TextDocument in the input MMIF (preferred) or
falls back to a sibling .txt / .description file next to the video.
"""

from clams.app import ClamsApp
from clams.appmetadata import AppMetadata
from mmif import AnnotationTypes, DocumentTypes


def appmetadata() -> AppMetadata:
    metadata = AppMetadata(
        name="LLM Chapterer",
        description=(
            "Description-conditioned chapter alignment for archival broadcast "
            "video. Aligns an ordered list of named segments (parsed from the "
            "uploader description, or supplied as a TextDocument) to time "
            "ranges in the input video. Multiple recipe variants are available "
            "via the `recipe` parameter."
        ),
        app_license="Apache2.0",
        identifier="llm-chapterer",
        url="https://github.com/clamsproject/app-llm-chapterer",
        analyzer_version="dspy-3.x",
        analyzer_license="Apache2.0",
    )

    metadata.add_input(DocumentTypes.VideoDocument, required=True)
    metadata.add_input(
        AnnotationTypes.TimeFrame,
        required=False,
        description=(
            "Upstream TimeFrame annotations: Parakeet ASR sentence frames, "
            "TransNet shot boundaries, and (optionally) SWT scene labels."
        ),
    )
    metadata.add_input(
        AnnotationTypes.Sentence,
        required=False,
        description="Parakeet ASR Sentence annotations linked to TimeFrames via Alignment.",
    )
    metadata.add_input(
        DocumentTypes.TextDocument,
        required=False,
        description=(
            "Optional uploader description text. If present, the app parses it "
            "with the FuzzyMemoriesTV-style description parser to extract "
            "ordered chapter-candidate bullets used by the m4-flat / m4-rec recipes."
        ),
    )

    metadata.add_output(
        AnnotationTypes.TimeFrame,
        timeUnit="ms",
        description=(
            "One TimeFrame per predicted chapter. Properties: start, end (ms), "
            "and text (chapter title; matches the description bullet text for "
            "m4-flat / m4-rec, empty for m3 boundary-only output)."
        ),
    )

    metadata.add_parameter(
        name="recipe",
        type="string",
        choices=["m0", "m3", "m4-flat", "m4-rec"],
        default="m4-flat",
        description=(
            "Which chapter-detection recipe to run. m4-flat is the strongest "
            "on cas-2024 gold (mean Pk ~0.20 across 23 videos when bullets are "
            "available). m3 is the boundary-only sliding-window classifier "
            "that does not require a description. m0 is a uniform-N floor "
            "baseline. m4-rec is the recursive variant for very long videos."
        ),
    )

    metadata.add_parameter(
        name="lmBaseUrl",
        type="string",
        default="http://localhost:8888/v1",
        description="OpenAI-compatible chat-completion endpoint (e.g., a vLLM server).",
    )
    metadata.add_parameter(
        name="lmModel",
        type="string",
        default="Qwen/Qwen3.5-9B",
        description="Model identifier the LM endpoint serves.",
    )
    metadata.add_parameter(
        name="lmApiKey",
        type="string",
        default="EMPTY",
        description="API key for the LM endpoint (vLLM ignores; required by OpenAI-compatible clients).",
    )
    metadata.add_parameter(
        name="lmTimeoutS",
        type="number",
        default=120.0,
        description="Per-call timeout for LM requests in seconds.",
    )
    metadata.add_parameter(
        name="lmMaxTokens",
        type="integer",
        default=2048,
        description="Maximum tokens for LM responses. Bump higher for m4-flat on long videos.",
    )

    metadata.add_parameter(
        name="descriptionPath",
        type="string",
        default="",
        description=(
            "Optional path to a sibling .txt / .description file containing the "
            "uploader description. Used as a fallback when no TextDocument is "
            "present in the input MMIF. Empty string disables the fallback."
        ),
    )
    metadata.add_parameter(
        name="prefixBulletTypes",
        type="boolean",
        default=False,
        description=(
            "When parsing FuzzyMemoriesTV-style descriptions, prepend type-implied "
            "prefixes (e.g., 'Oil of Olay' inside a 'Commercials for:' block becomes "
            "'Commercial: Oil of Olay'). Reserved for future tuning experiments."
        ),
    )

    # m3-specific parameters
    metadata.add_parameter(
        name="windowSizeMs",
        type="integer",
        default=120000,
        description="m3: sliding-window size in ms.",
    )
    metadata.add_parameter(
        name="stepMs",
        type="integer",
        default=60000,
        description="m3: sliding-window step in ms (50% overlap with windowSizeMs by default).",
    )
    metadata.add_parameter(
        name="deduplicationWindowMs",
        type="integer",
        default=15000,
        description="m3: collapse adjacent boundary predictions within this window.",
    )

    # m4-rec-specific parameters
    metadata.add_parameter(
        name="maxCallsPerVideo",
        type="integer",
        default=80,
        description="m4-rec: hard cap on worker LM calls per video.",
    )
    metadata.add_parameter(
        name="snippetSizeMs",
        type="integer",
        default=300000,
        description="m4-rec: snippet window size for the worker LM.",
    )
    metadata.add_parameter(
        name="snippetOverlapMs",
        type="integer",
        default=30000,
        description="m4-rec: overlap between consecutive snippets.",
    )

    # m0-specific
    metadata.add_parameter(
        name="nChapters",
        type="integer",
        default=10,
        description="m0: number of equally-spaced chapters to emit.",
    )

    return metadata


if __name__ == "__main__":
    import sys

    md = appmetadata()
    for param in ClamsApp.universal_parameters:
        md.add_parameter(**param)
    sys.stdout.write(md.jsonify(pretty=True))
