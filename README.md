# LLM Chapterer

CLAMS app that aligns an ordered list of named broadcast segments (typically parsed from the uploader's description) to time ranges in an input video. Wraps the chaptering recipes from the ChicagoTV+ thesis work as a single deployable app, with the active recipe selected via the `recipe` runtime parameter.

## Description

The app expects an input MMIF that already contains:

- a `VideoDocument` (required)
- typically a Parakeet ASR view (sentence + token + timeframe + alignment annotations)
- optionally a TransNet shot view (shot-boundary timeframes)
- optionally a `TextDocument` carrying the uploader description

It loads any signals it finds (ASR, shots, optional SWT scene labels), parses the description if present, runs the configured recipe, and writes one `TimeFrame` per predicted chapter into a fresh view. Each chapter has `start`, `end` (ms), and `text` (chapter title) properties. Recipe metadata and the resolved bullet count are stashed in the view metadata via `add_app_configuration`.

### Recipes

| Recipe | Needs description? | Notes |
|---|---|---|
| `m0` | no | Uniform-N floor baseline. No LM. |
| `m3` | no | Sliding-window LLM boundary classifier. Boundaries only, no titles. Mean Pk ~0.26 on cas-2024 gold (Qwen3.5-9B). |
| `m4-flat` (default) | yes | Single-shot description-conditioned alignment. Strongest on cas-2024 gold (Pk down to 0.028 on best videos). |
| `m4-rec` | yes | Recursive description-conditioned alignment for videos that overflow long-context. Per-bullet worker calls. |

## User instruction

General CLAMS-app usage: <https://apps.clams.ai/clamsapp>.

### System requirements

- Python 3.10+
- Linux/macOS, CPU sufficient. **No GPU is loaded inside this container** — the app talks to an external OpenAI-compatible chat-completion endpoint (e.g., a vLLM server). Model weights live in the LM endpoint, not in the app image.
- The LM endpoint must serve a model identified by the `lmModel` parameter (default `Qwen/Qwen3.5-9B`). For description-conditioned recipes the endpoint should advertise enough context window for the per-call payload (8K is fine for `m3` / `m4-rec`; `m4-flat` benefits from 32K+ on hour-long broadcasts).

### Description text input

The description text can come from one of two places, in priority order:

1. A `TextDocument` in the input MMIF (preferred). The app accepts any `TextDocument` whose `mime` starts with `text` and whose optional `role` is one of `description`, `uploader`, `metadata`, or unset.
2. A fallback `descriptionPath` runtime parameter pointing to a `.txt` / `.description` file on the container filesystem.

For `m4-flat` / `m4-rec` runs without any description text, the app records a warning in the output view and emits zero chapters rather than crashing.

### Configurable runtime parameters

See `metadata.py` for the authoritative list. Highlights:

| Parameter | Default | Purpose |
|---|---|---|
| `recipe` | `m4-flat` | Which recipe to dispatch. |
| `lmBaseUrl` | `http://localhost:8888/v1` | OpenAI-compatible chat endpoint. |
| `lmModel` | `Qwen/Qwen3.5-9B` | Model identifier the endpoint serves. |
| `lmTimeoutS` | 120.0 | Per-call timeout in seconds. |
| `lmMaxTokens` | 2048 | Max output tokens. Bump to 8192+ for `m4-flat` on long videos. |
| `descriptionPath` | `""` | Optional fallback file path for the description text. |
| `prefixBulletTypes` | false | Prepend `Commercial: ` etc. to bare brand names from the parsed description. |
| `windowSizeMs`, `stepMs`, `deduplicationWindowMs` | 120k / 60k / 15k | `m3` sliding-window parameters. |
| `maxCallsPerVideo`, `snippetSizeMs`, `snippetOverlapMs` | 80 / 300k / 30k | `m4-rec` controller parameters. |
| `nChapters` | 10 | `m0` uniform-baseline chapter count. |

### Building and running

Standard CLAMS pattern. Build:

```bash
podman build -t app-llm-chapterer:local .
```

Run as an HTTP server (development):

```bash
python3 app.py --port 5000
```

Or production:

```bash
python3 app.py --production
```

Annotate via REST:

```bash
curl -s -X POST http://localhost:5000/annotate \
  -H 'Content-Type: application/json' \
  --data-binary @input.mmif
```

CLI mode (one-shot, reads stdin/writes stdout):

```bash
python3 cli.py < input.mmif > output.mmif
```

### Tests

A focused smoke test suite covers the MMIF -> recipe -> MMIF round-trip without hitting an LM:

```bash
pytest test_app.py
```

The recipe internals (M0 / M3 / M4-flat / M4-rec) are covered by the chaptering package's own test suite.

## Provenance

Built on the chaptering recipes developed for the ChicagoTV+ thesis chapter (cas-2024 gold + FuzzyMemoriesTV silver). The vendored `parsers/`, `eval/`, `recipes/` modules in this repository are copied from the chaptering package; they're kept here for self-contained container builds. Source of truth: `~/clams/chaptering/`.
