"""
Parse FuzzyMemoriesTV YouTube description text into structured chapter-candidate data.

Descriptions follow a strict template observed across hundreds of MCCTv uploads:

    [Framing paragraph(s) about show, anchor, network, voiceover talent]

    Includes:

    [Item 1: structural element, e.g., "Station ID / promo for X"]

    [Item 2: e.g., "Show open, with [content]"]

    Commercials for:
    [Brand 1]
    [Brand 2]

    [Item 3: e.g., "Segment 2 begins with..."]

    Commercials for:
    ...

    [Sign-off line]

    This aired on local [city] TV on [day], [date] [year] during the [time] timeframe.

    [Optional donor attribution: "This footage was donated to..."]

    About The Museum of Classic Chicago Television:
    [boilerplate footer, always strippable]

This parser extracts the framing, the ordered chapter-candidate list (each commercial
becomes its own candidate per the cas-2024 gold convention), and the broadcast metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# Section markers — lines that introduce a sub-list of items
COMMERCIAL_HEADER = re.compile(r"^\s*Commercials?\s+for\s*:?\s*$", re.IGNORECASE)
INCLUDES_HEADER = re.compile(r"^\s*Includes\s*:\s*$", re.IGNORECASE)

# Footer boilerplate marker — strip everything from this line onward
FOOTER_HEADER = re.compile(
    r"^\s*About\s+The\s+Museum\s+of\s+Classic\s+Chicago\s+Television\s*:?",
    re.IGNORECASE,
)

# Broadcast metadata line
AIRED_LINE = re.compile(
    r"^This\s+aired\s+on\s+(?:local\s+)?(?P<city>[^.]*?)\s+TV"
    r"(?:\s+\([^)]*\))?"
    r"(?:\s+on\s+(?P<date>[^.]+?))?"
    r"(?:\s+during\s+the\s+(?P<time>[^.]+?))?"
    r"\s*\.",
    re.IGNORECASE,
)

# Donor attribution line
DONOR_LINE = re.compile(
    r"^This\s+footage\s+was\s+donated\s+to[^.]+\.",
    re.IGNORECASE,
)

# Bulleted item prefix
BULLET_PREFIX = re.compile(r"^\s*[-•*]\s+")

# Heuristics for tagging chapter-candidate types
TYPE_PATTERNS = [
    ("station_id", re.compile(r"\bstation\s+id\b", re.IGNORECASE)),
    ("promo", re.compile(r"\bpromo\s+for\b", re.IGNORECASE)),
    ("sponsor_billboard", re.compile(r"\bsponsor\s+billboard\b", re.IGNORECASE)),
    ("sign_off", re.compile(r"\bsign[-\s]?off\b", re.IGNORECASE)),
    ("opening_titles", re.compile(r"\bopening\s+titles\b", re.IGNORECASE)),
    ("ending_titles", re.compile(r"\bending\s+(?:titles|credits)\b", re.IGNORECASE)),
    ("show_open", re.compile(r"\bshow\s+open(?:ing)?\b", re.IGNORECASE)),
    ("recap", re.compile(r"\brecaps?\b.*\bstor", re.IGNORECASE)),
]


@dataclass
class ChapterCandidate:
    """One unit of broadcast content named in the description."""

    text: str
    type: str  # e.g., 'content', 'commercial', 'station_id', 'promo', 'sponsor_billboard'
    order: int  # zero-indexed position in the chapter-candidate list
    parent_block: Optional[str] = None  # name of the section header that introduced this item


def candidate_with_type_prefix(c: ChapterCandidate) -> str:
    """Render the candidate text with the type-implied prefix when missing.

    Items inside a "Commercials for:" sub-block are stored as bare brand names
    (the prefix is implicit in the parent header). cas-2024 gold annotations
    write each commercial as "Commercial: <brand>". Prepending the prefix
    closes the gap so parsed bullets read like gold segment titles, which
    matters when the bullets are passed to the M4-flat / M4-rec recipes.
    """
    text = c.text.strip()
    if c.type == "commercial" and not text.lower().startswith("commercial"):
        return f"Commercial: {text}"
    return text


@dataclass
class BroadcastMetadata:
    """Structured broadcast metadata extracted from the description."""

    aired_date_text: Optional[str] = None  # raw text e.g., "Friday, March 31st 1978"
    aired_time_range: Optional[str] = None  # e.g., "9:30am to 10:10am timeframe"
    city: Optional[str] = None  # e.g., "Chicago"
    donor_attribution: Optional[str] = None  # full donor sentence


@dataclass
class ParsedDescription:
    """Full parse output."""

    framing: str  # opening paragraph(s) before the Includes: marker
    chapter_candidates: list[ChapterCandidate]
    broadcast_metadata: BroadcastMetadata
    raw_includes_section: str  # content between "Includes:" and metadata/footer, for debugging
    parse_warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# Parser implementation
# ----------------------------------------------------------------------


def _classify_candidate_type(text: str, parent_block: Optional[str]) -> str:
    """Heuristically tag a chapter candidate by content."""
    if parent_block and COMMERCIAL_HEADER.match(parent_block):
        return "commercial"

    for tag, pattern in TYPE_PATTERNS:
        if pattern.search(text):
            return tag

    return "content"


def _strip_footer(text: str) -> str:
    """Strip the standard MCCTv boilerplate footer if present."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if FOOTER_HEADER.match(line):
            return "\n".join(lines[:i]).rstrip()
    return text.rstrip()


def _extract_metadata_and_strip(text: str) -> tuple[BroadcastMetadata, str]:
    """Extract aired-line and donor-line metadata, removing them from the body."""
    metadata = BroadcastMetadata()
    remaining_lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()

        if not stripped:
            remaining_lines.append(line)
            continue

        aired_match = AIRED_LINE.match(stripped)
        if aired_match:
            metadata.city = (aired_match.group("city") or "").strip() or None
            metadata.aired_date_text = (aired_match.group("date") or "").strip() or None
            metadata.aired_time_range = (aired_match.group("time") or "").strip() or None
            continue

        if DONOR_LINE.match(stripped):
            metadata.donor_attribution = stripped
            continue

        remaining_lines.append(line)

    return metadata, "\n".join(remaining_lines).rstrip()


def _split_framing_and_includes(text: str) -> tuple[str, str, list[str]]:
    """
    Split the body into (framing_paragraph, includes_section_text, warnings).

    The "Includes:" marker is the canonical split. If missing, the whole body
    is treated as the includes section and a warning is emitted (rare; usually
    indicates a degenerate or non-standard description).
    """
    warnings: list[str] = []
    lines = text.splitlines()

    for i, line in enumerate(lines):
        if INCLUDES_HEADER.match(line):
            framing = "\n".join(lines[:i]).strip()
            includes = "\n".join(lines[i + 1 :]).strip()
            return framing, includes, warnings

    warnings.append("no 'Includes:' marker found; treating entire body as includes section")
    return "", text.strip(), warnings


def _parse_includes_section(includes_text: str) -> tuple[list[ChapterCandidate], list[str]]:
    """
    Walk the includes section line by line, accumulating chapter candidates.

    A "Commercials for:" header opens a block. After the header, any leading
    blank lines are skipped (some uploaders separate the header from entries
    with a blank). Subsequent non-empty lines are consumed as commercial
    candidates until a blank line appears (closing the block) or another
    section header appears.

    Each commercial in a sub-block becomes its own candidate (per the cas-2024
    gold convention). Bulleted items are individual candidates. Non-bulleted,
    non-commercial content lines are structural broadcast units (segment intros,
    sign-offs, etc.).
    """
    warnings: list[str] = []
    candidates: list[ChapterCandidate] = []
    order = 0

    lines = includes_text.splitlines()
    n = len(lines)

    i = 0
    while i < n:
        stripped = lines[i].strip()

        if not stripped:
            i += 1
            continue

        # Open a Commercials block.
        if COMMERCIAL_HEADER.match(stripped):
            block_header = stripped
            i += 1

            # Skip any blank lines immediately after the header.
            while i < n and not lines[i].strip():
                i += 1

            # Consume non-empty lines as commercials until a blank line or new header.
            consumed_any = False
            while i < n:
                inner = lines[i].strip()
                if not inner:
                    # Blank after at least one entry closes the block.
                    if consumed_any:
                        i += 1
                        break
                    # Defensive: if no entries seen yet, advance and continue scanning.
                    i += 1
                    continue
                # Another known section header forces an early exit before consuming.
                if COMMERCIAL_HEADER.match(inner) or inner.endswith(":"):
                    break

                candidates.append(
                    ChapterCandidate(
                        text=inner,
                        type="commercial",
                        order=order,
                        parent_block=block_header,
                    )
                )
                order += 1
                consumed_any = True
                i += 1
            continue

        # Outside a Commercials block: emit as a top-level candidate.
        had_bullet = bool(BULLET_PREFIX.match(stripped))
        text = BULLET_PREFIX.sub("", stripped) if had_bullet else stripped

        candidates.append(
            ChapterCandidate(
                text=text,
                type=_classify_candidate_type(text, None),
                order=order,
                parent_block=None,
            )
        )
        order += 1
        i += 1

    return candidates, warnings


def parse_description(description: str) -> ParsedDescription:
    """
    Parse a FuzzyMemoriesTV YouTube description into structured chapter-candidate data.

    Args:
        description: raw description text (yt-dlp .description or .txt content,
            or the schema.org/VideoObject description field).

    Returns:
        ParsedDescription with framing, ordered chapter candidates, broadcast metadata,
        the raw includes section for debugging, and any parse warnings.
    """
    if not description or not description.strip():
        return ParsedDescription(
            framing="",
            chapter_candidates=[],
            broadcast_metadata=BroadcastMetadata(),
            raw_includes_section="",
            parse_warnings=["empty description"],
        )

    body = _strip_footer(description)
    metadata, body = _extract_metadata_and_strip(body)
    framing, includes_text, warnings = _split_framing_and_includes(body)
    candidates, candidate_warnings = _parse_includes_section(includes_text)
    warnings.extend(candidate_warnings)

    return ParsedDescription(
        framing=framing,
        chapter_candidates=candidates,
        broadcast_metadata=metadata,
        raw_includes_section=includes_text,
        parse_warnings=warnings,
    )
