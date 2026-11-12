"""Semantic-aware text chunking for the Letting Go AI ChromaDB knowledge base.

This module converts source documents into KnowledgeRecord objects compatible
with backend.services.chroma_schema. It preserves Markdown section boundaries,
uses token-aware chunk sizes, and adds sentence-level overlap.

Recommended tokenizer: tiktoken with cl100k_base, suitable for the configured
text-embedding-3-small embedding model.
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import tiktoken
except ImportError:  # pragma: no cover - fallback is covered by manual checks
    tiktoken = None

from backend.services.chroma_schema import KnowledgeMetadata, KnowledgeRecord


@dataclass(frozen=True)
class ChunkingConfig:
    """Controls chunk size and overlap, measured in embedding tokens."""

    max_tokens: int = 450
    overlap_tokens: int = 70
    min_tokens: int = 60

    def __post_init__(self) -> None:
        if self.max_tokens < 100:
            raise ValueError("max_tokens must be at least 100")
        if self.overlap_tokens < 0:
            raise ValueError("overlap_tokens cannot be negative")
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        if self.min_tokens < 0 or self.min_tokens >= self.max_tokens:
            raise ValueError("min_tokens must be >= 0 and smaller than max_tokens")


class TokenCounter:
    """Counts tokens with tiktoken; falls back to an approximate word counter."""

    def __init__(self) -> None:
        if tiktoken is not None:
            self.encoding = tiktoken.get_encoding("cl100k_base")
            self.exact = True
        else:
            self.encoding = None
            self.exact = False
            warnings.warn(
                "tiktoken is not installed; using an approximate word counter. "
                "Install it with `python -m pip install tiktoken` for reliable limits.",
                RuntimeWarning,
                stacklevel=2,
            )

    def count(self, text: str) -> int:
        if self.encoding is not None:
            return len(self.encoding.encode(text))
        # Approximation only. Token counts vary by language and punctuation.
        return max(1, len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))) if text else 0


def _normalise_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_markdown_sections(text: str, default_title: str = "") -> list[tuple[str, str]]:
    """Split at Markdown headings; return (heading, section body) pairs."""
    sections: list[tuple[str, str]] = []
    heading = default_title.strip()
    body_lines: list[str] = []

    def flush() -> None:
        nonlocal body_lines
        body = _normalise_whitespace("\n".join(body_lines))
        if body:
            sections.append((heading, body))
        body_lines = []

    for line in text.splitlines():
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            flush()
            heading = match.group(1).strip()
        else:
            body_lines.append(line)
    flush()
    if not sections and _normalise_whitespace(text):
        sections.append((default_title.strip(), _normalise_whitespace(text)))
    return sections


def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph at likely sentence endings without discarding text."""
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    # Conservative sentence boundary heuristic. It deliberately avoids complex
    # NLP dependencies and keeps punctuation attached to the preceding sentence.
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'“‘(\[]*[A-ZÄÖÜ0-9])", paragraph)
    return [part.strip() for part in parts if part.strip()]


def _split_oversized_sentence(sentence: str, counter: TokenCounter, max_tokens: int) -> list[str]:
    """Split a single oversized sentence at word boundaries (hard fallback)."""
    if counter.count(sentence) <= max_tokens:
        return [sentence]

    words = sentence.split()
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if current and counter.count(candidate) > max_tokens:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))

    # Extremely long single tokens (for example, URLs) are sliced as a last resort.
    final: list[str] = []
    for piece in pieces:
        if counter.count(piece) <= max_tokens:
            final.append(piece)
            continue
        chars: list[str] = []
        for char in piece:
            if chars and counter.count("".join(chars) + char) > max_tokens:
                final.append("".join(chars))
                chars = [char]
            else:
                chars.append(char)
        if chars:
            final.append("".join(chars))
    return final


def _sentence_units(section_body: str, counter: TokenCounter, max_tokens: int) -> list[str]:
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", section_body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for sentence in _split_sentences(paragraph):
            units.extend(_split_oversized_sentence(sentence, counter, max_tokens))
    return units


def _join_units(units: Iterable[str], heading: str = "") -> str:
    body = " ".join(unit.strip() for unit in units if unit.strip()).strip()
    if heading and body:
        return f"{heading.strip()}\n\n{body}"
    return body


def _tail_overlap(units: list[str], heading: str, config: ChunkingConfig, counter: TokenCounter) -> list[str]:
    if config.overlap_tokens == 0:
        return []
    result: list[str] = []
    for unit in reversed(units):
        candidate = [unit] + result
        # Count the overlap body separately so a long repeated heading does not
        # consume the entire overlap budget.
        if counter.count(" ".join(candidate)) > config.overlap_tokens:
            break
        result = candidate
    return result


def _chunk_section(
    section_body: str,
    heading: str,
    config: ChunkingConfig,
    counter: TokenCounter,
) -> list[str]:
    units = _sentence_units(section_body, counter, config.max_tokens)
    if not units:
        return []

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate = current + [unit]
        candidate_text = _join_units(candidate, heading)
        if current and counter.count(candidate_text) > config.max_tokens:
            chunks.append(_join_units(current, heading))
            current = _tail_overlap(current, heading, config, counter)
            # If prefix/overlap plus the next sentence still exceeds the limit,
            # drop the oldest overlap units until the next unit fits.
            while current and counter.count(_join_units(current + [unit], heading)) > config.max_tokens:
                current.pop(0)
            current.append(unit)
        else:
            current.append(unit)

    if current:
        final_text = _join_units(current, heading)
        # Avoid a very small trailing chunk by merging it into the previous one
        # when the combined text remains within max_tokens.
        if chunks and counter.count(final_text) < config.min_tokens:
            previous_body = chunks[-1]
            if heading and previous_body.startswith(heading + "\n\n"):
                previous_body = previous_body[len(heading) + 2:]
            if heading and final_text.startswith(heading + "\n\n"):
                final_body = final_text[len(heading) + 2:]
            else:
                final_body = final_text
            combined = _join_units([previous_body, final_body], heading)
            if counter.count(combined) <= config.max_tokens:
                chunks[-1] = combined
            else:
                chunks.append(final_text)
        else:
            chunks.append(final_text)
    return chunks


def _extract_sources(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        sources = payload
    elif isinstance(payload, dict) and isinstance(payload.get("documents"), list):
        sources = payload["documents"]
    elif isinstance(payload, dict):
        sources = [payload]
    else:
        raise ValueError("Input JSON must be an object, a list, or an object with a 'documents' list")

    if not all(isinstance(item, dict) for item in sources):
        raise ValueError("Every source item must be a JSON object")
    return sources


def chunk_source(
    source: dict[str, Any],
    *,
    config: ChunkingConfig | None = None,
    counter: TokenCounter | None = None,
) -> list[KnowledgeRecord]:
    """Convert one source object into validated Chroma-compatible chunks.

    Expected source shape (metadata may be top-level or nested):
      {"source_id": "...", "source_title": "...", "content": "..."}
    Nested `metadata` values override corresponding top-level values.
    """
    config = config or ChunkingConfig()
    counter = counter or TokenCounter()

    text = source.get("document") or source.get("content") or source.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Each source needs non-empty 'content', 'text', or 'document' text")

    supplied_metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
    metadata_fields = set(KnowledgeMetadata.model_fields.keys())
    metadata_input = {key: value for key, value in source.items() if key in metadata_fields}
    metadata_input.update({key: value for key, value in supplied_metadata.items() if key in metadata_fields})

    if not metadata_input.get("source_id"):
        raise ValueError("Each source needs a stable 'source_id' in its metadata or at top level")
    if not metadata_input.get("source_title"):
        raise ValueError("Each source needs a descriptive 'source_title' in its metadata or at top level")

    original_section_title = metadata_input.get("section_title", "")
    sections = _split_markdown_sections(_normalise_whitespace(text), original_section_title)

    pending: list[tuple[str, str]] = []
    for heading, body in sections:
        section_chunks = _chunk_section(body, heading, config, counter)
        pending.extend((chunk_text, heading) for chunk_text in section_chunks)

    if not pending:
        return []

    records: list[KnowledgeRecord] = []
    total = len(pending)
    for index, (chunk_text, heading) in enumerate(pending):
        chunk_metadata = dict(metadata_input)
        chunk_metadata["chunk_index"] = index
        chunk_metadata["chunk_count"] = total
        if heading:
            chunk_metadata["section_title"] = heading
        # Do not invent per-chunk page numbers or verification status. Source
        # provenance is copied exactly from the supplied source metadata.
        metadata = KnowledgeMetadata.model_validate(chunk_metadata)
        records.append(
            KnowledgeRecord(
                id=f"{metadata.source_id}__chunk_{index:04d}",
                document=chunk_text,
                metadata=metadata,
            )
        )
    return records


def chunk_sources(
    sources: list[dict[str, Any]],
    *,
    config: ChunkingConfig | None = None,
) -> list[KnowledgeRecord]:
    counter = TokenCounter()
    all_records: list[KnowledgeRecord] = []
    for source in sources:
        all_records.extend(chunk_source(source, config=config, counter=counter))
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Create semantic chunks for Letting Go AI")
    parser.add_argument("input", type=Path, help="Input JSON source file")
    parser.add_argument("output", type=Path, help="Output JSON file with Chroma records")
    parser.add_argument("--max-tokens", type=int, default=450)
    parser.add_argument("--overlap-tokens", type=int, default=70)
    parser.add_argument("--min-tokens", type=int, default=60)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    sources = _extract_sources(payload)
    config = ChunkingConfig(
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        min_tokens=args.min_tokens,
    )
    records = chunk_sources(sources, config=config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps([record.model_dump(mode="json") for record in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Sources processed: {len(sources)}")
    print(f"Chunks created: {len(records)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()