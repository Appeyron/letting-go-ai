"""ChromaDB storage and retrieval utilities for Letting Go AI.

This module handles the local vector store only:
- creating OpenAI embeddings (batched)
- opening the persistent ChromaDB collection
- ingesting backend/data/knowledge_base.json (incremental, via content hash)
- retrieving relevant knowledge chunks

Recommendation generation belongs in a separate module (for example,
recommendations.py or rag.py).

knowledge_base.json is produced by backend/scripts/build_knowledge_base.py.
Required fields per chunk: id, title, content. Optional fields:

    passage          original book passage (embedded; content is shown)
    context_header   "Letting Go › Chapter 6: Fear › Guilt"
    context          1-2 sentence LLM context for the chunk
    emotional_states list, e.g. ["guilt", "fear"]  (or legacy emotional_state)
    life_areas       list, e.g. ["health"]          (or legacy life_area)
    source, chapter, chapter_number, section, pdf_pages, topic, chunk_type,
    content_type

Chroma metadata cannot hold lists, so list tags are stored as boolean flags
(state_fear=True, area_health=True) plus a comma-separated display string.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from openai import OpenAI


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Assumes this file is located at backend/services/chroma_db.py.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

CHROMA_PATH = Path(
    os.getenv(
        "RAG_CHROMA_PATH",
        str(PROJECT_ROOT / "backend" / "data" / "chroma_db"),
    )
)
KNOWLEDGE_PATH = Path(
    os.getenv(
        "RAG_KNOWLEDGE_PATH",
        str(PROJECT_ROOT / "backend" / "data" / "knowledge_base.json"),
    )
)
COLLECTION_NAME = os.getenv("RAG_CHROMA_COLLECTION", "letting_go_knowledge")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_TOP_K = max(1, int(os.getenv("RAG_TOP_K", "4")))
# Score bonus for chunks explicitly tagged with the user's emotional state.
STATE_BOOST = float(os.getenv("RAG_STATE_BOOST", "0.08"))
EMBED_BATCH_SIZE = 100

_openai: OpenAI | None = None


# ---------------------------------------------------------------------------
# OpenAI and ChromaDB clients
# ---------------------------------------------------------------------------

def _openai_client() -> OpenAI:
    """Return a cached OpenAI client or raise a clear configuration error."""
    global _openai
    if _openai is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is missing. Add it to the project's .env file."
            )
        _openai = OpenAI(api_key=api_key)
    return _openai


def get_chroma_client() -> chromadb.PersistentClient:
    """Open the persistent local ChromaDB database."""
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def get_collection():
    """Get or create the collection using cosine distance."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def create_embeddings(texts: list[str]) -> tuple[list[list[float]], int]:
    """Return (embedding vectors, total token count) for non-empty strings.

    Texts are sent in batches of EMBED_BATCH_SIZE per API call.
    """
    clean = [(t or "").strip() for t in texts]
    if any(not t for t in clean):
        raise ValueError("Cannot create an embedding from empty text.")

    vectors: list[list[float]] = []
    tokens = 0
    for start in range(0, len(clean), EMBED_BATCH_SIZE):
        batch = clean[start:start + EMBED_BATCH_SIZE]
        response = _openai_client().embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
            encoding_format="float",
        )
        for item in sorted(response.data, key=lambda d: d.index):
            vectors.append(list(item.embedding))
        usage = getattr(response, "usage", None)
        tokens += int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
    return vectors, tokens


def create_embedding(text: str) -> tuple[list[float], int]:
    """Return (embedding vector, token count) for a non-empty string."""
    vectors, tokens = create_embeddings([text])
    return vectors[0], tokens


# ---------------------------------------------------------------------------
# Chunk preparation
# ---------------------------------------------------------------------------

def _tag_key(value: str) -> str:
    """'Apathy and Grief' -> 'apathy_and_grief' (safe for metadata keys)."""
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_") or "all"


def _tag_list(chunk: dict[str, Any], plural: str, singular: str) -> list[str]:
    """Read list tags, falling back to the legacy single-string field."""
    raw = chunk.get(plural)
    if isinstance(raw, str):
        raw = [raw]
    if not raw:
        raw = [chunk.get(singular) or "all"]
    tags = [_tag_key(v) for v in raw if str(v).strip()]
    tags = list(dict.fromkeys(tags))  # dedupe, keep order
    if len(tags) > 1 and "all" in tags:
        tags.remove("all")
    return tags or ["all"]


def _embedding_text(chunk: dict[str, Any]) -> str:
    """Text that is embedded: context header + LLM context + original passage.

    The header and context make a chunk understandable on its own
    (contextual retrieval). Legacy chunks fall back to title + content.
    """
    passage = str(chunk.get("passage") or "").strip()
    if not passage:
        return f"{chunk['title']}\n{chunk['content']}"
    header = str(chunk.get("context_header") or chunk["title"]).strip()
    context = str(chunk.get("context") or "").strip()
    intro = "\n".join(p for p in (header, context) if p)
    return f"{intro}\n\n{passage}"


def _safe_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert chunk fields to scalar metadata accepted by ChromaDB."""
    states = _tag_list(chunk, "emotional_states", "emotional_state")
    areas = _tag_list(chunk, "life_areas", "life_area")

    metadata: dict[str, str | int | float | bool] = {
        "title": str(chunk.get("title") or chunk["id"]),
        "source": str(chunk.get("source") or "Unspecified source"),
        "topic": str(chunk.get("topic") or "general"),
        "chunk_type": str(chunk.get("chunk_type") or "concept"),
        "content_type": str(chunk.get("content_type") or "summary"),
        # What the app shows / passes on (paraphrase if enriched).
        "display_content": str(chunk["content"]),
        "context": str(chunk.get("context") or ""),
        # Primary tag (backwards compatible) + full list for display.
        "emotional_state": states[0],
        "emotional_states": ",".join(states),
        "life_area": areas[0],
        "life_areas": ",".join(areas),
        "embedding_model": EMBEDDING_MODEL,
    }
    for state in states:
        metadata[f"state_{state}"] = True
    for area in areas:
        metadata[f"area_{area}"] = True

    # Chroma metadata cannot contain None, lists, or dictionaries.
    for key in ("chapter", "section", "pdf_pages"):
        value = chunk.get(key)
        if value is not None:
            metadata[key] = str(value)
    if isinstance(chunk.get("chapter_number"), int):
        metadata["chapter_number"] = chunk["chapter_number"]

    return metadata


def _content_hash(document: str, metadata: dict[str, Any]) -> str:
    payload = json.dumps([document, metadata], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Knowledge-base ingestion
# ---------------------------------------------------------------------------

def _load_chunks() -> list[dict[str, Any]]:
    if not KNOWLEDGE_PATH.exists():
        raise FileNotFoundError(f"Knowledge base not found: {KNOWLEDGE_PATH}")
    try:
        chunks = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Knowledge base is not valid JSON: {KNOWLEDGE_PATH}") from exc
    if not isinstance(chunks, list):
        raise ValueError("The knowledge base JSON must contain a list of chunks.")

    seen: set[str] = set()
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk at index {index} must be a JSON object.")
        missing = [k for k in ("id", "title", "content") if not chunk.get(k)]
        if missing:
            raise ValueError(
                f"Knowledge chunk at index {index} is missing required fields {missing}."
            )
        chunk_id = str(chunk["id"])
        if chunk_id in seen:
            raise ValueError(f"Duplicate knowledge chunk ID: {chunk_id}")
        seen.add(chunk_id)
    return chunks


def ingest_knowledge_base(force: bool = False, prune: bool = True) -> dict[str, Any]:
    """Embed and upsert chunks from knowledge_base.json into ChromaDB.

    A chunk is (re-)embedded when it is new or when its embedded text,
    metadata or the embedding model changed (content hash). force=True
    re-embeds everything. prune=True deletes chunks from the collection
    that no longer exist in knowledge_base.json.
    """
    chunks = _load_chunks()
    collection = get_collection()

    existing = collection.get(include=["metadatas"])
    existing_hashes: dict[str, str | None] = {
        existing_id: (metadata or {}).get("content_hash")
        for existing_id, metadata in zip(
            existing.get("ids", []), existing.get("metadatas", []) or []
        )
    }

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    skipped = 0

    for chunk in chunks:
        chunk_id = str(chunk["id"])
        document = _embedding_text(chunk)
        metadata = _safe_metadata(chunk)
        digest = _content_hash(document, metadata)
        if not force and existing_hashes.get(chunk_id) == digest:
            skipped += 1
            continue
        metadata["content_hash"] = digest
        ids.append(chunk_id)
        documents.append(document)
        metadatas.append(metadata)

    embedding_tokens = 0
    for start in range(0, len(ids), EMBED_BATCH_SIZE):
        end = start + EMBED_BATCH_SIZE
        vectors, tokens = create_embeddings(documents[start:end])
        embedding_tokens += tokens
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=vectors,
        )

    removed: list[str] = []
    if prune:
        source_ids = {str(c["id"]) for c in chunks}
        removed = [i for i in existing_hashes if i not in source_ids]
        if removed:
            collection.delete(ids=removed)

    return {
        "chunks_in_source": len(chunks),
        "chunks_embedded_or_updated": len(ids),
        "chunks_skipped": skipped,
        "chunks_removed": len(removed),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_tokens": embedding_tokens,
        "collection": COLLECTION_NAME,
        "chroma_path": str(CHROMA_PATH),
        "collection_count": collection.count(),
    }


# ---------------------------------------------------------------------------
# Semantic retrieval
# ---------------------------------------------------------------------------

def _area_filter(life_area: str) -> dict[str, Any] | None:
    area = _tag_key(life_area or "all")
    if area == "all":
        return None  # no restriction: every chunk is eligible
    return {"$or": [{"area_all": True}, {f"area_{area}": True}]}


def retrieve_context(
    query: str,
    life_area: str = "all",
    emotional_state: str | None = None,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve semantically relevant chunks from ChromaDB.

    life_area='all' searches everything; a specific area searches chunks
    tagged for that area plus general ('all') chunks. Chunks explicitly
    tagged with the requested emotional state get a STATE_BOOST bonus.
    Each result has `similarity` (raw cosine) and `score` (with boost).
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    query_vector, _query_tokens = create_embedding(clean_query)
    state = _tag_key(emotional_state) if emotional_state else ""
    limit = max(1, int(top_k or DEFAULT_TOP_K))

    # Fetch all candidates so the state boost is applied before selecting
    # top_k. Fine for a few hundred chunks; for much larger collections use
    # n_results=limit * 10 instead.
    query_args: dict[str, Any] = {
        "query_embeddings": [query_vector],
        "n_results": count,
        "include": ["documents", "metadatas", "distances"],
    }
    where = _area_filter(life_area)
    if where:
        query_args["where"] = where
    results = collection.query(**query_args)

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    ranked: list[tuple[float, dict[str, Any]]] = []
    for chunk_id, document, metadata, distance in zip(ids, docs, metas, distances):
        metadata = metadata or {}
        similarity = 1.0 - float(distance)
        boosted = bool(state and state != "all" and metadata.get(f"state_{state}"))
        score = similarity + (STATE_BOOST if boosted else 0.0)

        ranked.append((score, {
            "id": str(chunk_id),
            "title": str(metadata.get("title") or chunk_id),
            "source": str(metadata.get("source") or "Unspecified source"),
            "chapter": metadata.get("chapter"),
            "section": metadata.get("section"),
            "pdf_pages": metadata.get("pdf_pages"),
            "topic": str(metadata.get("topic") or "general"),
            "chunk_type": str(metadata.get("chunk_type") or "concept"),
            "life_area": str(metadata.get("life_area") or "all"),
            "life_areas": str(metadata.get("life_areas") or "all").split(","),
            "emotional_state": str(metadata.get("emotional_state") or "all"),
            "emotional_states": str(metadata.get("emotional_states") or "all").split(","),
            # Paraphrase/summary for display; passage text for LLM grounding.
            "content": str(metadata.get("display_content") or document or ""),
            "content_type": str(metadata.get("content_type") or "summary"),
            "embedded_text": str(document or ""),
            "similarity": round(similarity, 4),
            "score": round(score, 4),
            "state_boosted": boosted,
            "embedding_model": str(metadata.get("embedding_model") or EMBEDDING_MODEL),
        }))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in ranked[:limit]]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def get_knowledge_base_status() -> dict[str, Any]:
    """Return local knowledge-base and ChromaDB status without embedding."""
    collection = get_collection()
    return {
        "knowledge_path": str(KNOWLEDGE_PATH),
        "knowledge_file_exists": KNOWLEDGE_PATH.exists(),
        "chroma_path": str(CHROMA_PATH),
        "collection": COLLECTION_NAME,
        "collection_count": collection.count(),
        "embedding_model": EMBEDDING_MODEL,
    }


if __name__ == "__main__":
    print("Letting Go AI — ChromaDB")
    print(json.dumps(get_knowledge_base_status(), indent=2, ensure_ascii=False))
    print(
        "\nTo ingest/update the knowledge base, run:\n"
        "  python -c \"from backend.services.chroma_db import "
        "ingest_knowledge_base; print(ingest_knowledge_base())\""
    )