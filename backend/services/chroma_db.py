"""ChromaDB storage and retrieval utilities for Letting Go AI.

This module handles the local vector store only:
- creating OpenAI embeddings
- opening the persistent ChromaDB collection
- ingesting backend/data/knowledge_base.json
- retrieving relevant knowledge chunks

Recommendation generation belongs in a separate module (for example,
recommendations.py or rag.py).

Expected knowledge_base.json format:
[
  {
    "id": "unique-id",
    "title": "Chunk title",
    "content": "Paraphrased knowledge content",
    "source": "Book or other source",
    "life_area": "all",
    "emotional_state": "all"
  }
]
"""

from __future__ import annotations

import json
import os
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
COLLECTION_NAME = os.getenv(
    "RAG_CHROMA_COLLECTION",
    "letting_go_knowledge",
)
EMBEDDING_MODEL = os.getenv(
    "RAG_EMBEDDING_MODEL",
    "text-embedding-3-small",
)
DEFAULT_TOP_K = max(1, int(os.getenv("RAG_TOP_K", "4")))


# ---------------------------------------------------------------------------
# OpenAI and ChromaDB clients
# ---------------------------------------------------------------------------

def _openai_client() -> OpenAI:
    """Return an OpenAI client or raise a clear configuration error."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to the project's .env file."
        )
    return OpenAI(api_key=api_key)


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

def create_embedding(text: str) -> tuple[list[float], int]:
    """Return (embedding vector, token count) for a non-empty string."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Cannot create an embedding from empty text.")

    response = _openai_client().embeddings.create(
        model=EMBEDDING_MODEL,
        input=clean_text,
        encoding_format="float",
    )
    vector = response.data[0].embedding
    usage = getattr(response, "usage", None)
    tokens = getattr(usage, "total_tokens", 0) if usage else 0
    return list(vector), int(tokens or 0)


# ---------------------------------------------------------------------------
# Knowledge-base ingestion
# ---------------------------------------------------------------------------

def _safe_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert chunk metadata to scalar values accepted by ChromaDB."""
    metadata: dict[str, str | int | float | bool] = {
        "title": str(chunk.get("title") or chunk["id"]),
        "source": str(chunk.get("source") or "Unspecified source"),
        "life_area": str(chunk.get("life_area") or "all"),
        "emotional_state": str(chunk.get("emotional_state") or "all"),
        "topic": str(chunk.get("topic") or "general"),
        "embedding_model": EMBEDDING_MODEL,
    }

    # Chroma metadata cannot contain None, lists, or dictionaries.
    for key in ("chapter", "pdf_pages"):
        value = chunk.get(key)
        if value is not None:
            metadata[key] = str(value)

    return metadata


def ingest_knowledge_base(force: bool = False) -> dict[str, Any]:
    """Embed and upsert chunks from knowledge_base.json into ChromaDB.

    Existing IDs using the current embedding model are skipped unless
    force=True. Use force=True after editing existing chunk content.
    """
    if not KNOWLEDGE_PATH.exists():
        raise FileNotFoundError(f"Knowledge base not found: {KNOWLEDGE_PATH}")

    try:
        chunks = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Knowledge base is not valid JSON: {KNOWLEDGE_PATH}"
        ) from exc

    if not isinstance(chunks, list):
        raise ValueError("The knowledge base JSON must contain a list of chunks.")

    collection = get_collection()
    existing = collection.get(include=["metadatas"])
    existing_models: dict[str, str | None] = {}

    for existing_id, metadata in zip(
        existing.get("ids", []),
        existing.get("metadatas", []) or [],
    ):
        existing_models[existing_id] = (metadata or {}).get("embedding_model")

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int | float | bool]] = []
    embeddings: list[list[float]] = []
    embedding_tokens = 0
    skipped = 0

    seen_ids: set[str] = set()

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk at index {index} must be a JSON object.")

        missing = [
            key for key in ("id", "title", "content")
            if not chunk.get(key)
        ]
        if missing:
            raise ValueError(
                f"Knowledge chunk at index {index} is missing required "
                f"fields {missing}."
            )

        chunk_id = str(chunk["id"])
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate knowledge chunk ID: {chunk_id}")
        seen_ids.add(chunk_id)

        if (
            not force
            and chunk_id in existing_models
            and existing_models[chunk_id] == EMBEDDING_MODEL
        ):
            skipped += 1
            continue

        title = str(chunk["title"])
        content = str(chunk["content"])
        document = f"{title}\n{content}"
        vector, tokens = create_embedding(document)

        ids.append(chunk_id)
        documents.append(document)
        metadatas.append(_safe_metadata(chunk))
        embeddings.append(vector)
        embedding_tokens += tokens

    if ids:
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    return {
        "chunks_in_source": len(chunks),
        "chunks_embedded_or_updated": len(ids),
        "chunks_skipped": skipped,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_tokens": embedding_tokens,
        "collection": COLLECTION_NAME,
        "chroma_path": str(CHROMA_PATH),
        "collection_count": collection.count(),
    }


# ---------------------------------------------------------------------------
# Semantic retrieval
# ---------------------------------------------------------------------------

def retrieve_context(
    query: str,
    life_area: str = "all",
    emotional_state: str | None = None,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve semantically relevant chunks from ChromaDB.

    Chunks tagged with life_area='all' are eligible for every life area.
    A small ranking boost is applied to chunks tagged for the requested
    emotional state. Returned entries include source and similarity metadata.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    query_vector, _query_tokens = create_embedding(clean_query)
    selected_area = str(life_area or "all").strip()
    selected_state = str(emotional_state or "").strip().lower()
    limit = max(1, int(top_k or DEFAULT_TOP_K))

    # Fetch all current candidates so the state boost can be applied before
    # selecting top_k. For a small MVP knowledge base this is straightforward.
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=count,
        where={
            "$or": [
                {"life_area": "all"},
                {"life_area": selected_area},
            ]
        },
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    ranked: list[tuple[float, dict[str, Any]]] = []

    for chunk_id, document, metadata, distance in zip(
        ids, docs, metas, distances
    ):
        metadata = metadata or {}
        similarity = 1.0 - float(distance)
        chunk_state = str(metadata.get("emotional_state", "all"))
        score = similarity

        if selected_state and chunk_state.lower() in ("all", selected_state):
            score += 0.08

        title = str(metadata.get("title") or chunk_id)
        content = str(document or "")
        if content.startswith(title + "\n"):
            content = content[len(title) + 1:]

        ranked.append(
            (
                score,
                {
                    "id": str(chunk_id),
                    "title": title,
                    "source": str(
                        metadata.get("source") or "Unspecified source"
                    ),
                    "life_area": str(metadata.get("life_area") or "all"),
                    "emotional_state": chunk_state,
                    "topic": str(metadata.get("topic") or "general"),
                    "chapter": metadata.get("chapter"),
                    "pdf_pages": metadata.get("pdf_pages"),
                    "content": content,
                    "similarity": round(score, 4),
                    "embedding_model": str(
                        metadata.get("embedding_model") or EMBEDDING_MODEL
                    ),
                },
            )
        )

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
