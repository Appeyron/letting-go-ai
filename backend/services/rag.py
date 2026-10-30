"""ChromaDB-backed RAG utilities for Letting Go AI.

Stores knowledge chunks and their vectors in a persistent Chroma collection.
Embeddings are created with OpenAI text-embedding-3-small for both indexing
and query-time retrieval. The application's existing relational database is
not modified.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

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


def _client() -> OpenAI:
    """Return an OpenAI client or raise a clear configuration error."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to the project's .env file."
        )
    return OpenAI(api_key=api_key)


def create_embedding(text: str) -> tuple[list[float], int]:
    """Return (embedding vector, token count) for a non-empty string."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Cannot create an embedding from empty text.")

    response = _client().embeddings.create(
        model=EMBEDDING_MODEL,
        input=clean_text,
        encoding_format="float",
    )
    vector = response.data[0].embedding
    tokens = getattr(getattr(response, "usage", None), "total_tokens", 0) or 0
    return list(vector), int(tokens)


def get_chroma_client() -> chromadb.PersistentClient:
    """Open the persistent local Chroma database."""
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def get_collection():
    """Get or create the collection using cosine distance."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _safe_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Chroma metadata values must be scalar and cannot be None."""
    return {
        "title": str(chunk.get("title") or chunk["id"]),
        "source": str(chunk.get("source") or "Unspecified source"),
        "life_area": str(chunk.get("life_area") or "all"),
        "emotional_state": str(chunk.get("emotional_state") or "all"),
        "embedding_model": EMBEDDING_MODEL,
    }


def ingest_knowledge_base(force: bool = False) -> dict[str, Any]:
    """Upsert JSON knowledge chunks and their embeddings into ChromaDB.

    Existing IDs with the same embedding model are skipped unless force=True.
    If you edit a chunk but keep its ID, run with force=True to regenerate its
    embedding and replace the stored document/metadata.
    """
    if not KNOWLEDGE_PATH.exists():
        raise FileNotFoundError(f"Knowledge base not found: {KNOWLEDGE_PATH}")

    chunks = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    if not isinstance(chunks, list):
        raise ValueError("The knowledge base JSON must contain a list of chunks.")

    collection = get_collection()
    existing = collection.get(include=["metadatas"])
    existing_models = {}
    for existing_id, metadata in zip(
        existing.get("ids", []), existing.get("metadatas", []) or []
    ):
        existing_models[existing_id] = (metadata or {}).get("embedding_model")

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int | float | bool]] = []
    embeddings: list[list[float]] = []
    embedded_count = 0
    embedding_tokens = 0

    for chunk in chunks:
        required = ("id", "title", "content")
        missing = [key for key in required if not chunk.get(key)]
        if missing:
            raise ValueError(
                f"Knowledge chunk is missing required fields {missing}: {chunk}"
            )

        chunk_id = str(chunk["id"])
        if (
            not force
            and chunk_id in existing_models
            and existing_models[chunk_id] == EMBEDDING_MODEL
        ):
            continue

        title = str(chunk["title"])
        content = str(chunk["content"])
        document = f"{title}\n{content}"
        vector, tokens = create_embedding(document)

        ids.append(chunk_id)
        documents.append(document)
        metadatas.append(_safe_metadata(chunk))
        embeddings.append(vector)
        embedded_count += 1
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
        "chunks_embedded_or_updated": embedded_count,
        "chunks_skipped": len(chunks) - embedded_count,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_tokens": embedding_tokens,
        "collection": COLLECTION_NAME,
        "chroma_path": str(CHROMA_PATH),
        "collection_count": collection.count(),
    }


def retrieve_context(
    query: str,
    life_area: str = "Work",
    emotional_state: str | None = None,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve semantically relevant chunks from ChromaDB.

    The life-area filter allows chunks tagged 'all' or the selected life area.
    A small metadata boost is applied to chunks tagged for the assessed
    emotional state. Results are returned in the same shape as the old SQLite
    implementation, so rag_integration.py does not need to change.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    collection = get_collection()
    if collection.count() == 0:
        return []

    query_vector, _query_tokens = create_embedding(clean_query)
    selected_area = str(life_area or "all").strip()
    selected_state = str(emotional_state or "").strip().lower()
    limit = max(1, int(top_k or DEFAULT_TOP_K))

    # Fetch all matching-area candidates so the emotional-state boost can be
    # applied before selecting top_k. Suitable for the current small MVP KB.
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=max(1, collection.count()),
        where={"$or": [{"life_area": "all"}, {"life_area": selected_area}]},
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    ranked: list[tuple[float, dict[str, Any]]] = []
    for chunk_id, document, metadata, distance in zip(ids, docs, metas, distances):
        metadata = metadata or {}
        # Chroma cosine distance is 1 - cosine similarity.
        similarity = 1.0 - float(distance)
        chunk_state = str(metadata.get("emotional_state", "all"))
        score = similarity
        if selected_state and chunk_state.lower() in ("all", selected_state):
            score += 0.08

        # Preserve title/content separately for the existing recommendation code.
        title = str(metadata.get("title") or chunk_id)
        content = str(document or "")
        if content.startswith(title + "\n"):
            content = content[len(title) + 1 :]

        ranked.append(
            (
                score,
                {
                    "id": str(chunk_id),
                    "title": title,
                    "source": str(metadata.get("source") or "Unspecified source"),
                    "life_area": str(metadata.get("life_area") or "all"),
                    "emotional_state": chunk_state,
                    "content": content,
                    "similarity": round(score, 4),
                    "embedding_model": str(
                        metadata.get("embedding_model") or EMBEDDING_MODEL
                    ),
                },
            ),
        )

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in ranked[:limit]]


def generate_rag_recommendations(
    user_summary: str,
    life_area: str,
    emotional_state: str,
    retrieved_chunks: list[dict[str, Any]],
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Generate complete reflection/action suggestions and return RAG metrics.

    When no chunks are retrieved, the function still creates general suggestions
    so the UI does not fall back to malformed placeholder lists. Such suggestions
    are not presented as grounded in the knowledge base; metrics keep the missing
    retrieval visible.
    """
    has_context = bool(retrieved_chunks)

    if has_context:
        context = "\n\n".join(
            f'[{chunk["id"]}] {chunk["title"]} '
            f'(source: {chunk.get("source", "Unspecified source")}; '
            f'life area: {chunk.get("life_area", "all")}; '
            f'emotional state: {chunk.get("emotional_state", "all")})\n'
            f'{chunk.get("content", "")}'
            for chunk in retrieved_chunks
        )
        context_instruction = (
            "Use the retrieved knowledge as the primary conceptual grounding. "
            "Use original wording; do not invent quotes or source IDs."
        )
    else:
        context = (
            "No knowledge chunks were retrieved from ChromaDB for this request. "
            "Do not claim that the suggestions come from the knowledge base or "
            "from a specific book passage. Offer general, careful reflection "
            "exercises based only on the assessment summary below."
        )
        context_instruction = (
            "No knowledge chunks were retrieved. Clearly avoid attributing advice "
            "to a book or source, and return an empty source_ids array for each item."
        )

    instructions = """
You are the reflection and action-suggestion component of Letting Go AI.
Respond with valid json.

Write 3 to 5 complete, useful, nonjudgmental recommendations in English.
Do not output headings or sentence fragments as recommendations. Each item's
"text" must be one well-written paragraph containing these three elements:

1. Reflection: describe a possible emotional pattern suggested by the user's
   answers, using tentative language such as "you may notice". Do not diagnose.
2. Concrete action: suggest one manageable action the user can try today.
   Examples include a short journaling exercise, noticing physical sensations,
   naming a feeling without judging it, or separating known facts from feared
   outcomes. Tailor it to the selected life area.
3. Purpose: explain how this action may help the user notice and relate to the
   feeling with more choice, rather than suppressing it or reacting automatically.

Use compassionate, practical language and avoid repetition. Do not assume facts
that are not in the assessment summary. Do not claim that the Map of Consciousness
is scientifically validated. Do not provide a diagnosis or promise an outcome.
""" + "\n" + context_instruction + """

Return only a valid json object in this shape:
{
  "recommendations": [
    {
      "text": "A complete paragraph with reflection, one concrete action, and its purpose.",
      "source_ids": ["an ID that appears in the retrieved knowledge"]
    }
  ]
}
"""

    # Important: JSON-object mode requires the word "json" in the input message,
    # not merely in the instructions.
    user_input = f"""
Please return valid json with a "recommendations" array.

Life area: {life_area}
Assessed emotional state: {emotional_state}

Assessment summary and evidence:
{user_summary}

Retrieved knowledge and context status:
{context}

Return valid json only. Each recommendation must contain a complete paragraph
in "text" and a "source_ids" array. Use only IDs present in the retrieved
knowledge. If no chunks were retrieved, use an empty source_ids array.
"""

    started = time.perf_counter()
    response = _client().responses.create(
        model=model,
        instructions=instructions,
        input=user_input,
        text={"format": {"type": "json_object"}},
    )
    elapsed_ms = (time.perf_counter() - started) * 1000

    try:
        parsed = json.loads(response.output_text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("The recommendation model did not return valid JSON.") from exc

    raw_recommendations = parsed.get("recommendations", [])
    if not isinstance(raw_recommendations, list):
        raw_recommendations = []

    valid_source_ids = {str(chunk["id"]) for chunk in retrieved_chunks}
    recommendations: list[dict[str, Any]] = []

    for item in raw_recommendations:
        if not isinstance(item, dict):
            continue
        recommendation_text = str(item.get("text", "")).strip()
        if not recommendation_text:
            continue

        raw_ids = item.get("source_ids", [])
        if not isinstance(raw_ids, list):
            raw_ids = []
        source_ids = [
            str(source_id)
            for source_id in raw_ids
            if str(source_id) in valid_source_ids
        ]

        recommendations.append(
            {
                "text": recommendation_text,
                "source_ids": source_ids,
            }
        )

    usage = getattr(response, "usage", None)
    return {
        "recommendations": recommendations,
        "metrics": {
            "rag_context_chunks": len(retrieved_chunks),
            "rag_generation_latency_ms": round(elapsed_ms, 2),
            "rag_generation_input_tokens": (
                getattr(usage, "input_tokens", 0) if usage else 0
            ),
            "rag_generation_output_tokens": (
                getattr(usage, "output_tokens", 0) if usage else 0
            ),
            "rag_embedding_model": EMBEDDING_MODEL,
            "rag_vector_store": "ChromaDB",
            "rag_grounded": has_context,
            "rag_sources": [
                {
                    "id": chunk["id"],
                    "title": chunk.get("title", chunk["id"]),
                    "similarity": chunk.get("similarity", 0),
                    "life_area": chunk.get("life_area", "all"),
                    "emotional_state": chunk.get("emotional_state", "all"),
                }
                for chunk in retrieved_chunks
            ],
        },
    }