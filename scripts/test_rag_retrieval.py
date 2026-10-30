"""Quick RAG retrieval smoke test; run from the project root."""
import json
from backend.services.rag import EMBEDDING_MODEL, retrieve_context

if __name__ == "__main__":
    print(f"Embedding model: {EMBEDDING_MODEL}")
    area = input("Life area (Work/Housing): ").strip() or "Housing"
    state = input("Emotional state (e.g. Fear): ").strip() or "Fear"
    query = input("Search query: ").strip() or (
        "I worry about moving, financial risk, and whether I will feel safe at home."
    )
    results = retrieve_context(
        query=query,
        life_area=area,
        emotional_state=state,
        top_k=4,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
