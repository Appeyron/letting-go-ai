"""Integration adapter: call this after the existing assessment has completed."""
from backend.services.rag import retrieve_context, generate_rag_recommendations

def build_recommendations_with_rag(assessment, answers, life_area="Work", model="gpt-5-mini"):
    state = assessment.get("primary_emotional_state", "Fear")
    evidence = assessment.get("main_evidence", [])
    summary = (
        f'Explanation: {assessment.get("explanation", "")}\n'
        f'Evidence: {"; ".join(str(x) for x in evidence)}\n'
        f'Secondary states: {", ".join(assessment.get("secondary_emotional_states", []))}\n'
        f'User answers: {" | ".join(str(x) for x in answers)}'
    )
    retrieved = retrieve_context(summary, life_area=life_area, emotional_state=state, top_k=4)
    generated = generate_rag_recommendations(
        user_summary=summary, life_area=life_area, emotional_state=state,
        retrieved_chunks=retrieved, model=model
    )
    return {
        "recommendations": generated["recommendations"],
        "rag_sources": generated["metrics"].get("rag_sources", []),
        "rag_metrics": generated["metrics"],
    }
