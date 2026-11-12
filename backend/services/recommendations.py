import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


# Load the project-level .env regardless of the process working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


# ---------------------------------------------------------
# OpenAI client
# ---------------------------------------------------------

def _openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to the project .env file.")
    return OpenAI(api_key=api_key)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-5-mini"
)

EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small"
)

DATABASE_PATH = os.getenv(
    "DATABASE_PATH",
    "backend/database/letting_go.db"
)

TOP_K = int(
    os.getenv(
        "RAG_TOP_K",
        "3"
    )
)


# ---------------------------------------------------------
# Static fallback recommendation paths
# ---------------------------------------------------------

RECOMMENDATION_PATHS = {

    "Fear": {
        "current_level": 100,
        "next_state": "Courage",
        "next_level": 200,
        "path": [
            "Paralysis",
            "Courage",
            "Power"
        ],
        "description": (
            "The recommended development direction is to "
            "move from fear and paralysis toward courage "
            "and constructive action."
        ),
        "practices": [
            {
                "title": "Allow the feeling of fear",
                "description": (
                    "Instead of suppressing, avoiding or fighting "
                    "the fear, consciously allow yourself to experience "
                    "the feeling as it is."
                )
            },
            {
                "title": "Focus on the feeling, not the story",
                "description": (
                    "Temporarily step away from the mental story "
                    "about the future and notice how the feeling "
                    "is experienced."
                )
            },
            {
                "title": "Release resistance",
                "description": (
                    "Notice the inner resistance to experiencing "
                    "fear. Allow the resistance to be present "
                    "without forcing it to disappear."
                )
            },
            {
                "title": "Identify the underlying fear",
                "description": (
                    "Explore what you are actually afraid of in "
                    "your professional situation."
                )
            },
            {
                "title": "Take one courageous action",
                "description": (
                    "Choose one small concrete action that moves "
                    "your professional life forward despite fear."
                )
            }
        ]
    },

    "Desire": {
        "current_level": 125,
        "next_state": "Anger",
        "next_level": 150,
        "path": [
            "Desire",
            "Anger",
            "Courage"
        ],
        "description": (
            "The development direction is to become aware "
            "of attachment and frustration and gradually "
            "move toward greater willingness and action."
        ),
        "practices": [
            {
                "title": "Notice attachment",
                "description": (
                    "Observe what you believe must happen "
                    "in order for you to feel fulfilled."
                )
            },
            {
                "title": "Allow wanting",
                "description": (
                    "Allow the feeling of wanting without "
                    "immediately trying to satisfy or suppress it."
                )
            }
        ]
    },

    "Anger": {
        "current_level": 150,
        "next_state": "Courage",
        "next_level": 200,
        "path": [
            "Anger",
            "Courage",
            "Acceptance"
        ],
        "description": (
            "The development direction moves from reactive "
            "anger toward constructive courage and acceptance."
        ),
        "practices": [
            {
                "title": "Allow the anger",
                "description": (
                    "Become aware of the anger without suppressing "
                    "it or acting it out against another person."
                )
            },
            {
                "title": "Identify the underlying feeling",
                "description": (
                    "Explore what feeling may be underneath the "
                    "anger, such as fear, hurt or frustration."
                )
            },
            {
                "title": "Channel the energy constructively",
                "description": (
                    "Use the energy of anger to take constructive "
                    "action rather than remaining in resentment."
                )
            }
        ]
    }
}


# ---------------------------------------------------------
# Static recommendation lookup
# ---------------------------------------------------------

def get_recommendations(
    primary_emotional_state: str
) -> dict[str, Any]:
    """
    Return a predefined recommendation path.

    This function is kept as a fallback and for compatibility
    with the existing anamnesis router.
    """

    recommendation = RECOMMENDATION_PATHS.get(
        primary_emotional_state
    )

    if recommendation:
        return recommendation

    return {
        "current_level": None,
        "next_state": None,
        "next_level": None,
        "path": [
            primary_emotional_state
        ],
        "description": (
            "No predefined recommendation path is currently "
            "available for this emotional state."
        ),
        "practices": []
    }


# ---------------------------------------------------------
# Create embedding
# ---------------------------------------------------------

def create_embedding(
    text: str
) -> list[float]:
    """
    Create an embedding for the supplied text.
    """

    response = _openai_client().embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )

    return response.data[0].embedding


# ---------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------

def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:
    """
    Calculate cosine similarity between two vectors.
    """

    if not vector_a or not vector_b:
        return 0.0

    if len(vector_a) != len(vector_b):
        return 0.0

    dot_product = sum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = sum(
        a * a
        for a in vector_a
    ) ** 0.5

    magnitude_b = sum(
        b * b
        for b in vector_b
    ) ** 0.5

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (
        magnitude_a * magnitude_b
    )


# ---------------------------------------------------------
# Retrieve knowledge
# ---------------------------------------------------------

def retrieve_knowledge(
    query: str,
    top_k: int = TOP_K
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant knowledge chunks.

    The knowledge_chunks table is expected to contain:
    - id
    - content
    - embedding
    """

    query_embedding = create_embedding(
        query
    )

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                id,
                content,
                embedding
            FROM knowledge_chunks
            """
        )

        rows = cursor.fetchall()

    finally:
        connection.close()

    results = []

    for row in rows:

        chunk_id = row[0]
        content = row[1]
        embedding_json = row[2]

        try:
            chunk_embedding = json.loads(
                embedding_json
            )
        except (
            TypeError,
            json.JSONDecodeError
        ):
            continue

        similarity = cosine_similarity(
            query_embedding,
            chunk_embedding
        )

        results.append(
            {
                "id": chunk_id,
                "content": content,
                "similarity": similarity
            }
        )

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]


# ---------------------------------------------------------
# Build recommendation prompt
# ---------------------------------------------------------

def build_recommendation_prompt(
    primary_emotional_state: str,
    consciousness_level: int,
    secondary_emotional_states: list[str] | None,
    retrieved_knowledge: list[dict[str, Any]]
) -> str:
    """
    Build the recommendation prompt using retrieved knowledge.
    """

    secondary_states = (
        secondary_emotional_states
        or []
    )

    knowledge_text = ""

    for index, chunk in enumerate(
        retrieved_knowledge,
        start=1
    ):
        knowledge_text += (
            f"\nKnowledge Chunk {index}:\n"
            f"{chunk['content']}\n"
        )

    return f"""
Create a concise recommendation for the user's work situation.

Assessment:

Primary emotional state:
{primary_emotional_state}

Conceptual consciousness level:
{consciousness_level}

Secondary emotional states:
{", ".join(secondary_states) if secondary_states else "None"}

Use the retrieved knowledge below as the primary source
for the recommendation.

Retrieved knowledge:
{knowledge_text}

The recommendation should:

- acknowledge the identified emotional state
- describe a constructive development direction
- provide practical Letting Go-oriented exercises
- encourage awareness rather than suppression
- connect the recommendation to the life area "Work"
- remain concise
- avoid diagnosis or medical claims

Return valid JSON only.
"""


# ---------------------------------------------------------
# Generate RAG recommendation
# ---------------------------------------------------------

def generate_work_recommendations(
    primary_emotional_state: str,
    consciousness_level: int,
    secondary_emotional_states: list[str] | None = None
) -> dict[str, Any]:
    """
    Generate work recommendations using RAG.

    The emotional assessment is supplied by the assessment
    engine. RAG is used only for recommendation generation.
    """

    query = (
        f"Letting Go recommendation for the emotional state "
        f"{primary_emotional_state} at conceptual level "
        f"{consciousness_level} in the area of work. "
        f"Development toward constructive emotional action."
    )

    retrieved_knowledge = retrieve_knowledge(
        query=query,
        top_k=TOP_K
    )

    # Fall back to the predefined recommendation if no
    # knowledge chunks are available.
    if not retrieved_knowledge:

        return get_recommendations(
            primary_emotional_state
        )

    user_prompt = build_recommendation_prompt(
        primary_emotional_state=primary_emotional_state,
        consciousness_level=consciousness_level,
        secondary_emotional_states=secondary_emotional_states,
        retrieved_knowledge=retrieved_knowledge
    )

    response = _openai_client().responses.create(
        model=MODEL,
        instructions=(
            "You generate concise recommendations based on "
            "the provided Letting Go knowledge. "
            "Return valid JSON only."
        ),
        input=user_prompt
    )

    result = response.output_text

    if not result:
        return get_recommendations(
            primary_emotional_state
        )

    try:
        recommendation = json.loads(
            result
        )
    except json.JSONDecodeError:

        fallback = get_recommendations(
            primary_emotional_state
        )

        fallback["rag_error"] = (
            "The recommendation model returned invalid JSON."
        )

        return fallback

    # Add retrieved sources so they can later be displayed
    # in the MVP interface.
    recommendation["retrieved_knowledge"] = [
        {
            "id": chunk["id"],
            "similarity": round(
                chunk["similarity"],
                4
            ),
            "content": chunk["content"]
        }
        for chunk in retrieved_knowledge
    ]

    return recommendation
