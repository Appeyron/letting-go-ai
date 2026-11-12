import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# Load the project-level .env regardless of the process working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


# OpenAI client
def _client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to the project .env file.")
    return OpenAI(api_key=api_key)


EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small"
)


def create_embedding(text: str) -> list[float]:
    """
    Create an embedding vector for the given text.
    """

    if not text or not text.strip():
        raise ValueError("Text for embedding must not be empty.")

    response = _client().embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )

    return response.data[0].embedding
