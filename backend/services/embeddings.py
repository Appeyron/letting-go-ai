import os

from dotenv import load_dotenv
from openai import OpenAI


# Load environment variables from .env
load_dotenv()


# OpenAI client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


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

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )

    return response.data[0].embedding