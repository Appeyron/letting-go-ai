import json
import sqlite3

from backend.services.embeddings import create_embedding


DATABASE_PATH = "letting_go.db"


def index_knowledge():
    """
    Read knowledge content, create an embedding
    and store it in the database.
    """

    with open(
        "backend/knowledge/work_fear.txt",
        "r",
        encoding="utf-8"
    ) as file:

        content = file.read()

    embedding = create_embedding(content)

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO knowledge_chunks (
            source,
            title,
            content,
            embedding,
            life_area,
            emotional_state,
            consciousness_level,
            target_state
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "work_fear.txt",
            "Fear and professional uncertainty",
            content,
            json.dumps(embedding),
            "Work",
            "Fear",
            100,
            "Courage"
        )
    )

    connection.commit()
    connection.close()

    print(
        "Knowledge successfully indexed."
    )


if __name__ == "__main__":
    index_knowledge()