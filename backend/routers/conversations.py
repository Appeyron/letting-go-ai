from fastapi import APIRouter, HTTPException

from backend.database.connection import get_connection
from backend.schemas.anamnesis import AnamnesisAnswer


router = APIRouter(
    prefix="/api/conversations",
    tags=["Conversations"]
)


@router.post("/{conversation_id}/answers")
async def save_anamnesis_answer(
    conversation_id: int,
    answer: AnamnesisAnswer
):
    connection = get_connection()
    cursor = connection.cursor()

    # Prüfen, ob Conversation existiert
    cursor.execute(
        """
        SELECT id
        FROM conversations
        WHERE id = ?
        """,
        (conversation_id,)
    )

    conversation = cursor.fetchone()

    if conversation is None:
        connection.close()
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    # Antwort speichern
    cursor.execute(
        """
        INSERT INTO messages (
            conversation_id,
            role,
            content
        )
        VALUES (?, ?, ?)
        """,
        (
            conversation_id,
            "user",
            answer.answer
        )
    )

    connection.commit()

    message_id = cursor.lastrowid

    connection.close()

    return {
        "message_id": message_id,
        "conversation_id": conversation_id,
        "question_id": answer.question_id,
        "answer": answer.answer
    }


@router.get("/{conversation_id}/answers")
async def get_anamnesis_answers(conversation_id: int):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT id, role, content, created_at
        FROM messages
        WHERE conversation_id = ?
        ORDER BY id
        """,
        (conversation_id,)
    )

    rows = cursor.fetchall()

    connection.close()

    return [
        {
            "id": row[0],
            "role": row[1],
            "answer": row[2],
            "created_at": row[3]
        }
        for row in rows
    ]