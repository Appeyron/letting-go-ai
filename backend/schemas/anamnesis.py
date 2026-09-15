from pydantic import BaseModel


class AnamnesisAnswer(BaseModel):
    question_id: int
    answer: str