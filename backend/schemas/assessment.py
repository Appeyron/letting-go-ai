from typing import Literal

from pydantic import BaseModel, Field


EmotionalState = Literal[
    "Shame",
    "Guilt",
    "Fear",
    "Desire",
    "Anger",
    "Pride",
    "Courage",
    "Willingness",
    "Acceptance",
    "Love",
]


class AssessmentResponse(BaseModel):
    """
    Structured response returned by Google Gemini.

    The consciousness level is deliberately excluded from this schema.
    It is assigned deterministically in ai_assessment.py.
    """

    emotional_state: EmotionalState = Field(
        description=(
            "The dominant emotional state supported by the user's "
            "answers. Select exactly one of the permitted states."
        )
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Confidence in the assessment, between 0.0 and 1.0. "
            "This is an estimate, not a clinically validated probability."
        ),
    )

    reasoning: str = Field(
        description=(
            "A concise explanation grounded in the user's actual answers. "
            "Do not infer emotions from demographic information alone."
        )
    )