import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

client = OpenAI()


def build_assessment_prompt(
    age,
    gender,
    occupation,
    employment_status,
    education,
    relationship_status,
    answers
):
    prompt = f"""
You are an AI assessment assistant for the "Letting Go AI" project.

The purpose of this assessment is to analyze a user's current
emotional state regarding the life area "Work".

The demographic information should only provide contextual information.
It must not be used as a direct or deterministic indicator of the
user's consciousness level.

The primary basis for the assessment should be the user's own answers
to the anamnesis questions.

USER DEMOGRAPHICS

Age: {age}
Gender: {gender}
Occupation: {occupation}
Employment status: {employment_status}
Education: {education}
Relationship status: {relationship_status}


WORK ANAMNESIS

Question 1:
How would you describe your current professional situation?

Answer:
{answers[0]}


Question 2:
How do you currently feel when you think about your professional situation?

Answer:
{answers[1]}


Question 3:
When I think about my last job, I feel ...

Answer:
{answers[2]}


Question 4:
When I think about my current job search, I ...

Answer:
{answers[3]}


Question 5:
I want to change my current professional situation because ...

Answer:
{answers[4]}


Question 6:
What scares me most about my professional future is ...

Answer:
{answers[5]}


Question 7:
If I imagine that my professional situation does not change, I feel ...

Answer:
{answers[6]}


Question 8:
What do you want your professional life to look like instead?

Answer:
{answers[7]}


ASSESSMENT TASK

Analyze the user's answers and provide an initial assessment
of their current emotional state regarding work.

Use the following consciousness levels as the conceptual framework:

Shame: 20
Guilt: 30
Fear: 100
Desire: 125
Anger: 150
Pride: 175
Courage: 200
Willingness: 310
Acceptance: 350
Love: 500

Identify:

1. The primary emotional state.
2. Up to three secondary emotional states.
3. The corresponding consciousness level.
4. Your confidence in the assessment from 0 to 1.
5. The main evidence from the user's answers.
6. A short explanation of why this level appears to be the most appropriate.

Do not treat the consciousness level as a scientifically validated
psychological measurement.

Return the result as JSON.
"""

    return prompt


def analyze_work_anamnesis(
    age,
    gender,
    occupation,
    employment_status,
    education,
    relationship_status,
    answers
):
    user_prompt = build_assessment_prompt(
        age=age,
        gender=gender,
        occupation=occupation,
        employment_status=employment_status,
        education=education,
        relationship_status=relationship_status,
        answers=answers
    )

    response = client.responses.create(
        model="gpt-5-mini",
        input=user_prompt
    )

    return response.output_text