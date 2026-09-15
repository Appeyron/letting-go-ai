from fastapi import APIRouter, Form
from fastapi.responses import HTMLResponse

from backend.database.connection import get_connection
from backend.services.ai_assessment import analyze_work_anamnesis


router = APIRouter(
    prefix="/api/anamnesis",
    tags=["Anamnesis"]
)


QUESTIONS = [
    {
        "id": 1,
        "question": "How would you describe your current professional situation?"
    },
    {
        "id": 2,
        "question": (
            "How do you currently feel when you think about your "
            "professional situation?"
        )
    },
    {
        "id": 3,
        "question": "When I think about my last job, I feel ..."
    },
    {
        "id": 4,
        "question": "When I think about my current job search, I ..."
    },
    {
        "id": 5,
        "question": (
            "I want to change my current professional situation because ..."
        )
    },
    {
        "id": 6,
        "question": (
            "What scares me most about my professional future is ..."
        )
    },
    {
        "id": 7,
        "question": (
            "If I imagine that my professional situation does not change, "
            "I feel ..."
        )
    },
    {
        "id": 8,
        "question": (
            "What do you want your professional life to look like instead?"
        )
    }
]


def escape_html(value):
    """Escape HTML-sensitive characters."""
    if value is None:
        return ""

    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


@router.get("/", response_class=HTMLResponse)
async def anamnesis_form():
    """
    Display the demographic form and Work anamnesis questions.
    """

    html = """
    <!DOCTYPE html>
    <html lang="en">

    <head>
        <meta charset="UTF-8">

        <meta
            name="viewport"
            content="width=device-width, initial-scale=1.0"
        >

        <title>Letting Go AI - Work Anamnesis</title>

        <style>

            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 40px auto;
                padding: 20px;
                line-height: 1.6;
                color: #222;
            }

            h1 {
                margin-bottom: 10px;
            }

            h2 {
                margin-top: 40px;
                margin-bottom: 20px;
            }

            .intro {
                margin-bottom: 30px;
                color: #555;
            }

            .section {
                margin-bottom: 40px;
            }

            .field {
                margin-bottom: 20px;
            }

            label {
                display: block;
                font-weight: bold;
                margin-bottom: 8px;
            }

            input,
            select,
            textarea {
                width: 100%;
                padding: 10px;
                font-size: 16px;
                box-sizing: border-box;
                border: 1px solid #ccc;
                border-radius: 6px;
            }

            textarea {
                min-height: 120px;
                resize: vertical;
            }

            button {
                padding: 12px 24px;
                font-size: 16px;
                cursor: pointer;
                border: none;
                border-radius: 6px;
            }

        </style>
    </head>

    <body>

        <h1>Letting Go AI</h1>

        <div class="intro">

            <p>
                <strong>Life Area: Work</strong>
            </p>

            <p>
                Before starting the anamnesis, please provide some basic
                information about yourself.
            </p>

            <p>
                This information provides context for the assessment.
                It is not used to directly determine your consciousness
                level.
            </p>

        </div>

        <form
            action="/api/anamnesis/submit"
            method="post"
        >

            <div class="section">

                <h2>About You</h2>

                <div class="field">

                    <label for="age">
                        Age
                    </label>

                    <input
                        type="number"
                        id="age"
                        name="age"
                        min="1"
                        max="120"
                        required
                    >

                </div>


                <div class="field">

                    <label for="gender">
                        Gender
                    </label>

                    <select
                        id="gender"
                        name="gender"
                        required
                    >

                        <option value="">
                            Please select
                        </option>

                        <option value="female">
                            Female
                        </option>

                        <option value="male">
                            Male
                        </option>

                        <option value="diverse">
                            Diverse
                        </option>

                        <option value="prefer_not_to_say">
                            Prefer not to say
                        </option>

                    </select>

                </div>


                <div class="field">

                    <label for="occupation">
                        Current or most recent occupation
                    </label>

                    <input
                        type="text"
                        id="occupation"
                        name="occupation"
                        required
                    >

                </div>


                <div class="field">

                    <label for="employment_status">
                        Current employment status
                    </label>

                    <select
                        id="employment_status"
                        name="employment_status"
                        required
                    >

                        <option value="">
                            Please select
                        </option>

                        <option value="employed">
                            Employed
                        </option>

                        <option value="self_employed">
                            Self-employed
                        </option>

                        <option value="unemployed">
                            Unemployed
                        </option>

                        <option value="student">
                            Student
                        </option>

                        <option value="retired">
                            Retired
                        </option>

                        <option value="other">
                            Other
                        </option>

                    </select>

                </div>


                <div class="field">

                    <label for="education">
                        Highest level of education
                    </label>

                    <input
                        type="text"
                        id="education"
                        name="education"
                        required
                    >

                </div>


                <div class="field">

                    <label for="relationship_status">
                        Relationship status
                    </label>

                    <select
                        id="relationship_status"
                        name="relationship_status"
                        required
                    >

                        <option value="">
                            Please select
                        </option>

                        <option value="single">
                            Single
                        </option>

                        <option value="relationship">
                            In a relationship
                        </option>

                        <option value="married">
                            Married
                        </option>

                        <option value="divorced">
                            Divorced
                        </option>

                        <option value="widowed">
                            Widowed
                        </option>

                        <option value="prefer_not_to_say">
                            Prefer not to say
                        </option>

                    </select>

                </div>

            </div>


            <div class="section">

                <h2>Work Anamnesis</h2>

                <p>
                    Please answer the following questions as openly and
                    honestly as possible.
                </p>

    """

    for question in QUESTIONS:

        html += f"""

                <div class="field">

                    <label for="q{question["id"]}">
                        {question["id"]}. {question["question"]}
                    </label>

                    <textarea
                        id="q{question["id"]}"
                        name="q{question["id"]}"
                        required
                    ></textarea>

                </div>

        """

    html += """

            </div>

            <button type="submit">
                Submit Anamnesis
            </button>

        </form>

    </body>

    </html>
    """

    return HTMLResponse(content=html)


@router.post("/submit", response_class=HTMLResponse)
async def submit_anamnesis(
    age: int = Form(...),
    gender: str = Form(...),
    occupation: str = Form(...),
    employment_status: str = Form(...),
    education: str = Form(...),
    relationship_status: str = Form(...),
    q1: str = Form(...),
    q2: str = Form(...),
    q3: str = Form(...),
    q4: str = Form(...),
    q5: str = Form(...),
    q6: str = Form(...),
    q7: str = Form(...),
    q8: str = Form(...)
):
    """
    Save the user demographics and Work anamnesis.
    """

    answers = [
        q1,
        q2,
        q3,
        q4,
        q5,
        q6,
        q7,
        q8
    ]

    connection = get_connection()
    cursor = connection.cursor()

    try:

        # Create the single MVP user.
        cursor.execute(
            """
            INSERT INTO users (
                age,
                gender,
                occupation,
                employment_status,
                education,
                relationship_status
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                age,
                gender,
                occupation,
                employment_status,
                education,
                relationship_status
            )
        )

        user_id = cursor.lastrowid

        # Get the Work life area.
        cursor.execute(
            """
            SELECT id
            FROM life_areas
            WHERE name = 'Work'
            LIMIT 1
            """
        )

        life_area = cursor.fetchone()

        if life_area is None:

            connection.rollback()

            return HTMLResponse(
                content="""
                <h1>Error</h1>
                <p>Work life area not found.</p>
                """,
                status_code=500
            )

        life_area_id = life_area[0]

        # Create a conversation for the Work life area.
        cursor.execute(
            """
            INSERT INTO conversations (
                user_id,
                life_area_id
            )
            VALUES (?, ?)
            """,
            (
                user_id,
                life_area_id
            )
        )

        conversation_id = cursor.lastrowid

        # Store every answer together with its question ID.
        for question_id, answer in enumerate(answers, start=1):

            cursor.execute(
                """
                INSERT INTO messages (
                    conversation_id,
                    question_id,
                    role,
                    content
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    question_id,
                    "user",
                    answer
                )
            )

        connection.commit()

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()

    return HTMLResponse(
        content=f"""
        <!DOCTYPE html>

        <html lang="en">

        <head>

            <meta charset="UTF-8">

            <title>
                Letting Go AI - Anamnesis Submitted
            </title>

            <style>

                body {{
                    font-family: Arial, sans-serif;
                    max-width: 800px;
                    margin: 60px auto;
                    padding: 20px;
                    text-align: center;
                }}

                button {{
                    padding: 12px 24px;
                    font-size: 16px;
                    cursor: pointer;
                    margin-top: 20px;
                }}

            </style>

        </head>

        <body>

            <h1>Anamnesis Submitted</h1>

            <p>
                Your demographic information and Work anamnesis
                have been saved successfully.
            </p>

            <p>
                User ID: <strong>{user_id}</strong>
            </p>

            <p>
                Conversation ID: <strong>{conversation_id}</strong>
            </p>

            <form
                action="/api/anamnesis/answers"
                method="get"
            >

                <button type="submit">
                    Show My Answers
                </button>

            </form>

        </body>

        </html>
        """
    )


@router.get("/answers", response_class=HTMLResponse)
async def get_anamnesis_answers():
    """
    Retrieve the latest user's demographics and Work anamnesis
    from the SQLite database.
    """

    connection = get_connection()
    cursor = connection.cursor()

    try:

        # Get the latest MVP user.
        cursor.execute(
            """
            SELECT
                id,
                age,
                gender,
                occupation,
                employment_status,
                education,
                relationship_status
            FROM users
            ORDER BY id DESC
            LIMIT 1
            """
        )

        user = cursor.fetchone()

        if user is None:

            return HTMLResponse(
                content="<h1>No user found.</h1>",
                status_code=404
            )

        user_id = user[0]

        # Get the latest Work conversation for the user.
        cursor.execute(
            """
            SELECT id
            FROM conversations
            WHERE user_id = ?
            AND life_area_id = (
                SELECT id
                FROM life_areas
                WHERE name = 'Work'
                LIMIT 1
            )
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id,)
        )

        conversation = cursor.fetchone()

        if conversation is None:

            return HTMLResponse(
                content="<h1>No Work conversation found.</h1>",
                status_code=404
            )

        conversation_id = conversation[0]

        # Get all anamnesis answers from the database.
        cursor.execute(
            """
            SELECT
                id,
                question_id,
                content,
                created_at
            FROM messages
            WHERE conversation_id = ?
            AND role = 'user'
            AND question_id IS NOT NULL
            ORDER BY question_id
            """,
            (conversation_id,)
        )

        rows = cursor.fetchall()

    finally:

        connection.close()

    html = """
    <!DOCTYPE html>

    <html lang="en">

    <head>

        <meta charset="UTF-8">

        <meta
            name="viewport"
            content="width=device-width, initial-scale=1.0"
        >

        <title>
            Letting Go AI - My Anamnesis
        </title>

        <style>

            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 40px auto;
                padding: 20px;
                line-height: 1.6;
                color: #222;
            }

            .profile {
                padding: 20px;
                border: 1px solid #ddd;
                border-radius: 8px;
                margin-bottom: 40px;
            }

            .answer {
                margin-bottom: 30px;
                padding: 20px;
                border: 1px solid #ddd;
                border-radius: 8px;
            }

            .question {
                font-weight: bold;
                margin-bottom: 10px;
            }

            .response {
                white-space: pre-wrap;
            }

            .timestamp {
                margin-top: 10px;
                color: #888;
                font-size: 13px;
            }

            .actions {
                margin-top: 40px;
            }

            button {
                padding: 12px 24px;
                font-size: 16px;
                cursor: pointer;
                margin-right: 10px;
                margin-bottom: 10px;
            }

        </style>

    </head>

    <body>

        <h1>My Work Anamnesis</h1>

        <div class="profile">

            <h2>My Profile</h2>

    """

    html += f"""
            <p>
                <strong>Age:</strong>
                {escape_html(user[1])}
            </p>

            <p>
                <strong>Gender:</strong>
                {escape_html(user[2])}
            </p>

            <p>
                <strong>Occupation:</strong>
                {escape_html(user[3])}
            </p>

            <p>
                <strong>Employment status:</strong>
                {escape_html(user[4])}
            </p>

            <p>
                <strong>Education:</strong>
                {escape_html(user[5])}
            </p>

            <p>
                <strong>Relationship status:</strong>
                {escape_html(user[6])}
            </p>

        </div>

        <h2>My Answers</h2>
    """

    for row in rows:

        message_id = row[0]
        question_id = row[1]
        answer = row[2]
        created_at = row[3]

        safe_answer = escape_html(answer)

        question_text = next(
            (
                question["question"]
                for question in QUESTIONS
                if question["id"] == question_id
            ),
            "Unknown question"
        )

        html += f"""

        <div class="answer">

            <div class="question">
                {question_id}. {escape_html(question_text)}
            </div>

            <div class="response">
                {safe_answer}
            </div>

            <div class="timestamp">
                Database message ID: {message_id}
                | Saved: {escape_html(created_at)}
            </div>

        </div>

        """

    if not rows:

        html += """
            <p>
                No answers were found.
            </p>
        """

    html += """

        <div class="actions">

            <form
                action="/api/anamnesis/assess"
                method="post"
            >

                <button type="submit">
                    Analyze My Consciousness Level
                </button>

            </form>

            <form
                action="/api/anamnesis/"
                method="get"
            >

                <button type="submit">
                    Start New Anamnesis
                </button>

            </form>

        </div>

    </body>

    </html>
    """

    return HTMLResponse(content=html)


@router.post("/assess", response_class=HTMLResponse)
async def assess_anamnesis():
    """
    Analyze the latest Work anamnesis using the AI assessment service.
    """

    import json

    connection = get_connection()
    cursor = connection.cursor()

    try:

        # Get the latest user.
        cursor.execute(
            """
            SELECT
                id,
                age,
                gender,
                occupation,
                employment_status,
                education,
                relationship_status
            FROM users
            ORDER BY id DESC
            LIMIT 1
            """
        )

        user = cursor.fetchone()

        if user is None:

            return HTMLResponse(
                content="""
                <h1>No user found</h1>
                <p>Please complete the anamnesis first.</p>
                """,
                status_code=404
            )

        user_id = user[0]

        # Get the latest Work conversation.
        cursor.execute(
            """
            SELECT id
            FROM conversations
            WHERE user_id = ?
            AND life_area_id = (
                SELECT id
                FROM life_areas
                WHERE name = 'Work'
                LIMIT 1
            )
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id,)
        )

        conversation = cursor.fetchone()

        if conversation is None:

            return HTMLResponse(
                content="""
                <h1>No conversation found</h1>
                <p>Please complete the anamnesis first.</p>
                """,
                status_code=404
            )

        conversation_id = conversation[0]

        # Get the stored answers.
        cursor.execute(
            """
            SELECT question_id, content
            FROM messages
            WHERE conversation_id = ?
            AND role = 'user'
            AND question_id IS NOT NULL
            ORDER BY question_id
            """,
            (conversation_id,)
        )

        rows = cursor.fetchall()

    finally:

        connection.close()

    if len(rows) != 8:

        return HTMLResponse(
            content=f"""
            <h1>Incomplete anamnesis</h1>

            <p>
                Expected 8 answers, but found {len(rows)}.
            </p>

            <p>
                <a href="/api/anamnesis/answers">
                    Back to My Answers
                </a>
            </p>
            """,
            status_code=400
        )

    answers = [row[1] for row in rows]

    # Run the AI assessment.
    result = analyze_work_anamnesis(
        age=user[1],
        gender=user[2],
        occupation=user[3],
        employment_status=user[4],
        education=user[5],
        relationship_status=user[6],
        answers=answers
    )

    # Parse the JSON returned by the AI.
    try:

        assessment = json.loads(result)

    except json.JSONDecodeError:

        return HTMLResponse(
            content=f"""
            <h1>Assessment could not be displayed</h1>

            <p>
                The AI returned an unexpected format.
            </p>

            <pre>{escape_html(result)}</pre>

            <p>
                <a href="/api/anamnesis/answers">
                    Back to My Answers
                </a>
            </p>
            """,
            status_code=500
        )

    primary_state = escape_html(
        assessment.get(
            "primary_emotional_state",
            "Unknown"
        )
    )

    secondary_states = assessment.get(
        "secondary_emotional_states",
        []
    )

    consciousness_level = escape_html(
        assessment.get(
            "consciousness_level",
            "N/A"
        )
    )

    confidence = assessment.get(
        "confidence",
        0
    )

    main_evidence = assessment.get(
        "main_evidence",
        []
    )

    explanation = escape_html(
        assessment.get(
            "explanation",
            ""
        )
    )

    try:

        confidence_percent = round(
            float(confidence) * 100
        )

    except (TypeError, ValueError):

        confidence_percent = 0

    confidence_percent = max(
        0,
        min(
            100,
            confidence_percent
        )
    )

    secondary_html = ""

    for state in secondary_states:

        secondary_html += f"""
            <span class="badge">
                {escape_html(state)}
            </span>
        """

    if not secondary_html:

        secondary_html = """
            <span class="muted">
                No secondary states identified.
            </span>
        """

    evidence_html = ""

    for evidence in main_evidence:

        evidence_html += f"""
            <li>
                {escape_html(evidence)}
            </li>
        """

    if not evidence_html:

        evidence_html = """
            <li>
                No specific evidence was provided.
            </li>
        """

    return HTMLResponse(
        content=f"""
        <!DOCTYPE html>

        <html lang="en">

        <head>

            <meta charset="UTF-8">

            <meta
                name="viewport"
                content="width=device-width, initial-scale=1.0"
            >

            <title>
                Letting Go AI - Assessment
            </title>

            <style>

                body {{
                    font-family:
                        Arial,
                        Helvetica,
                        sans-serif;

                    background: #f4f6f8;

                    margin: 0;

                    padding: 40px 20px;

                    color: #222;
                }}

                .container {{
                    max-width: 850px;

                    margin: 0 auto;
                }}

                h1 {{
                    text-align: center;

                    margin-bottom: 10px;
                }}

                h2 {{
                    margin-top: 0;
                }}

                .subtitle {{
                    text-align: center;

                    color: #666;

                    margin-bottom: 35px;
                }}

                .card {{
                    background: white;

                    border-radius: 14px;

                    padding: 30px;

                    margin-bottom: 25px;

                    box-shadow:
                        0 4px 15px
                        rgba(0, 0, 0, 0.08);
                }}

                .primary {{
                    text-align: center;
                }}

                .state {{
                    font-size: 42px;

                    font-weight: bold;

                    margin: 15px 0;
                }}

                .level {{
                    font-size: 24px;

                    color: #666;
                }}

                .confidence {{
                    margin-top: 20px;

                    font-size: 16px;
                }}

                .progress {{
                    background: #e5e7eb;

                    border-radius: 10px;

                    height: 12px;

                    margin-top: 10px;

                    overflow: hidden;
                }}

                .progress-bar {{
                    width: {confidence_percent}%;

                    height: 100%;

                    background: #333;

                    border-radius: 10px;
                }}

                .badges {{
                    display: flex;

                    flex-wrap: wrap;

                    gap: 10px;

                    margin-top: 15px;
                }}

                .badge {{
                    background: #eef0f2;

                    padding: 8px 14px;

                    border-radius: 20px;

                    font-weight: 500;
                }}

                .muted {{
                    color: #888;
                }}

                li {{
                    margin-bottom: 12px;

                    line-height: 1.5;
                }}

                .explanation {{
                    line-height: 1.7;

                    color: #444;
                }}

                .notice {{
                    background: #f8f8f8;

                    border-left: 4px solid #888;

                    padding: 15px;

                    line-height: 1.6;

                    color: #555;
                }}

                .buttons {{
                    text-align: center;

                    margin-top: 30px;
                }}

                .button {{
                    display: inline-block;

                    padding: 12px 20px;

                    background: #222;

                    color: white;

                    text-decoration: none;

                    border-radius: 8px;

                    margin: 5px;
                }}

            </style>

        </head>

        <body>

            <div class="container">

                <h1>
                    Your Work Consciousness Assessment
                </h1>

                <p class="subtitle">
                    Initial AI-based assessment of your
                    current emotional state regarding work
                </p>


                <div class="card primary">

                    <div>
                        Primary Emotional State
                    </div>

                    <div class="state">
                        {primary_state}
                    </div>

                    <div class="level">
                        Consciousness Level:
                        <strong>
                            {consciousness_level}
                        </strong>
                    </div>

                    <div class="confidence">

                        Assessment confidence:
                        <strong>
                            {confidence_percent}%
                        </strong>

                        <div class="progress">
                            <div class="progress-bar"></div>
                        </div>

                    </div>

                </div>


                <div class="card">

                    <h2>
                        Secondary Emotional States
                    </h2>

                    <div class="badges">
                        {secondary_html}
                    </div>

                </div>


                <div class="card">

                    <h2>
                        Main Evidence
                    </h2>

                    <ul>
                        {evidence_html}
                    </ul>

                </div>


                <div class="card">

                    <h2>
                        Interpretation
                    </h2>

                    <p class="explanation">
                        {explanation}
                    </p>

                </div>


                <div class="card">

                    <div class="notice">

                        <strong>
                            Important note
                        </strong>

                        <br><br>

                        This assessment is based on the
                        conceptual framework of David R.
                        Hawkins.

                        It is not a scientifically validated
                        psychological measurement and should
                        not be interpreted as a clinical
                        diagnosis.

                    </div>

                </div>


                <div class="buttons">

                    <a
                        class="button"
                        href="/api/anamnesis/answers"
                    >
                        Back to My Answers
                    </a>

                    <a
                        class="button"
                        href="/api/anamnesis/"
                    >
                        Start New Anamnesis
                    </a>

                </div>

            </div>

        </body>

        </html>
        """
    )
