"""
Anamnesis routes for Letting Go AI.

Flow:
1. Select life area and enter profile + eight answers, plus an optional
   addition (Q9) with topic suggestions derived from the answers.
2. Review saved answers and select model/prompt.
3. Start the assessment.
4. Answer a few follow-up questions on the result. If it does not fit,
   add a refinement; the same model then produces the final assessment.
"""

import json
from html import escape

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from backend.database.connection import get_connection
from backend.services.ai_assessment import (
    LIFE_AREAS as SERVICE_LIFE_AREAS,
    OPENAI_MODELS,
    PROMPT_VERSIONS,
    SYSTEM_PROMPTS,
    QUESTIONS as SERVICE_QUESTIONS,
    QUESTION_EXAMPLES as SERVICE_QUESTION_EXAMPLES,
    analyze_work_anamnesis,
)

try:  # Optional extras; older versions of ai_assessment.py do not define them.
    from backend.services.ai_assessment import MODEL_DESCRIPTIONS, MODEL_PRICING, MODEL_PROVIDERS
except ImportError:
    MODEL_DESCRIPTIONS, MODEL_PRICING, MODEL_PROVIDERS = {}, {}, {}

try:  # Refinement round (feedback → final assessment); needs the new ai_assessment.py.
    from backend.services.ai_assessment import EMOTIONAL_STATES, refine_assessment
except ImportError:
    EMOTIONAL_STATES, refine_assessment = [], None

try:  # Topic suggestions for the optional Q9 field; needs the new ai_assessment.py.
    from backend.services.ai_assessment import suggest_additional_topics
except ImportError:
    suggest_additional_topics = None

ADDITIONAL_QUESTION_ID = 9  # optional free-text addition, stored next to Q1–Q8
ADDITIONAL_QUESTION = "Anything else about this life area that the questions did not cover?"

PROVIDER_LABELS = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google"}
DEFAULT_MODEL = "gpt-5-mini"
from backend.services.recommendations import get_recommendations
from backend.services.rag_integration import build_recommendations_with_rag


# The 12 astrological houses are the top-level life areas.
# Each area has an English display name and three concrete, experience-based keywords.
LIFE_AREAS = {
    "self_identity": {
        "name": "Self & Identity",
        "description": "Personality, appearance, and self-confidence.",
        "keywords": ["Personality", "Appearance", "Self-confidence"],
    },
    "self_worth_resources": {
        "name": "Self-Worth & Resources",
        "description": "Money, possessions, and personal values.",
        "keywords": ["Money", "Possessions", "Values"],
    },
    "communication_mind": {
        "name": "Communication & Mind",
        "description": "Communication, learning, and siblings.",
        "keywords": ["Communication", "Learning", "Siblings"],
    },
    "family_security": {
        "name": "Family & Inner Security",
        "description": "Family, home, and roots.",
        "keywords": ["Family", "Home", "Roots"],
    },
    "creativity_joy_romance": {
        "name": "Creativity, Joy & Romance",
        "description": "Creativity, romance, and pleasure.",
        "keywords": ["Creativity", "Romance", "Pleasure"],
    },
    "work_routine_wellbeing": {
        "name": "Work, Routine & Wellbeing",
        "description": "Work, habits, and health.",
        "keywords": ["Work", "Habits", "Health"],
    },
    "relationships_partnership": {
        "name": "Relationships & Partnership",
        "description": "Partnership, marriage, and cooperation.",
        "keywords": ["Partnership", "Marriage", "Cooperation"],
    },
    "intimacy_loss_transformation": {
        "name": "Intimacy, Loss & Transformation",
        "description": "Intimacy, sexuality, and transformation.",
        "keywords": ["Intimacy", "Sexuality", "Transformation"],
    },
    "meaning_beliefs_expansion": {
        "name": "Meaning, Beliefs & Expansion",
        "description": "Philosophy, spirituality, and travel.",
        "keywords": ["Philosophy", "Spirituality", "Travel"],
    },
    "career_purpose_achievement": {
        "name": "Career, Purpose & Achievement",
        "description": "Career, reputation, and achievement.",
        "keywords": ["Career", "Reputation", "Achievement"],
    },
    "friendship_community": {
        "name": "Friendship & Community",
        "description": "Friendship, community, and aspirations.",
        "keywords": ["Friendship", "Community", "Aspirations"],
    },
    "subconscious_surrender": {
        "name": "Subconscious & Surrender",
        "description": "Unconscious patterns, solitude, and surrender.",
        "keywords": ["Unconscious patterns", "Solitude", "Surrender"],
    },
}

# Each astrological life area has its own eight-question anamnesis.
# Questions are open-ended, concrete, non-diagnostic, and shown in English.
QUESTIONS = {
    "self_identity": [
        "In which recent situation were you most aware of how you present yourself to others?",
        "What did you feel when you noticed how someone reacted to you?",
        "Which part of yourself do you find easiest to show, and which part do you tend to hide?",
        "When do you most often doubt your own abilities or worth?",
        "What do you tell yourself when you make a mistake or receive criticism?",
        "How do you behave when you want others to like or approve of you?",
        "What would you do differently if you felt more comfortable being yourself?",
        "What feeling comes up when you imagine being seen by others without trying to impress them?",
    ],
    "self_worth_resources": [
        "What is your current situation with money, possessions, or material security?",
        "What feelings arise when you check your bank balance or think about your income?",
        "When do you compare your financial situation or possessions with those of other people?",
        "How do you feel when you spend money on yourself or something you enjoy?",
        "What thoughts arise when you need to ask for payment, negotiate a price, or request a raise?",
        "What do you fear might happen if your material security changed?",
        "How much does your sense of personal value depend on what you own or earn?",
        "What would help you distinguish your personal worth from your financial circumstances?",
    ],
    "communication_mind": [
        "What recent conversation has stayed on your mind, and why?",
        "What do you feel when you need to express an opinion that someone may disagree with?",
        "In which situations do you hold back a question, thought, or feeling?",
        "What happens inside you when someone misunderstands or criticizes what you said?",
        "When do you notice yourself replaying conversations or imagining what you should have said?",
        "How do you usually respond when a discussion becomes uncomfortable?",
        "What is difficult for you about listening to a different point of view?",
        "What could change if you allowed yourself to communicate honestly without needing to control the other person's reaction?",
    ],
    "family_security": [
        "What current family situation or memory affects you most at the moment?",
        "What feelings arise when you think about your childhood home or family environment?",
        "Which expectations from your family still influence your choices today?",
        "How do you feel when you disagree with a parent or another close family member?",
        "In what situations do you feel responsible for another family member's emotions or wellbeing?",
        "How comfortable are you setting boundaries with family, and what makes it difficult?",
        "What helps you feel safe, settled, and at home in your life today?",
        "What would you like to accept or release about your family history without denying what happened?",
    ],
    "creativity_joy_romance": [
        "What activity recently gave you a sense of enjoyment, play, or creative energy?",
        "What feelings arise when you share something you have created with other people?",
        "When do you turn an enjoyable activity into a task you must perform well?",
        "What happens when you are the centre of attention or receive admiration?",
        "In romantic situations, what do you most hope the other person will think or feel about you?",
        "What feelings arise when you show someone that you are attracted to them?",
        "What tends to stop you from doing something simply because it brings you joy?",
        "What might you allow yourself to enjoy if you did not need to prove anything or guarantee a particular outcome?",
    ],
    "work_routine_wellbeing": [
        "Which part of your daily work or routine currently creates the most pressure?",
        "What feelings arise when you look at your tasks and responsibilities for the day?",
        "When do you postpone a task, and what do you experience just before postponing it?",
        "How do you react when your work contains a mistake or does not meet your expectations?",
        "What happens when you need rest but still have things left to do?",
        "Which daily habit supports you, and which habit leaves you feeling worse?",
        "How do you respond when your body signals tiredness, stress, or the need for a break?",
        "What could a more balanced and realistic day look like without requiring everything to be perfect?",
    ],
    "relationships_partnership": [
        "What relationship situation is most important to you right now?",
        "What feelings arise when you want closeness or reassurance from a partner?",
        "How do you react when the other person is distant, unavailable, or disagrees with you?",
        "What do you fear might happen if you express a need or set a boundary?",
        "Which expectations do you have of a partner that are difficult to communicate openly?",
        "How do you usually handle conflict: speak directly, withdraw, appease, or react in another way?",
        "When do you feel most able to be yourself in a relationship, and when do you feel you must adapt?",
        "What feeling could you acknowledge in yourself before trying to change your partner's response?",
    ],
    "intimacy_loss_transformation": [
        "What situation involving intimacy, trust, shared resources, or a major change is affecting you?",
        "What feelings arise when you consider becoming emotionally or physically vulnerable with someone?",
        "What helps you feel safe enough to communicate your boundaries and needs?",
        "When do you notice a desire to control an outcome because uncertainty feels uncomfortable?",
        "What loss, ending, or change has been difficult for you to accept?",
        "What thoughts or feelings arise when you depend on another person or allow them to depend on you?",
        "How do you respond when trust is strained or when you feel exposed?",
        "What might letting go mean here while still respecting your boundaries and taking practical care of yourself?",
    ],
    "meaning_beliefs_expansion": [
        "What question about meaning, faith, or your direction in life occupies you most right now?",
        "What beliefs give you comfort or a sense of certainty?",
        "What do you feel when an experience challenges a belief that matters to you?",
        "When do you feel pressure to find a single, definite answer about your life's purpose?",
        "How do you respond when you encounter a worldview that differs strongly from yours?",
        "What new experience, study, or journey has changed how you see the world?",
        "Are there spiritual or philosophical expectations you place on yourself that create pressure?",
        "What could it feel like to remain curious without needing to resolve every question immediately?",
    ],
    "career_purpose_achievement": [
        "What career goal, professional decision, or public responsibility is most important to you now?",
        "What feelings arise when you think about your professional progress or reputation?",
        "What does success mean to you, and whose expectations influence that definition?",
        "What do you tell yourself when you fall short of a goal or compare yourself with a successful person?",
        "How do you feel when you need to take responsibility, lead others, or be visible?",
        "Is there a goal you pursue mainly for recognition or approval? What is that experience like?",
        "What fear or uncertainty makes it difficult to take your next professional step?",
        "What would meaningful achievement look like if it reflected your values rather than only other people's approval?",
    ],
    "friendship_community": [
        "What recent interaction with a friend, group, or community has affected you emotionally?",
        "How do you feel when you enter a group where you do not know many people?",
        "When do you feel included and accepted, and what makes those moments different?",
        "What do you do when you fear that a friend may be disappointed in you?",
        "How comfortable are you initiating contact or asking someone to spend time with you?",
        "What feelings arise when friends achieve something you also want?",
        "In which groups do you feel you can be yourself, and where do you feel you must fit in?",
        "What is one small step toward connection you could take without requiring a guaranteed response?",
    ],
    "subconscious_surrender": [
        "What feeling or concern keeps returning even when you try to distract yourself from it?",
        "When you are alone and things become quiet, what thoughts or feelings tend to appear?",
        "What do you usually do when an uncomfortable emotion arises unexpectedly?",
        "Is there a situation you avoid because you are unsure what feelings it might bring up?",
        "What are you trying to control even though you cannot fully determine the outcome?",
        "What does taking time alone feel like for you: restorative, uncomfortable, lonely, or something else?",
        "What expectation about yourself or life is especially difficult to loosen your grip on?",
        "What would it mean to acknowledge your current experience without judging it or forcing an immediate solution?",
    ],
}

SAMPLE_ANSWERS = {'self_identity': ['During a meeting, I noticed that I spoke more confidently than I felt because I wanted my colleagues to see me as competent.', 'When a colleague looked away while I was speaking, I felt embarrassed and immediately wondered whether I had said something foolish.', 'I easily show my sense of humour and practical skills, but I tend to hide uncertainty because I worry that people will lose respect for me.', 'I doubt myself most when I compare my progress with people who seem more successful or socially confident.', "My first thought is often, 'I should have known better.' After some time, I can usually remind myself that mistakes are part of learning.", 'I sometimes agree too quickly, explain myself at length, or avoid expressing an unpopular opinion.', 'I would speak more honestly, ask questions without feeling ashamed, and stop trying to appear certain when I am not.', 'I feel exposed at first, but also relieved at the thought of not having to perform all the time.'], 'self_worth_resources': ['My income is limited at the moment, so I monitor my spending carefully. I have enough for essentials, but unexpected costs make me nervous.', 'I feel tense before opening the app and then either relieved or worried, depending on the number I see.', 'I notice it when friends talk about buying a home or taking expensive holidays. I can feel behind even though I do not know their full circumstances.', 'I enjoy it while choosing the item, but sometimes feel guilty afterward and wonder whether I should have saved the money.', 'I worry that I will sound demanding or that the other person will reject me, so I sometimes ask for less than I believe is fair.', 'I fear losing my independence and having to rely on other people, which would make me feel vulnerable.', 'More than I would like. When my income is low, I sometimes interpret it as evidence that I am not doing enough with my life.', 'Remembering the ways I contribute through care, creativity, and reliability would help me see that income is one part of life, not a measure of my worth.'], 'communication_mind': ['I keep thinking about a conversation where I did not explain my idea clearly. I replay it because I wish I had sounded more confident.', 'I feel nervous and anticipate conflict, although part of me also wants to be honest.', 'I often stay quiet in groups when I think my question might be obvious or might interrupt the flow.', 'My chest tightens and I want to defend myself immediately. Later, I can usually consider whether there was a misunderstanding on both sides.', 'It happens most after meetings or difficult messages, especially in the evening when I have fewer distractions.', 'I tend to become quiet or over-explain. I am learning to pause and ask what the other person means instead.', 'I sometimes interpret disagreement as a sign that I have failed to persuade someone, rather than as an opportunity to understand their perspective.', 'I could say what I mean more clearly, accept that others may disagree, and spend less time trying to guess how every sentence will be received.'], 'family_security': ['A recent phone call with a family member brought back the feeling that I am expected to solve problems even when I am already overwhelmed.', 'I feel both warmth about familiar memories and sadness about times when emotions were not discussed openly.', 'I still feel pressure to choose a stable path and avoid decisions that might worry or disappoint my family.', 'I feel guilty and tense, and I often soften my opinion to keep the conversation peaceful.', 'When someone is upset, I quickly try to fix the problem or reassure them, even if they have not asked me to.', 'I can set boundaries about practical matters, but emotional boundaries are harder because I fear being seen as selfish.', 'A quiet home, predictable routines, a few trusted people, and time outdoors help me feel grounded.', 'I would like to accept that some things were missing in my upbringing while letting go of the belief that I must keep proving myself to earn approval.'], 'creativity_joy_romance': ['Cooking a new recipe recently made me feel absorbed and playful because I focused on experimenting rather than getting everything right.', 'I feel excited but also exposed, because the work reflects something personal and I cannot control how people respond.', 'When I start comparing my results with professionals or decide that a hobby should become productive, I lose some of the fun.', 'I enjoy being appreciated, but I also become self-conscious and wonder whether I can live up to the impression I have made.', 'I hope they find me interesting, kind, and attractive, and I worry that my nervousness will make me seem less confident.', 'I feel excitement mixed with fear of rejection, so I sometimes wait for a sign that it is safe before being direct.', 'I tell myself that I should be doing something more useful, or I worry that I will not be good at it.', 'I would make art, flirt more naturally, and try new activities without turning each experience into a test of my ability.'], 'work_routine_wellbeing': ['Unclear priorities create the most pressure because I try to handle everything at once and then struggle to decide where to begin.', 'I feel overwhelmed when the list looks long, followed by frustration with myself for not starting immediately.', 'I postpone tasks when they feel ambiguous or when I fear doing them badly. Just before avoiding them, I feel tension and look for an easier activity.', 'I initially criticise myself and focus on what went wrong. Once I calm down, I can usually identify a practical correction.', 'I feel guilty while resting and keep mentally listing unfinished tasks, so the break does not always restore my energy.', 'A short morning walk helps me feel clearer, while scrolling on my phone late at night leaves me tired and distracted.', 'I often push through at first and notice the cost later. I am trying to pause earlier instead of waiting until I am exhausted.', 'I would choose three main priorities, schedule breaks, and accept that some tasks can wait until tomorrow.'], 'relationships_partnership': ['I want to build a closer connection with someone I am dating, but I am unsure how openly to express what I want.', 'I feel longing and tenderness, along with anxiety that asking for reassurance might make me seem needy.', 'I tend to analyse their messages and wonder whether I did something wrong. Sometimes I withdraw instead of asking directly.', 'I fear disappointing the other person or causing them to leave, even when the need I want to express is reasonable.', 'I hope for consistency, affection, and honest communication, but I sometimes expect the other person to notice these needs without my saying them.', 'My first instinct is to avoid conflict or make peace quickly. I want to learn to stay present and discuss the issue without blaming either person.', 'I feel most myself when we can laugh and speak openly. I adapt too much when I fear that a disagreement will threaten the connection.', 'I could acknowledge my fear of rejection and soothe myself before asking for clarification or reassurance.'], 'intimacy_loss_transformation': ['I am trying to become more emotionally open with someone, but uncertainty about how they will respond makes me cautious.', 'I feel curiosity and desire, but also fear of being judged or losing control of how I am perceived.', "A calm conversation, mutual respect, time to build trust, and knowing that 'no' will be accepted without pressure.", 'I notice it when I repeatedly check for messages or try to predict whether a relationship will work before we have talked openly.', 'A friendship that gradually faded has been hard to accept because I keep wondering whether I could have prevented it.', 'I appreciate mutual support, but I worry that depending on someone could make me vulnerable or that I might become responsible for too much.', 'I become guarded and look for signs that I might be hurt. It takes time for me to explain what bothered me directly.', "It could mean accepting that I cannot guarantee another person's choices, while communicating clearly, moving at a pace that feels safe, and protecting my boundaries."], 'meaning_beliefs_expansion': ['I am wondering what kind of work and contribution would feel meaningful rather than merely impressive to other people.', 'I find comfort in believing that learning from experience matters and that I do not need to understand everything immediately.', 'I feel unsettled and defensive at first, then curious if I give myself time to consider the evidence.', 'I feel it when I compare my life with people who seem to have a clear calling or when I worry that time is passing.', "I sometimes want to defend my position straight away, but I am trying to ask questions and understand the experiences behind the other person's view.", 'Learning about a different culture helped me see that many habits I considered universal are shaped by the environment I grew up in.', 'I sometimes expect myself to remain calm and accepting all the time, and then judge myself when I feel anger or fear.', 'It might feel lighter and more open. I could explore ideas without treating uncertainty as proof that I am lost.'], 'career_purpose_achievement': ['My main goal is to move into a role where I can combine technical learning with project work and communication.', 'I feel motivated by what I have learned, but anxious when I compare my current position with the career path I expected to have by now.', 'Success means doing useful work, earning a stable living, and having room for a life outside work. Some of my definition still comes from family and social expectations.', 'I sometimes tell myself I am behind. A more balanced view is that people have different starting points, resources, and timelines.', 'I feel engaged when the goal is clear, but nervous about being judged if the outcome is uncertain.', 'Part of me wants a prestigious title because I imagine it would prove that I am capable. That motivation feels exciting briefly but also exhausting.', 'I worry that I will choose the wrong direction or discover that I am not as capable as I hope, so I sometimes delay applying or sharing my work.', 'It would mean building skills, contributing to a team, earning enough to be independent, and choosing work that fits my values and energy.'], 'friendship_community': ['I enjoyed a group gathering but felt disappointed afterward because I did not manage to have the deeper conversations I had hoped for.', 'I feel curious but self-conscious, and I spend too much time wondering how to join a conversation.', 'I feel included when people ask follow-up questions, remember something I said, and make room for different opinions.', 'I often send extra explanations or offer to help, even when a simple honest conversation would be enough.', 'I can do it when I have a clear reason, but a casual invitation feels risky because I might interpret a decline as personal rejection.', 'I feel happy for them and sometimes envious or sad about my own progress. I am trying to let both feelings exist without judging myself.', 'I feel more natural in small groups built around a shared interest. In status-focused groups, I monitor myself and try to appear more successful.', 'I could message one person I enjoyed talking with and suggest a coffee, while accepting that their schedule or response is outside my control.'], 'subconscious_surrender': ['A recurring concern is that I am falling behind in life. It often returns when I am tired or have spent too much time comparing myself with others.', 'At first I feel restless, then worries about the future and a sense of loneliness tend to surface.', 'I usually distract myself with my phone or work. Sometimes I can pause, name the feeling, and notice where it appears in my body.', 'I sometimes avoid contacting someone I care about because I fear rejection and do not want to experience the disappointment.', 'I try to control how others perceive me and whether plans will work out, even though their reactions and many circumstances are not mine to decide.', 'It can be restorative when I choose it deliberately, but uncomfortable when I am alone because I feel excluded or uncertain about my future.', 'I find it difficult to release the expectation that I should already have achieved certain milestones by this age.', 'It would mean admitting that I feel worried and lonely today without calling myself a failure, then choosing one kind and practical next step.']}

# Backward-compatible aliases for previous life-area names.
LIFE_AREA_ALIASES = {
    "work": "work_routine_wellbeing",
    "housing": "family_security",
    "wohnsituation": "family_security",
    "self & identity": "self_identity",
    "self-worth & resources": "self_worth_resources",
    "communication & mind": "communication_mind",
    "family & inner security": "family_security",
    "creativity, joy & romance": "creativity_joy_romance",
    "work, routine & wellbeing": "work_routine_wellbeing",
    "relationships & partnership": "relationships_partnership",
    "intimacy, loss & transformation": "intimacy_loss_transformation",
    "meaning, beliefs & expansion": "meaning_beliefs_expansion",
    "career, purpose & achievement": "career_purpose_achievement",
    "friendship & community": "friendship_community",
    "subconscious & surrender": "subconscious_surrender",
}


# UI labels can change without changing the internal keys used by ai_assessment.py.
PROMPT_DISPLAY_NAMES = {
    "baseline": "Prompt A: Context-Based",
    "priority_label": "Prompt B: Priority-Based & Label-Based",
}

PROMPT_DESCRIPTIONS = {
    "baseline": (
        "Assesses the answers in their context, prioritizing the user's own evidence, "
        "emotional patterns, and a concise, nonjudgmental interpretation."
    ),
    "priority_label": (
        "Applies explicit priorities for evidence, safety, emotional classification, "
        "demographic context, and consistent label-based output."
    ),
}


router = APIRouter(prefix="/api/anamnesis", tags=["Anamnesis"])


def format_employment_status(value):
    """'unemployed' → 'Unemployed'; free text after 'Other:' keeps the user's own spelling."""
    text = str(value or "")
    if text.lower().startswith("other:"):
        return "Other: " + text.split(":", 1)[1].strip()
    return text.replace("_", " ").title()


def escape_html(value):
    return escape(str(value if value is not None else ""), quote=True)


def normalize_life_area(value):
    value = (value or "").strip().lower()
    key = LIFE_AREA_ALIASES.get(value, value.replace(" ", "_"))
    if key not in LIFE_AREAS and key in SERVICE_LIFE_AREAS:
        # Older service-level areas are retained only as aliases.
        key = LIFE_AREA_ALIASES.get(key, key)
    if key not in LIFE_AREAS:
        raise ValueError("Please select a valid life area.")
    return key


def ensure_life_area(cursor, key):
    """Ensure the selected life area exists without changing the schema."""
    display_name = LIFE_AREAS[key]["name"]
    cursor.execute("SELECT id FROM life_areas WHERE name = ? LIMIT 1", (display_name,))
    row = cursor.fetchone()
    if row:
        return row[0]

    # Reuse an older database row for Work/Housing where applicable.
    legacy_names = {
        "work_routine_wellbeing": ("Work",),
        "family_security": ("Housing", "Wohnsituation"),
    }.get(key, ())
    for legacy_name in legacy_names:
        cursor.execute("SELECT id FROM life_areas WHERE name = ? LIMIT 1", (legacy_name,))
        row = cursor.fetchone()
        if row:
            return row[0]

    # Add the row only if this life area is not yet in the table.
    description = LIFE_AREAS[key]["description"]
    columns = {
        row[1]
        for row in cursor.execute("PRAGMA table_info(life_areas)").fetchall()
    }
    if "description" in columns:
        cursor.execute(
            "INSERT INTO life_areas (name, description) VALUES (?, ?)",
            (display_name, description),
        )
    else:
        cursor.execute("INSERT INTO life_areas (name) VALUES (?)", (display_name,))
    return cursor.lastrowid


# ---------------------------------------------------------------------------
# Visual design: Map of Consciousness (David R. Hawkins)
# ---------------------------------------------------------------------------
# Color bands follow the map: red (Shame–Grief) → orange (Fear–Anger)
# → yellow (Pride/Courage) → green (Neutrality–Acceptance)
# → blue (Reason/Love) → indigo (Joy/Peace) → violet (Enlightenment).
BAND_COLORS = {
    "violet": "#5b2a9e",
    "indigo": "#2340b8",
    "blue": "#3d7fdc",
    "green": "#2e9a62",
    "yellow": "#e9c51e",
    "orange": "#ef8a1d",
    "red": "#d42c2c",
}

# Hawkins reference value per state name (used for the feedback form and comparison).
CONSCIOUSNESS_LEVEL_BY_NAME = {
    "Shame": 20, "Guilt": 30, "Apathy": 50, "Grief": 75, "Fear": 100, "Desire": 125,
    "Anger": 150, "Pride": 175, "Courage": 200, "Neutrality": 250, "Willingness": 310,
    "Acceptance": 350, "Reason": 400, "Love": 500, "Joy": 540, "Peace": 600,
}

# (threshold, level, scale label, emotion, band) — ordered from top to bottom.
CONSCIOUSNESS_MAP = [
    (700, "Enlightenment", "700–1000", "Ineffable", "violet"),
    (600, "Peace", "600", "Bliss", "indigo"),
    (540, "Joy", "540", "Serenity", "indigo"),
    (500, "Love", "500", "Reverence", "blue"),
    (400, "Reason", "400", "Understanding", "blue"),
    (350, "Acceptance", "350", "Forgiveness", "green"),
    (310, "Willingness", "310", "Optimism", "green"),
    (250, "Neutrality", "250", "Trust", "green"),
    (200, "Courage", "200", "Affirmation", "yellow"),
    (175, "Pride", "175", "Scorn", "yellow"),
    (150, "Anger", "150", "Hate", "orange"),
    (125, "Desire", "125", "Craving", "orange"),
    (100, "Fear", "100", "Anxiety", "orange"),
    (75, "Grief", "75", "Regret", "red"),
    (50, "Apathy", "50", "Despair", "red"),
    (30, "Guilt", "30", "Blame", "red"),
    (20, "Shame", "20", "Humiliation", "red"),
]

PAGE_CSS = """
:root{
  --ink:#1e1b2e; --muted:#5f5b74; --bg:#f6f4fa; --card:#ffffff; --line:#e3dfec;
  --violet:#5b2a9e; --indigo:#2340b8; --blue:#3d7fdc; --green:#2e9a62;
  --yellow:#e9c51e; --orange:#ef8a1d; --red:#d42c2c;
  --spectrum-v:linear-gradient(180deg,var(--violet) 0%,var(--indigo) 14%,var(--blue) 28%,
    var(--green) 44%,var(--yellow) 56%,var(--orange) 72%,var(--red) 100%);
  --spectrum-h:linear-gradient(90deg,var(--red),var(--orange),var(--yellow),
    var(--green),var(--blue),var(--indigo),var(--violet));
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:
  radial-gradient(1200px 500px at 100% -10%,rgba(91,42,158,.08),transparent 60%),
  radial-gradient(900px 400px at -10% 110%,rgba(46,154,98,.07),transparent 60%),var(--bg);
  color:var(--ink);font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;min-height:100vh}
/* Vertical spectrum on the left edge, like the arrows on the map */
body::before{content:"";position:fixed;left:0;top:0;bottom:0;width:7px;background:var(--spectrum-v);z-index:50}
.wrap{max-width:920px;margin:0 auto;padding:0 24px 72px}
h1,h2,h3{font-family:Georgia,"Times New Roman",serif;line-height:1.25;color:var(--ink);font-weight:600}
h1{font-size:clamp(1.8rem,4vw,2.6rem);margin:.2em 0 .25em;letter-spacing:-.01em}
h2{font-size:1.32rem;margin:0 0 14px;display:flex;align-items:center;gap:12px}
h3{font-size:1.04rem;margin:0 0 8px}
a{color:var(--indigo)}

/* Header */
.hero{padding:46px 0 0;margin-bottom:26px}
.hero::after{content:"";display:block;height:5px;border-radius:5px;background:var(--spectrum-h);margin-top:24px;
  box-shadow:0 4px 18px rgba(91,42,158,.18)}
.brand{font-size:.76rem;letter-spacing:.22em;text-transform:uppercase;color:var(--muted);font-weight:700}
.hero p{margin:0;color:var(--muted);max-width:640px}

/* Cards */
.panel,.intro{background:var(--card);border:1px solid var(--line);border-top:4px solid var(--tone,var(--line));
  border-radius:16px;padding:22px 26px;margin:20px 0;
  box-shadow:0 1px 2px rgba(30,27,46,.04),0 10px 28px rgba(30,27,46,.06)}
.intro{background:linear-gradient(135deg,#fff 0%,#f2edfb 100%);border-top-color:var(--violet)}
.intro p{margin:.35em 0}
.tone-red{--tone:var(--red)} .tone-orange{--tone:var(--orange)} .tone-yellow{--tone:var(--yellow)}
.tone-green{--tone:var(--green)} .tone-blue{--tone:var(--blue)} .tone-indigo{--tone:var(--indigo)}
.tone-violet{--tone:var(--violet)}
.step{display:inline-grid;place-items:center;width:34px;height:34px;border-radius:50%;flex:none;
  background:var(--tone,var(--violet));color:#fff;font:700 .95rem system-ui,sans-serif;
  box-shadow:0 3px 10px rgba(0,0,0,.15)}
.tone-yellow .step{color:#3b3100}

/* Forms */
.field{margin:16px 0}
label{display:block;font-weight:600;margin-bottom:6px}
input,select,textarea{width:100%;padding:11px 13px;font:inherit;color:var(--ink);background:#fcfbfe;
  border:1px solid #cfc9dd;border-radius:10px;transition:border-color .15s,box-shadow .15s,background .15s}
input:hover,select:hover,textarea:hover{border-color:#a9a1c0}
input:focus,select:focus,textarea:focus{outline:none;background:#fff;border-color:var(--tone,var(--violet));
  box-shadow:0 0 0 4px rgba(91,42,158,.14)}
textarea{min-height:110px;resize:vertical}
.grid-2{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:0 20px}
.example{color:var(--muted);font-size:.86em;margin-top:6px}
.other-field{margin:10px 0 0}
.other-field[hidden]{display:none}
.area-desc{margin:4px 0 0;padding:12px 16px;border-radius:10px;background:#f7fbf9;border-left:4px solid var(--tone)}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.chip{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.85em;font-weight:600;
  background:#fff;border:1px solid var(--line);color:var(--muted)}
.question{padding:16px 18px;margin:14px 0;border:1px solid var(--line);border-radius:12px;background:#fcfbfe}
.question label{display:flex;gap:12px;align-items:flex-start;font-weight:600}
.qnum{display:inline-grid;place-items:center;flex:none;width:26px;height:26px;border-radius:8px;
  background:var(--tone,var(--violet));color:#fff;font-size:.82em;margin-top:1px}
.question p{white-space:pre-wrap;margin:6px 0 8px 38px}
.question small{margin-left:38px}

/* Buttons */
button,.button{display:inline-flex;align-items:center;gap:8px;padding:12px 24px;margin:10px 10px 10px 0;
  font:600 1rem system-ui,sans-serif;color:#fff;text-decoration:none;cursor:pointer;border:0;border-radius:999px;
  background:linear-gradient(135deg,var(--green) 0%,var(--blue) 55%,var(--indigo) 100%);
  box-shadow:0 6px 18px rgba(35,64,184,.25);transition:transform .15s,box-shadow .15s,filter .15s}
button:hover,.button:hover{transform:translateY(-1px);box-shadow:0 10px 24px rgba(35,64,184,.32);filter:saturate(1.1)}
button:focus-visible,.button:focus-visible{outline:3px solid var(--violet);outline-offset:3px}
.button.secondary{background:#fff;color:var(--ink);border:1px solid #cfc9dd;box-shadow:none}
.button.secondary:hover{border-color:var(--violet);box-shadow:0 6px 16px rgba(30,27,46,.08)}
.actions{margin-top:26px}

small,.muted{color:var(--muted)}
.evidence{padding-left:0;list-style:none;margin:0}
.evidence li{position:relative;padding:10px 14px 10px 36px;margin-bottom:8px;border-radius:10px;background:#f8f6fc}
.evidence li::before{content:"";position:absolute;left:14px;top:18px;width:9px;height:9px;border-radius:50%;
  background:var(--tone,var(--violet))}
.panel ul{padding-left:20px} .panel li{margin-bottom:8px}

/* Profile summary */
.profile{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:0}
.profile div{padding:10px 14px;border-radius:10px;background:#f8f6fc}
.profile dt{font-size:.78em;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:700}
.profile dd{margin:2px 0 0;font-weight:600}

/* Metrics */
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}
.metric{padding:10px 14px;border-radius:10px;background:#f8f6fc;border:0}
.metric strong{display:block;font-size:.78em;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}

/* Prompt selection */
.prompt-options{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-top:10px}
.prompt-option{position:relative;display:block;border:1.5px solid var(--line);border-radius:12px;padding:16px;
  cursor:pointer;background:#fff;font-weight:600;transition:border-color .15s,box-shadow .15s}
.prompt-option:hover,.prompt-option:focus-within{border-color:var(--blue);box-shadow:0 6px 18px rgba(61,127,220,.14)}
.prompt-option:has(input:checked){border-color:var(--indigo);background:linear-gradient(135deg,#fff,#f1f3fd)}
.prompt-option input{width:auto;margin-right:8px;accent-color:var(--indigo)}
.prompt-option .prompt-description{display:block;font-weight:normal;color:var(--muted);margin:8px 0 0 24px}
.prompt-tooltip{display:none;position:absolute;z-index:20;top:100%;left:0;width:min(680px,85vw);max-height:340px;
  overflow:auto;white-space:normal;background:#fff;border:1px solid var(--line);border-radius:12px;
  box-shadow:0 14px 40px rgba(30,27,46,.18);padding:16px;margin-top:6px;color:var(--ink);font-weight:normal}
.prompt-option:hover .prompt-tooltip,.prompt-option:focus-within .prompt-tooltip{display:block}
.model-options{grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}
.badges{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 0 24px}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.76em;font-weight:600;
  background:#f1eff7;color:var(--muted);border:1px solid var(--line)}
.badge.provider{background:#eef2fd;color:var(--indigo);border-color:#d6defa;margin-left:4px;vertical-align:1px}
.prompt-tooltip pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.45 ui-monospace,Menlo,monospace;margin:8px 0 0}

/* Result: level summary */
.level-hero{display:flex;gap:26px;align-items:center;flex-wrap:wrap;padding:26px 28px;margin:20px 0;border-radius:20px;
  color:#fff;background:linear-gradient(135deg,var(--band) 0%,color-mix(in srgb,var(--band) 70%,#1e1b2e) 100%);
  box-shadow:0 14px 36px color-mix(in srgb,var(--band) 35%,transparent)}
.level-hero.light{color:#2b2400}
.level-num{font:700 clamp(3rem,9vw,4.6rem)/1 Georgia,serif;min-width:150px;text-align:center;
  padding:18px 10px;border-radius:16px;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.3)}
.level-num small{display:block;font:600 .7rem system-ui,sans-serif;letter-spacing:.18em;text-transform:uppercase;
  color:inherit;opacity:.85;margin-top:8px}
.level-body{flex:1;min-width:240px}
.level-body .brand{color:inherit;opacity:.8}
.level-body h2{color:inherit;font-size:1.9rem;margin:4px 0 6px}
.level-body p{margin:4px 0}
.meter{height:9px;border-radius:9px;background:rgba(255,255,255,.28);overflow:hidden;margin:12px 0 4px;max-width:360px}
.meter span{display:block;height:100%;border-radius:9px;background:#fff}

/* Result: map of consciousness */
.map{display:flex;flex-direction:column;gap:3px;margin-top:6px}
.map-row{display:grid;grid-template-columns:1.4fr .8fr 1.2fr;gap:10px;align-items:center;padding:7px 16px;
  border-radius:8px;color:#fff;background:var(--band);font-size:.93em;opacity:.55;transition:opacity .2s}
.map-row.light{color:#3b3100}
.map-row span:nth-child(2){text-align:center;font-variant-numeric:tabular-nums;font-weight:700}
.map-row span:last-child{text-align:right}
.map-row.current{opacity:1;padding:13px 16px;font-size:1.02em;font-weight:700;transform:scale(1.02);
  box-shadow:0 0 0 3px #fff,0 0 0 5px var(--band),0 10px 26px rgba(0,0,0,.18);margin:6px 0}
.map-row.current span:first-child::before{content:"\\25B6\\00A0 "}
.map:hover .map-row{opacity:.85}
.map-divider{position:relative;margin:7px 0;border-top:2px dashed var(--ink);height:0}
.map-divider span{position:absolute;right:0;top:-12px;background:var(--card);padding:0 8px;font-size:.72em;
  font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
.map-legend{display:flex;justify-content:space-between;font-size:.8em;color:var(--muted);margin:8px 2px 0}

/* Feedback on the result */
.fit-question{border:0;padding:0;margin:18px 0}
.fit-question legend{font-weight:600;margin-bottom:10px;padding:0}
.choice-row{display:flex;flex-wrap:wrap;gap:8px}
.choice{position:relative;margin:0;font-weight:600}
.choice input{position:absolute;opacity:0;width:1px;height:1px}
.choice span{display:inline-block;padding:8px 18px;border-radius:999px;border:1.5px solid #cfc9dd;background:#fff;
  cursor:pointer;transition:all .15s;font-size:.95em}
.choice:hover span{border-color:var(--violet)}
.choice input:focus-visible + span{outline:3px solid var(--violet);outline-offset:2px}
.choice input[value="yes"]:checked + span{background:var(--green);border-color:var(--green);color:#fff}
.choice input[value="partly"]:checked + span{background:var(--yellow);border-color:var(--yellow);color:#3b3100}
.choice input[value="no"]:checked + span{background:var(--orange);border-color:var(--orange);color:#fff}
.refine-box{margin-top:18px;padding:16px 18px;border-radius:12px;background:#f8f6fc;border-left:4px solid var(--violet)}
.refine-box[hidden]{display:none}
.compare{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:10px}
.compare-item{flex:1;min-width:180px;padding:14px 18px;border-radius:14px;background:var(--band);color:#fff}
.compare-item.light{color:#3b3100}
.compare-item small{display:block;color:inherit;opacity:.85;font-size:.75em;letter-spacing:.12em;text-transform:uppercase;font-weight:700}
.compare-item strong{font:600 1.3rem Georgia,serif}
.compare-arrow{font-size:1.6rem;color:var(--muted)}

/* Map: potentials and the way up */
.map-tag{font-style:normal;font-size:.72em;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  margin-left:10px;padding:2px 8px;border-radius:999px;background:rgba(255,255,255,.25);vertical-align:1px}
.map-row.potential{opacity:1;font-weight:700;outline:2px dashed var(--ink);outline-offset:2px;margin:3px 0;
  animation:pulse 2.6s ease-in-out infinite}
.map-row.on-path{opacity:.8;box-shadow:inset 6px 0 0 rgba(255,255,255,.55)}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 color-mix(in srgb,var(--band) 0%,transparent)}
  50%{box-shadow:0 0 0 6px color-mix(in srgb,var(--band) 25%,transparent)}}
@media (prefers-reduced-motion:reduce){.map-row.potential{animation:none}}

/* Growth potentials */
.growth-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.growth-card{border:1px solid var(--line);border-radius:14px;padding:16px 18px;
  background:linear-gradient(180deg,color-mix(in srgb,var(--to) 9%,#fff),#fff 60%)}
.growth-head{display:flex;align-items:center;gap:10px;margin-bottom:12px}
.growth-chip{padding:6px 12px;border-radius:999px;font-weight:700;font-size:.9em;color:#fff;white-space:nowrap}
.growth-chip.light{color:#3b3100}
.growth-chip.from{background:var(--from)} .growth-chip.to{background:var(--to)}
.growth-arrow{flex:1;height:4px;min-width:30px;border-radius:4px;position:relative;
  background:linear-gradient(90deg,var(--from),var(--to))}
.growth-arrow::after{content:"";position:absolute;right:-2px;top:-5px;border:7px solid transparent;
  border-left:10px solid var(--to);border-right:0}
.seed{font-size:.93em;margin:0 0 12px;padding:8px 12px;border-radius:8px;background:#f8f6fc}
/* Staircase: each step a little higher and closer to the target color */
.stairs{list-style:none;padding:0;margin:0;display:flex;flex-direction:column-reverse;gap:6px}
.stairs li{display:flex;gap:10px;align-items:flex-start;margin-left:calc(var(--i) * 22px);padding:9px 12px;
  border-radius:10px;font-size:.92em;border-left:5px solid color-mix(in srgb,var(--to) var(--mix),var(--from));
  background:color-mix(in srgb,color-mix(in srgb,var(--to) var(--mix),var(--from)) 10%,#fff);margin-bottom:0}
.stair-num{flex:none;display:inline-grid;place-items:center;width:22px;height:22px;border-radius:50%;
  font-size:.8em;font-weight:700;color:#fff;background:color-mix(in srgb,var(--to) var(--mix),var(--from))}

/* Recommendations as a path */
.rec-path{list-style:none;margin:8px 0 0;padding:0 0 0 6px;position:relative}
.rec-path::before{content:"";position:absolute;left:21px;top:16px;bottom:16px;width:4px;border-radius:4px;
  background:linear-gradient(180deg,var(--from),var(--to))}
.rec-path li{position:relative;display:flex;gap:16px;align-items:flex-start;margin:0 0 14px}
.path-node{position:relative;z-index:1;flex:none;display:inline-grid;place-items:center;width:34px;height:34px;
  border-radius:50%;background:#fff;border:3px solid var(--to);font-weight:700;color:var(--ink);
  box-shadow:0 3px 10px rgba(30,27,46,.12)}
.rec-path li:first-child .path-node{border-color:var(--from)}
.path-card{flex:1;padding:10px 14px;border-radius:12px;background:#f8f6fc;border:1px solid var(--line)}
.path-card p{margin:0 0 6px}
.path-card strong{color:var(--ink);font-weight:700;background:linear-gradient(transparent 62%,color-mix(in srgb,var(--to) 22%,transparent) 62%)}
.path-card .badge{margin:0}
.rec-path:has(> li:only-child)::before{display:none}

/* Optional addition (Q9) with topic suggestions */
.extra-question{border:1.5px dashed color-mix(in srgb,var(--violet) 45%,#fff);background:#fbf9fe}
.extra-question .qnum{background:var(--violet)}
.optional{font-style:normal;font-weight:600;font-size:.75em;color:var(--muted);margin-left:6px;
  text-transform:uppercase;letter-spacing:.08em}
.topic-suggest{margin:4px 0 10px 38px}
.topic-head{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.button.small{padding:6px 14px;font-size:.85em;margin:0}
.button.small:disabled{opacity:.55;cursor:wait;transform:none}
.topic-chips{min-height:8px}
.topic-chip{margin:0;padding:6px 14px;border-radius:999px;font:600 .88em system-ui,sans-serif;color:var(--indigo);
  background:#fff;border:1.5px solid #d6defa;box-shadow:none;cursor:pointer}
.topic-chip:hover{transform:none;border-color:var(--indigo);background:#f1f3fd;box-shadow:none;filter:none}
.topic-chip.used{color:var(--green);border-color:color-mix(in srgb,var(--green) 40%,#fff);background:#f2faf5}
.chip-skeleton{display:inline-block;width:120px;height:30px;border-radius:999px;
  background:linear-gradient(90deg,#eeeaf5,#f8f6fc,#eeeaf5);background-size:200% 100%;animation:shimmer 1.2s infinite}
@keyframes shimmer{to{background-position:-200% 0}}

@media (max-width:600px){
  .wrap{padding:0 16px 56px}
  .panel,.intro{padding:18px}
  .map-row{grid-template-columns:1.2fr .6fr;font-size:.88em}
  .map-row span:last-child{display:none}
  .question p,.question small,.topic-suggest{margin-left:0}
}
"""


def hero(title, subtitle=""):
    subtitle_html = f"<p>{escape_html(subtitle)}</p>" if subtitle else ""
    return f"""<header class="hero">
<div class="brand">Letting Go AI · Map of Consciousness</div>
<h1>{escape_html(title)}</h1>
{subtitle_html}
</header>"""


def map_index(level, state=None):
    """Return the index of the matching map row (by numeric level, else by name)."""
    try:
        value = float(level)
        for index, row in enumerate(CONSCIOUSNESS_MAP):
            if value >= row[0]:
                return index
        return len(CONSCIOUSNESS_MAP) - 1
    except (TypeError, ValueError):
        pass
    for candidate in (level, state):
        name = str(candidate or "").strip().lower()
        for index, row in enumerate(CONSCIOUSNESS_MAP):
            if row[1].lower() == name:
                return index
    return None


def render_consciousness_map(current_index, potential_indices=()):
    """
    The 17 levels of the map. The current level is highlighted, growth
    potentials are marked, and the rows on the way up form a dotted path.
    """
    potential_indices = set(i for i in potential_indices if i is not None)
    top = min(potential_indices) if potential_indices else None
    rows = []
    for index, (threshold, name, scale, emotion, band) in enumerate(CONSCIOUSNESS_MAP):
        if threshold == 175:
            rows.append('<div class="map-divider" aria-hidden="true"><span>200 · Power ↑ / Force ↓</span></div>')
        classes = ["map-row"]
        if band == "yellow":
            classes.append("light")
        label = ""
        if index == current_index:
            classes.append("current")
            label = '<em class="map-tag">You are here</em>'
        elif index in potential_indices:
            classes.append("potential")
            label = '<em class="map-tag">↑ Potential</em>'
        elif top is not None and current_index is not None and top < index < current_index:
            classes.append("on-path")
        current_attr = ' aria-current="true"' if index == current_index else ""
        rows.append(
            f'<div class="{" ".join(classes)}" style="--band:{BAND_COLORS[band]}"{current_attr}>'
            f"<span>{escape_html(name)}{label}</span><span>{escape_html(scale)}</span>"
            f"<span>{escape_html(emotion)}</span></div>"
        )
    return f"""<div class="map">{"".join(rows)}</div>
<div class="map-legend"><span>Level</span><span>Scale</span><span>Emotion</span></div>"""


def band_for_state(state):
    """Map color band for a state name (e.g. 'Fear' → orange)."""
    index = map_index(CONSCIOUSNESS_LEVEL_BY_NAME.get(state), state)
    return CONSCIOUSNESS_MAP[index][4] if index is not None else "violet"


def render_growth_panel(state, potentials):
    """Current state → potentials, each with a staircase of small steps."""
    if not potentials:
        return ""
    from_band = band_for_state(state)
    from_color = BAND_COLORS[from_band]
    cards = []
    for potential in potentials:
        target = potential.get("state", "")
        to_band = band_for_state(target)
        to_color = BAND_COLORS[to_band]
        steps = potential.get("steps") or []
        level = CONSCIOUSNESS_LEVEL_BY_NAME.get(target, potential.get("consciousness_level", ""))
        if steps:
            total = len(steps)
            stairs = "".join(
                f'<li style="--i:{i};--mix:{round((i + 1) / (total + 1) * 100)}%">'
                f'<span class="stair-num">{i + 1}</span><span>{escape_html(step)}</span></li>'
                for i, step in enumerate(steps)
            )
            stairs_html = f'<ol class="stairs">{stairs}</ol>'
        else:
            stairs_html = '<p class="muted">The next level on the scale. Run the assessment again or add a refinement to get concrete steps.</p>'
        evidence = potential.get("evidence", "")
        evidence_html = f'<p class="seed"><strong>Seed in your answers:</strong> {escape_html(evidence)}</p>' if evidence else ""
        light = " light" if to_band == "yellow" else ""
        cards.append(f"""<article class="growth-card" style="--from:{from_color};--to:{to_color}">
<header class="growth-head">
<span class="growth-chip from{' light' if from_band == 'yellow' else ''}">{escape_html(state)} · {escape_html(CONSCIOUSNESS_LEVEL_BY_NAME.get(state, ''))}</span>
<span class="growth-arrow" aria-hidden="true"></span>
<span class="growth-chip to{light}">{escape_html(target)} · {escape_html(level)}</span>
</header>
{evidence_html}
{stairs_html}
</article>""")
    return f"""<div class="panel tone-{band_for_state(potentials[-1].get('state', ''))}"><h2>Your growth potentials</h2>
<p class="muted">Levels above your current state for which your answers already show a seed. They are possibilities, not targets you have to reach.</p>
<div class="growth-grid">{"".join(cards)}</div>
</div>"""


import re as _re

# Words that start a time/condition clause ("After the step, …"): the action follows it.
_LEADING_CONDITIONS = (
    "after", "before", "when", "whenever", "if", "once", "while", "during", "as soon as",
    "each time", "every time", "next time", "in", "at", "for",
)
_CLAUSE_SPLIT = _re.compile(r"(\s+[—–-]\s+|[,;:.!?](?:\s+|$))")


def emphasize_action(text):
    """
    Return HTML in which the key action step of a recommendation is bold.
    1. If the text already marks steps with **…** (e.g. from the RAG prompt), use those.
    2. Otherwise bold the main imperative clause: the first clause, or the clause
       after a leading condition such as "After the step, …".
    """
    raw = str(text or "").strip()
    if not raw:
        return ""
    if "**" in raw:
        parts = raw.split("**")
        return "".join(
            f"<strong>{escape_html(part)}</strong>" if i % 2 else escape_html(part)
            for i, part in enumerate(parts)
        )

    pieces = _CLAUSE_SPLIT.split(raw)  # [clause, sep, clause, sep, ...]
    clauses = pieces[0::2]
    target = 0
    first = clauses[0].strip().lower()
    if len(clauses) > 1 and any(first == w or first.startswith(w + " ") for w in _LEADING_CONDITIONS):
        target = 1
    clause = clauses[target]
    if not clause.strip():
        return escape_html(raw)

    # Very long clauses: bold only the first eight words.
    words = clause.split(" ")
    if len(clause) > 100 and len(words) > 8:
        bold, rest = " ".join(words[:8]), " " + " ".join(words[8:])
    else:
        bold, rest = clause, ""

    html_parts = []
    for i, piece in enumerate(pieces):
        if i == target * 2:
            html_parts.append(f"<strong>{escape_html(bold)}</strong>{escape_html(rest)}")
        else:
            html_parts.append(escape_html(piece))
    return "".join(html_parts)


def render_recommendation_path(items, from_color, to_color):
    """Recommendations as numbered stepping stones on a path in the map colors."""
    if not items:
        return "<p>No recommendations were returned.</p>"
    nodes = []
    for i, (text, source_html) in enumerate(items):
        nodes.append(
            f'<li><span class="path-node">{i + 1}</span>'
            f'<div class="path-card"><p>{text}</p>{source_html}</div></li>'
        )
    return f'<ol class="rec-path" style="--from:{from_color};--to:{to_color}">{"".join(nodes)}</ol>'


def page(title, body):
    return HTMLResponse(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape_html(title)}</title>
<style>{PAGE_CSS}</style>
</head><body><main class="wrap">{body}</main></body></html>""")


FIT_CHOICES = [("yes", "Fits"), ("partly", "Partly"), ("no", "Does not fit")]
FIT_LABELS = dict(FIT_CHOICES)


def previous_assessment_payload(assessment):
    """The parts of the first assessment that the refinement round needs."""
    return {
        "primary_emotional_state": assessment.get("primary_emotional_state"),
        "secondary_emotional_states": assessment.get("secondary_emotional_states", []),
        "consciousness_level": assessment.get("consciousness_level"),
        "confidence": assessment.get("confidence"),
        "main_evidence": assessment.get("main_evidence", []),
        "explanation": assessment.get("explanation", ""),
        "growth_potentials": assessment.get("growth_potentials", []),
    }


def render_fit_question(name, question_html):
    choices = "".join(
        f'<label class="choice"><input type="radio" name="{name}" value="{value}" required>'
        f"<span>{escape_html(label)}</span></label>"
        for value, label in FIT_CHOICES
    )
    return f"""<fieldset class="fit-question">
<legend>{question_html}</legend>
<div class="choice-row">{choices}</div>
</fieldset>"""


def render_feedback_form(conversation_id, assessment, model, prompt_version):
    state = assessment["primary_emotional_state"]
    secondary = assessment.get("secondary_emotional_states") or []
    secondary_html = (
        ("the secondary state <strong>" if len(secondary) == 1 else "the secondary states <strong>")
        + escape_html(", ".join(secondary)) + "</strong>"
        if secondary
        else "that <strong>no secondary states</strong> were named"
    )
    state_options = '<option value="">Not sure / keep it open</option>' + "".join(
        f'<option value="{escape_html(s)}">{escape_html(s)} ({level})</option>'
        for s, level in ((s, CONSCIOUSNESS_LEVEL_BY_NAME.get(s, "")) for s in EMOTIONAL_STATES)
        if s != state
    )
    model_label = OPENAI_MODELS.get(model, model)
    if refine_assessment is None:
        return (
            '<div class="panel tone-violet"><h2>Does this result match your experience?</h2>'
            '<p class="muted">The refinement round needs the updated ai_assessment.py.</p></div>'
        )
    return f"""<form class="panel tone-violet feedback" id="feedback" action="/api/anamnesis/refine" method="post">
<h2><span class="step">?</span>Does this result match your experience?</h2>
<p class="muted">A few short questions. If something does not fit, you can add what is missing.
Your feedback is then assessed together with your eight answers by the same model
(<strong>{escape_html(model_label)}</strong>) for a final result.</p>
<input type="hidden" name="conversation_id" value="{conversation_id}">
<input type="hidden" name="model" value="{escape_html(model)}">
<input type="hidden" name="prompt_version" value="{escape_html(prompt_version)}">
<input type="hidden" name="previous_assessment" value="{escape_html(json.dumps(previous_assessment_payload(assessment), ensure_ascii=False))}">
{render_fit_question("fit_primary", f"1. Does <strong>{escape_html(state)}</strong> describe how you currently feel in this life area?")}
{render_fit_question("fit_secondary", f"2. Does it fit that the assessment names {secondary_html}?")}
{render_fit_question("fit_explanation", "3. Do you recognise yourself in the explanation and the evidence?")}
<div class="refine-box" id="refine_box" hidden>
<div class="field"><label for="suggested_state">Which state feels closer to you? (optional)</label>
<select id="suggested_state" name="suggested_state">{state_options}</select></div>
<div class="field"><label for="refinement_text">What is missing or different? Describe it in your own words.</label>
<textarea id="refinement_text" name="refinement_text" maxlength="2000"
placeholder="e.g. The fear is there, but more and more I am actually taking steps despite it — last week I applied for two positions."></textarea>
<div class="example">This text is added to your anamnesis as an additional answer for the final assessment.</div></div>
</div>
<button type="submit" id="feedback_submit">Confirm result ✓</button>
</form>
<script>
(function () {{
  const form = document.getElementById("feedback");
  const box = document.getElementById("refine_box");
  const text = document.getElementById("refinement_text");
  const button = document.getElementById("feedback_submit");
  function update() {{
    const values = ["fit_primary", "fit_secondary", "fit_explanation"].map((name) => {{
      const checked = form.querySelector(`input[name="${{name}}"]:checked`);
      return checked ? checked.value : null;
    }});
    const needsRefinement = values.some((v) => v === "partly" || v === "no");
    box.hidden = !needsRefinement;
    text.required = needsRefinement;
    button.textContent = needsRefinement ? "Refine assessment →" : "Confirm result ✓";
  }}
  form.addEventListener("change", update);
  update();
}})();
</script>"""


def render_comparison(previous, final, feedback):
    feedback = feedback or {}
    prev_state = previous.get("primary_emotional_state", "")
    final_state = final.get("primary_emotional_state", "")

    def chip(label, state):
        index = map_index(CONSCIOUSNESS_LEVEL_BY_NAME.get(state), state)
        band = CONSCIOUSNESS_MAP[index][4] if index is not None else "violet"
        light = " light" if band == "yellow" else ""
        return (
            f'<div class="compare-item{light}" style="--band:{BAND_COLORS[band]}">'
            f"<small>{escape_html(label)}</small><strong>{escape_html(state)} · "
            f"{escape_html(CONSCIOUSNESS_LEVEL_BY_NAME.get(state, ''))}</strong></div>"
        )

    if feedback.get("confirmed"):
        status = "You confirmed the first assessment."
    elif prev_state == final_state:
        status = "After your feedback, the model kept the primary state and refined the details."
    else:
        status = "After your feedback, the model changed the primary state."

    rows = [
        ("Primary state", FIT_LABELS.get(feedback.get("fit_primary"), "—")),
        ("Secondary states", FIT_LABELS.get(feedback.get("fit_secondary"), "—")),
        ("Explanation and evidence", FIT_LABELS.get(feedback.get("fit_explanation"), "—")),
    ]
    if feedback.get("suggested_state"):
        rows.append(("State that feels closer", feedback["suggested_state"]))
    rows_html = "".join(
        f"<div><dt>{escape_html(label)}</dt><dd>{escape_html(value)}</dd></div>" for label, value in rows
    )
    text = (feedback.get("refinement_text") or "").strip()
    text_html = (
        f'<div class="question"><h3>Your refinement</h3><p style="margin-left:0">{escape_html(text)}</p></div>'
        if text
        else ""
    )
    return f"""<div class="panel tone-violet"><h2>From first to final assessment</h2>
<div class="compare">{chip("First assessment", prev_state)}<span class="compare-arrow" aria-hidden="true">→</span>{chip("Final assessment", final_state)}</div>
<p class="muted">{escape_html(status)}</p>
<dl class="profile">{rows_html}</dl>
{text_html}
</div>"""


def load_additional_notes(conversation_id):
    """The optional Q9 text of an anamnesis, or '' if there is none."""
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """SELECT content FROM messages
               WHERE conversation_id = ? AND role = 'user' AND question_id = ?
               LIMIT 1""",
            (conversation_id, ADDITIONAL_QUESTION_ID),
        )
        row = cursor.fetchone()
        return str(row[0]).strip() if row and row[0] else ""
    except Exception:
        return ""
    finally:
        connection.close()


def load_anamnesis(conversation_id):
    """Return (conversation_row, answers) or (None, error_page)."""
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """SELECT c.id, c.user_id, la.name,
                      u.age, u.gender, u.occupation, u.employment_status,
                      u.education, u.relationship_status
               FROM conversations c
               JOIN users u ON u.id = c.user_id
               JOIN life_areas la ON la.id = c.life_area_id
               WHERE c.id = ?""",
            (conversation_id,),
        )
        conversation = cursor.fetchone()
        if not conversation:
            return None, page("Not found", "<h1>This anamnesis could not be found.</h1>")
        cursor.execute(
            """SELECT question_id, content
               FROM messages
               WHERE conversation_id = ? AND role = 'user'
                 AND question_id BETWEEN 1 AND 8
               ORDER BY question_id""",
            (conversation_id,),
        )
        rows = cursor.fetchall()
    finally:
        connection.close()
    if len(rows) != 8 or [row[0] for row in rows] != list(range(1, 9)):
        return None, page("Incomplete anamnesis", "<h1>Exactly eight answers are required for this assessment.</h1>")
    return conversation, [row[1] for row in rows]


def save_feedback(conversation_id, feedback):
    """Store the feedback as a message. Optional: failures do not block the result."""
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """INSERT INTO messages (conversation_id, question_id, role, content)
               VALUES (?, NULL, 'feedback', ?)""",
            (conversation_id, json.dumps(feedback, ensure_ascii=False)),
        )
        connection.commit()
    except Exception:
        pass
    finally:
        connection.close()


ADDITIONAL_FIELD_HTML = """
<div class="question extra-question" id="extra_topics">
<label for="q9"><span class="qnum">+</span><span>Anything else about this life area that the questions did not cover? <em class="optional">optional</em></span></label>
<div class="topic-suggest">
<div class="topic-head"><span class="muted" id="topic_status">Topics will be suggested from your answers.</span>
<button type="button" class="button secondary small" id="suggest_topics">↻ Suggest topics</button></div>
<div class="chips topic-chips" id="topic_chips" aria-live="polite"></div>
</div>
<textarea id="q9" name="q9" maxlength="3000"
placeholder="Click a suggested topic or write freely — about this life area only."></textarea>
<div class="example">Your addition is included in the assessment as Q9.</div>
</div>
<script>
(function () {
  const box = document.getElementById("extra_topics");
  const chips = document.getElementById("topic_chips");
  const status = document.getElementById("topic_status");
  const button = document.getElementById("suggest_topics");
  const field = document.getElementById("q9");
  const area = document.getElementById("life_area");
  const notesByArea = {};
  let currentArea = area.value;
  let lastKey = null;
  let loading = false;

  function escapeText(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  function collectAnswers() {
    const answers = [];
    for (let i = 1; i <= 8; i++) {
      const el = document.getElementById("q" + i);
      answers.push(el ? el.value.trim() : "");
    }
    return answers;
  }

  function addTopic(topic, chip) {
    const line = topic.topic + ": " + topic.question + "\\n";
    if (field.value && !field.value.endsWith("\\n")) field.value += "\\n";
    field.value += line;
    chip.classList.add("used");
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  }

  function render(topics) {
    chips.innerHTML = topics.map((t, i) =>
      `<button type="button" class="topic-chip" data-i="${i}" title="${escapeText(t.question)}">+ ${escapeText(t.topic)}</button>`
    ).join("");
    chips.querySelectorAll(".topic-chip").forEach((chip) => {
      chip.addEventListener("click", () => addTopic(topics[Number(chip.dataset.i)], chip));
    });
  }

  async function load(force) {
    const answers = collectAnswers();
    if (answers.some((a) => !a)) {
      status.textContent = "Answer all eight questions to get topic suggestions.";
      chips.innerHTML = "";
      return;
    }
    const key = area.value + "|" + answers.join("|");
    if (loading || (!force && key === lastKey)) return;
    loading = true;
    lastKey = key;
    button.disabled = true;
    status.textContent = "Looking for topics in your answers…";
    chips.innerHTML = '<span class="chip-skeleton"></span>'.repeat(4);
    try {
      const data = new FormData();
      data.append("life_area", area.value);
      data.append("answers", JSON.stringify(answers));
      const response = await fetch("/api/anamnesis/suggest-topics", { method: "POST", body: data });
      if (!response.ok) throw new Error("HTTP " + response.status);
      const result = await response.json();
      render(result.topics || []);
      status.textContent = result.source === "ai"
        ? "Suggested from your answers. Click a topic to add it, then write in your own words."
        : "General topics of this life area (AI suggestions unavailable). Click a topic to add it.";
    } catch (error) {
      chips.innerHTML = "";
      status.textContent = "Suggestions are unavailable right now. You can still write freely.";
      lastKey = null;
    } finally {
      loading = false;
      button.disabled = false;
    }
  }

  button.addEventListener("click", () => load(true));
  field.addEventListener("focus", () => load(false));
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) load(false);
    }, { threshold: 0.4 }).observe(box);
  }
  // Each life area keeps its own addition, so topics never mix between areas.
  area.addEventListener("change", () => {
    notesByArea[currentArea] = field.value;
    currentArea = area.value;
    field.value = notesByArea[currentArea] || "";
    chips.innerHTML = "";
    status.textContent = "Topics will be suggested from your answers.";
    lastKey = null;
  });
})();
</script>
"""


def fallback_topics(key, answers):
    """Without AI: the life area's keywords, those not yet mentioned first."""
    text = " ".join(answers).lower()
    keywords = LIFE_AREAS[key]["keywords"]
    ordered = sorted(keywords, key=lambda kw: kw.lower() in text)
    return [
        {"topic": kw, "question": f"What else about {kw.lower()} matters to you in this area right now?"}
        for kw in ordered
    ]


def render_result(
    conversation_id,
    area_name,
    answers,
    assessment,
    model,
    prompt_version,
    stage="initial",
    previous=None,
    feedback=None,
):
    """
    Render an assessment page.
    stage="initial": first result with the feedback questions.
    stage="final": result after refinement (or confirmation) with a comparison.
    """
    state = assessment["primary_emotional_state"]
    secondary = assessment["secondary_emotional_states"]
    level = assessment["consciousness_level"]
    confidence = assessment["confidence"]
    metrics = assessment.get("metrics", {})
    evidence_html = "".join(
        f"<li>{escape_html(item)}</li>" for item in assessment["main_evidence"]
    ) or "<li>No specific evidence was returned.</li>"

    # Try RAG first. Keep the existing static recommendations as a fallback.
    rag_sources = []
    rag_metrics = {}
    rag_error = None
    try:
        rag_result = build_recommendations_with_rag(
            assessment=assessment, answers=answers, life_area=area_name, model=model
        )
        recommendations = rag_result.get("recommendations", [])
        rag_sources = rag_result.get("rag_sources", [])
        rag_metrics = rag_result.get("rag_metrics", {})
    except Exception as exc:
        recommendations = []
        rag_error = str(exc)

    if not recommendations:
        try:
            recommendations = get_recommendations(state)
        except Exception:
            recommendations = []

    # Recommendations as (text_html, source_html) pairs for the graphic path.
    rec_items = []
    if isinstance(recommendations, dict):
        rec_items = [(emphasize_action(item), "") for item in recommendations.values()]
    elif isinstance(recommendations, (list, tuple)):
        for item in recommendations:
            if isinstance(item, dict):
                source_ids = item.get("source_ids", [])
                source_text = escape_html(", ".join(source_ids)) if source_ids else "not specified"
                rec_items.append((
                    emphasize_action(item.get("text", "")),
                    f'<span class="badge">Knowledge source IDs: {source_text}</span>',
                ))
            else:
                rec_items.append((emphasize_action(item), ""))
    elif recommendations:
        rec_items = [(emphasize_action(recommendations), "")]

    # Growth potentials from the assessment (may be missing in older results).
    potentials = [p for p in assessment.get("growth_potentials", []) if isinstance(p, dict)]
    potential_indices = [
        map_index(CONSCIOUSNESS_LEVEL_BY_NAME.get(p.get("state")), p.get("state")) for p in potentials
    ]
    path_from = BAND_COLORS[band_for_state(state)]
    path_to = BAND_COLORS[band_for_state(potentials[-1]["state"])] if potentials else path_from
    recommendations_html = render_recommendation_path(rec_items, path_from, path_to)
    growth_html = render_growth_panel(state, potentials)

    rag_sources_html = "".join(
        f"<li>{escape_html(item.get('title', item.get('id', 'Unknown source')))} "
        f"(similarity: {float(item.get('similarity', 0)):.3f}; ID: {escape_html(item.get('id', ''))})</li>"
        for item in rag_sources
    ) or "<li>No knowledge chunks retrieved.</li>"
    rag_status = (
        "<p class='muted'>RAG retrieval and grounded recommendation generation completed.</p>"
        if rag_sources and not rag_error
        else f"<p class='muted'>RAG unavailable; fallback recommendations may be shown. {escape_html(rag_error or '')}</p>"
    )
    rag_panel = f"""
<div class="panel tone-indigo"><h2>RAG retrieval and sources</h2>
{rag_status}
<p><strong>Retrieved knowledge chunks:</strong> {rag_metrics.get('rag_context_chunks', len(rag_sources))}</p>
<p><strong>Recommendation generation latency:</strong> {rag_metrics.get('rag_generation_latency_ms', 0)} ms</p>
<ul>{rag_sources_html}</ul>
</div>
"""

    def money(value):
        if value is None:
            return "Not available"
        return f"${value:.8f} USD"

    secondary_text = ", ".join(secondary) if secondary else "None specified"

    # Position on the map: decides the color of the summary card and the highlighted row.
    current_index = map_index(level, state)
    current_band = CONSCIOUSNESS_MAP[current_index][4] if current_index is not None else "violet"
    band_color = BAND_COLORS[current_band]
    light_class = " light" if current_band == "yellow" else ""
    tone_class = f"tone-{current_band}"
    try:
        confidence_pct = max(0.0, min(1.0, float(confidence))) * 100
    except (TypeError, ValueError):
        confidence_pct = 0.0

    if metrics:
        performance_html = f"""<div class="panel tone-violet"><h2>Performance and cost</h2>
<div class="metrics">
<div class="metric"><strong>Model:</strong> {escape_html(metrics.get("model", model))}</div>
<div class="metric"><strong>Prompt:</strong> {escape_html(PROMPT_DISPLAY_NAMES.get(prompt_version, metrics.get("prompt_name", PROMPT_VERSIONS[prompt_version])))}</div>
<div class="metric"><strong>Input tokens:</strong> {metrics.get("input_tokens", 0)}</div>
<div class="metric"><strong>Output tokens:</strong> {metrics.get("output_tokens", 0)}</div>
<div class="metric"><strong>Total tokens:</strong> {metrics.get("total_tokens", 0)}</div>
<div class="metric"><strong>Latency:</strong> {metrics.get("latency_seconds", 0)} seconds ({metrics.get("latency_ms", 0)} ms)</div>
<div class="metric"><strong>Estimated input cost:</strong> {money(metrics.get("input_cost"))}</div>
<div class="metric"><strong>Estimated output cost:</strong> {money(metrics.get("output_cost"))}</div>
<div class="metric"><strong>Estimated total cost:</strong> {money(metrics.get("total_cost"))}</div>
</div>
<p class="muted">Costs are estimates based on the prices configured in the code.</p>
</div>"""
    else:
        performance_html = (
            '<div class="panel tone-violet"><h2>Performance and cost</h2>'
            '<p class="muted">You confirmed the first assessment, so no additional model call was made.</p></div>'
        )


    if stage == "initial":
        hero_html = hero(
            f"Assessment: {area_name}",
            "Your answers placed on the Map of Consciousness — a conceptual reflection, not a diagnosis.",
        )
        comparison_html = ""
        feedback_html = render_feedback_form(conversation_id, assessment, model, prompt_version)
    else:
        hero_html = hero(
            f"Final assessment: {area_name}",
            "Your eight answers and your feedback, assessed together by the same model.",
        )
        comparison_html = render_comparison(previous, assessment, feedback)
        feedback_html = ""

    body = f"""
{hero_html}
<section class="level-hero{light_class}" style="--band:{band_color}">
<div class="level-num">{escape_html(level)}<small>Reference value</small></div>
<div class="level-body">
<div class="brand">Primary emotional state</div>
<h2>{escape_html(state)}</h2>
<p><strong>Secondary:</strong> {escape_html(secondary_text)}</p>
<div class="meter" role="img" aria-label="Confidence {confidence:.2f}"><span style="width:{confidence_pct:.0f}%"></span></div>
<small style="color:inherit;opacity:.85">Confidence: {confidence:.2f}</small>
</div>
</section>
{comparison_html}
<div class="panel {tone_class}"><h2>Explanation</h2><p>{escape_html(assessment["explanation"])}</p></div>
<div class="panel {tone_class}"><h2>Your position on the Map of Consciousness</h2>
{render_consciousness_map(current_index, potential_indices)}
</div>
{growth_html}
<div class="panel {tone_class}"><h2>Evidence from your answers</h2><ul class="evidence">{evidence_html}</ul></div>
<div class="panel tone-green"><h2>Reflection and action suggestions</h2>
<p class="muted">Your path from <strong>{escape_html(state)}</strong> toward your potentials — one step at a time. The key action of each step is highlighted.</p>
{recommendations_html}</div>
{feedback_html}
{rag_panel}
{performance_html}
<div class="intro"><strong>Note:</strong> The Hawkins model is a conceptual/spiritual framework, not a scientifically validated measurement instrument or a diagnosis.</div>
<div class="actions">
<a class="button" href="/api/anamnesis/answers?conversation_id={conversation_id}">Choose model or prompt again</a>
<a class="button secondary" href="/api/anamnesis/">Start a new anamnesis</a>
</div>
"""
    return page("Assessment - Letting Go AI", body)


@router.get("/", response_class=HTMLResponse)
async def anamnesis_form():
    """Show the life-area selector, profile, and dynamically updated questions."""
    questions_json = __import__("json").dumps(QUESTIONS, ensure_ascii=False)
    sample_answers_json = __import__("json").dumps(SAMPLE_ANSWERS, ensure_ascii=False)
    area_options = "".join(
        f'<option value="{escape_html(key)}">{escape_html(value["name"])}'
        f' — {escape_html(", ".join(value["keywords"]))}</option>'
        for key, value in LIFE_AREAS.items()
    )
    descriptions_json = __import__("json").dumps(
        {key: value["description"] for key, value in LIFE_AREAS.items()},
        ensure_ascii=False,
    )
    area_names_json = __import__("json").dumps(
        {key: value["name"] for key, value in LIFE_AREAS.items()},
        ensure_ascii=False,
    )
    area_keywords_json = __import__("json").dumps(
        {key: value["keywords"] for key, value in LIFE_AREAS.items()},
        ensure_ascii=False,
    )
    body = f"""
{hero("Letting Go AI", "A guided reflection on one area of your life, oriented on David R. Hawkins' Map of Consciousness.")}
<div class="intro">
<p>For testing, the profile fields and all eight answers are prefilled with sample data. Select any life area to load its eight sample answers. You can edit all fields before submitting.</p>
<p class="muted">The prefilled profile is test data, not a statement about the current user.</p>
<p class="muted">The assessment is a conceptual reflection aid and
not a psychological diagnosis or scientifically validated measurement.</p>
</div>
<form action="/api/anamnesis/submit" method="post">
<div class="panel tone-orange">
<h2><span class="step">1</span>Select a life area</h2>
<div class="field"><label for="life_area">Life area</label>
<select id="life_area" name="life_area" required>
{area_options}
</select></div>
<div class="area-desc"><span id="area_description"></span><div class="chips" id="area_keywords"></div></div>
</div>
<div class="panel tone-yellow">
<h2><span class="step">2</span>About you</h2>
<div class="grid-2">
<div class="field"><label for="age">Age</label><input type="number" id="age" name="age" min="1" max="120" value="41" required></div>
<div class="field"><label for="gender">Gender</label>
<select id="gender" name="gender" required>
<option value="">Please select</option><option value="female">Female</option>
<option value="male" selected>Male</option><option value="diverse">Diverse</option>
<option value="prefer_not_to_say">Prefer not to say</option></select></div>
<div class="field"><label for="occupation">Current or most recent occupation</label><input id="occupation" name="occupation" value="AI: Engineer &amp; Project Manager" required></div>
<div class="field"><label for="employment_status">Employment status</label>
<select id="employment_status" name="employment_status" required>
<option value="">Please select</option><option value="employed">Employed</option>
<option value="self_employed">Self-employed</option><option value="unemployed">Unemployed</option>
<option value="student">Student</option><option value="retired">Retired</option>
<option value="other" selected>Other</option></select>
<div class="field other-field" id="employment_other_field">
<label for="employment_status_other">Please specify</label>
<input id="employment_status_other" name="employment_status_other" maxlength="100" value="Successfull Job Seeker & Finder"
placeholder="e.g. In a full-time IT training program, parental leave, mini-job">
</div></div>
<div class="field"><label for="education">Highest level of education</label><input id="education" name="education" value="Master&#39;s degree" required></div>
<div class="field"><label for="relationship_status">Relationship status</label>
<select id="relationship_status" name="relationship_status" required>
<option value="">Please select</option><option value="single" selected>Single</option>
<option value="relationship">In a relationship</option><option value="married">Married</option>
<option value="divorced">Divorced</option><option value="widowed">Widowed</option>
<option value="prefer_not_to_say">Prefer not to say</option></select></div>
</div>
<p class="muted">This information is context only and must not determine the emotional assessment on its own.</p>
</div>
<div class="panel tone-green">
<h2><span class="step">3</span>Answer the anamnesis questions</h2>
<p class="muted">Selected life area: <strong id="selected_life_area"></strong></p>
<p>Answer as concretely as feels right to you. The examples are only suggestions.</p>
<div id="questions"></div>
{ADDITIONAL_FIELD_HTML}
</div>
<div class="actions"><button type="submit">Save answers and continue →</button></div>
</form>
<script>
const questions = {questions_json};
const sampleAnswers = {sample_answers_json};
const descriptions = {descriptions_json};
const areaNames = {area_names_json};
const areaKeywords = {area_keywords_json};

// "Other" employment status → show a free-text field and make it required.
(function () {{
  const select = document.getElementById("employment_status");
  const field = document.getElementById("employment_other_field");
  const input = document.getElementById("employment_status_other");
  function toggleOther() {{
    const isOther = select.value === "other";
    field.hidden = !isOther;
    input.required = isOther;
    if (isOther && document.activeElement === select) input.focus();
  }}
  select.addEventListener("change", toggleOther);
  field.hidden = select.value !== "other";
  input.required = select.value === "other";
}})();
const selector = document.getElementById("life_area");
const questionsContainer = document.getElementById("questions");
const answersByArea = {{}};
let previouslyRenderedArea = null;

function escapeHtml(value) {{
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}}

function rememberCurrentAnswers() {{
  if (!previouslyRenderedArea) return;
  answersByArea[previouslyRenderedArea] = Array.from(
    questionsContainer.querySelectorAll("textarea")
  ).map((field) => field.value);
}}

function renderQuestions() {{
  rememberCurrentAnswers();
  const key = selector.value;
  document.getElementById("area_description").textContent = descriptions[key];
  document.getElementById("selected_life_area").textContent = areaNames[key];
  document.getElementById("area_keywords").innerHTML = (areaKeywords[key] || [])
    .map((k) => `<span class="chip">${{escapeHtml(k)}}</span>`).join("");

  const answers = answersByArea[key] || sampleAnswers[key];
  questionsContainer.innerHTML = questions[key].map((q, i) => `
    <div class="question">
      <label for="q${{i+1}}"><span class="qnum">${{i+1}}</span><span>${{escapeHtml(q)}}</span></label>
      <textarea id="q${{i+1}}" name="q${{i+1}}" required>${{escapeHtml(answers[i] || "")}}</textarea>
      <div class="example">Prefilled sample answer for testing. You can edit this answer before submitting.</div>
    </div>`).join("");
  previouslyRenderedArea = key;
}}

selector.addEventListener("change", renderQuestions);
renderQuestions();
</script>
"""
    return page("Letting Go AI - Anamnese", body)


@router.post("/submit", response_class=HTMLResponse)
async def submit_anamnesis(
    life_area: str = Form(...),
    age: int = Form(...),
    gender: str = Form(...),
    occupation: str = Form(...),
    employment_status: str = Form(...),
    education: str = Form(...),
    relationship_status: str = Form(...),
    employment_status_other: str = Form(""),
    q1: str = Form(...),
    q2: str = Form(...),
    q3: str = Form(...),
    q4: str = Form(...),
    q5: str = Form(...),
    q6: str = Form(...),
    q7: str = Form(...),
    q8: str = Form(...),
    q9: str = Form(""),
):
    key = normalize_life_area(life_area)
    answers = [q1, q2, q3, q4, q5, q6, q7, q8]
    if any(not answer.strip() for answer in answers):
        return page("Missing answer", "<h1>Please answer all eight questions.</h1><a class='button' href='/api/anamnesis/'>Go back</a>")

    # "Other" + free text is stored in the existing column, e.g. "Other: parental leave",
    # so it is shown on the answers page and included in the assessment prompt.
    if employment_status == "other":
        other_text = " ".join(employment_status_other.split())[:100]
        if not other_text:
            return page(
                "Missing employment status",
                "<h1>Please describe your employment status.</h1>"
                "<a class='button' href='javascript:history.back()'>Go back</a>",
            )
        employment_status = f"Other: {other_text}"

    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """INSERT INTO users
               (age, gender, occupation, employment_status, education, relationship_status)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (age, gender, occupation, employment_status, education, relationship_status),
        )
        user_id = cursor.lastrowid
        life_area_id = ensure_life_area(cursor, key)
        cursor.execute(
            "INSERT INTO conversations (user_id, life_area_id) VALUES (?, ?)",
            (user_id, life_area_id),
        )
        conversation_id = cursor.lastrowid
        for question_id, answer in enumerate(answers, start=1):
            cursor.execute(
                """INSERT INTO messages (conversation_id, question_id, role, content)
                   VALUES (?, ?, 'user', ?)""",
                (conversation_id, question_id, answer.strip()),
            )
        additional_notes = q9.strip()[:3000]
        if additional_notes:
            cursor.execute(
                """INSERT INTO messages (conversation_id, question_id, role, content)
                   VALUES (?, ?, 'user', ?)""",
                (conversation_id, ADDITIONAL_QUESTION_ID, additional_notes),
            )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    return RedirectResponse(
        url=f"/api/anamnesis/answers?conversation_id={conversation_id}",
        status_code=303,
    )


@router.get("/answers", response_class=HTMLResponse)
async def get_anamnesis_answers(conversation_id: int):
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """SELECT c.id, c.user_id, la.name,
                      u.age, u.gender, u.occupation, u.employment_status,
                      u.education, u.relationship_status
               FROM conversations c
               JOIN users u ON u.id = c.user_id
               JOIN life_areas la ON la.id = c.life_area_id
               WHERE c.id = ?""",
            (conversation_id,),
        )
        conversation = cursor.fetchone()
        if not conversation:
            return page("Not found", "<h1>This anamnesis could not be found.</h1>")

        user_id, area_name = conversation[1], conversation[2]
        key = normalize_life_area(area_name)
        cursor.execute(
            """SELECT question_id, content, created_at
               FROM messages
               WHERE conversation_id = ? AND role = 'user'
                 AND question_id BETWEEN 1 AND 8
               ORDER BY question_id""",
            (conversation_id,),
        )
        rows = cursor.fetchall()
    finally:
        connection.close()

    if len(rows) != 8:
        return page("Incomplete anamnesis", "<h1>Exactly eight answers were not found.</h1>")

    body = f"""
{hero(f"Your anamnesis: {area_name}", "Review your answers, then choose a model and prompt for the assessment.")}
<div class="panel tone-yellow"><h2><span class="step">✓</span>Profile</h2>
<dl class="profile">
<div><dt>Age</dt><dd>{escape_html(conversation[3])}</dd></div>
<div><dt>Gender</dt><dd>{escape_html(str(conversation[4]).replace("_", " ").title())}</dd></div>
<div><dt>Current or most recent occupation</dt><dd>{escape_html(conversation[5])}</dd></div>
<div><dt>Employment status</dt><dd>{escape_html(format_employment_status(conversation[6]))}</dd></div>
<div><dt>Highest level of education</dt><dd>{escape_html(conversation[7])}</dd></div>
<div><dt>Relationship status</dt><dd>{escape_html(str(conversation[8]).replace("_", " ").title())}</dd></div>
</dl></div>
<div class="panel tone-green"><h2><span class="step">✓</span>Your answers</h2>
"""
    for question_id, answer, created_at in rows:
        question_text = QUESTIONS[key][question_id - 1]
        body += f"""<div class="question">
<h3 style="display:flex;gap:12px"><span class="qnum">{question_id}</span><span>{escape_html(question_text)}</span></h3>
<p>{escape_html(answer)}</p>
<small>Saved: {escape_html(created_at)}</small></div>"""
    additional_notes = load_additional_notes(conversation_id)
    if additional_notes:
        body += f"""<div class="question extra-question">
<h3 style="display:flex;gap:12px"><span class="qnum">+</span><span>{escape_html(ADDITIONAL_QUESTION)}</span></h3>
<p>{escape_html(additional_notes)}</p></div>"""
    body += "</div>"

    default_model = DEFAULT_MODEL if DEFAULT_MODEL in OPENAI_MODELS else next(iter(OPENAI_MODELS))
    model_cards = []
    for model, label in OPENAI_MODELS.items():
        info = MODEL_DESCRIPTIONS.get(model, {})
        provider = PROVIDER_LABELS.get(MODEL_PROVIDERS.get(model, ""), "")
        price = MODEL_PRICING.get(model)
        badges = [
            info.get("reasoning"),
            info.get("speed"),
            f'${price["input"]:g} / ${price["output"]:g} per 1M tokens (in/out)' if price else None,
        ]
        badges_html = "".join(
            f'<span class="badge">{escape_html(badge)}</span>' for badge in badges if badge
        )
        provider_html = f'<span class="badge provider">{escape_html(provider)}</span>' if provider else ""
        model_cards.append(
            f"""<label class="prompt-option model-option">
<input type="radio" name="model" value="{escape_html(model)}" required {"checked" if model == default_model else ""}>
<strong>{escape_html(label)}</strong> {provider_html}
<span class="prompt-description">{escape_html(info.get("analysis", "Text-generation model for the assessment."))}</span>
<span class="badges">{badges_html}</span>
</label>"""
        )
    model_options = "".join(model_cards)
    prompt_options = "".join(
        f"""<label class="prompt-option" tabindex="0">
<input type="radio" name="prompt_version" value="{escape_html(version)}" required {"checked" if version == "baseline" else ""}>
<strong>{escape_html(PROMPT_DISPLAY_NAMES.get(version, label))}</strong>
<span class="prompt-description">{escape_html(PROMPT_DESCRIPTIONS.get(version, "Select this system prompt for the assessment."))}</span>
<span class="prompt-tooltip"><strong>Full system prompt — {escape_html(PROMPT_DISPLAY_NAMES.get(version, label))}</strong><pre>{escape_html(SYSTEM_PROMPTS.get(version, "Prompt text is not available."))}</pre></span>
</label>"""
        for version, label in PROMPT_VERSIONS.items()
    )
    body += f"""
<div class="panel tone-blue">
<h2><span class="step">4</span>Configure and start the assessment</h2>
<form action="/api/anamnesis/assess" method="post">
<input type="hidden" name="conversation_id" value="{conversation_id}">
<div class="field"><span><strong>Assessment model (text generation)</strong> — how each model is expected to read your eight answers.</span>
<div class="prompt-options model-options">{model_options}</div>
<p class="muted">The descriptions are qualitative tendencies, not measured results. Compare models on the same anamnesis to see the differences. The embedding model used for RAG retrieval is configured separately.</p></div>
<div class="field"><span><strong>Prompt version</strong> — hover over a prompt to preview its full instructions.</span>
<div class="prompt-options">{prompt_options}</div></div>
<button type="submit">Start assessment →</button>
</form></div>
<a class="button secondary" href="/api/anamnesis/">Start a new anamnesis</a>
"""
    return page("Your answers - Letting Go AI", body)


@router.post("/assess", response_class=HTMLResponse)
async def assess_anamnesis(
    conversation_id: int = Form(...),
    model: str = Form("gpt-5-mini"),
    prompt_version: str = Form("baseline"),
):
    if model not in OPENAI_MODELS:
        raise HTTPException(status_code=400, detail="Unknown model selected.")
    if prompt_version not in PROMPT_VERSIONS:
        raise HTTPException(status_code=400, detail="Unknown prompt version selected.")

    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """SELECT c.id, c.user_id, la.name,
                      u.age, u.gender, u.occupation, u.employment_status,
                      u.education, u.relationship_status
               FROM conversations c
               JOIN users u ON u.id = c.user_id
               JOIN life_areas la ON la.id = c.life_area_id
               WHERE c.id = ?""",
            (conversation_id,),
        )
        conversation = cursor.fetchone()
        if not conversation:
            return page("Not found", "<h1>This anamnesis could not be found.</h1>")

        area_name = conversation[2]
        key = normalize_life_area(area_name)
        cursor.execute(
            """SELECT question_id, content
               FROM messages
               WHERE conversation_id = ? AND role = 'user'
                 AND question_id BETWEEN 1 AND 8
               ORDER BY question_id""",
            (conversation_id,),
        )
        rows = cursor.fetchall()
    finally:
        connection.close()

    if len(rows) != 8 or [row[0] for row in rows] != list(range(1, 9)):
        return page("Incomplete anamnesis", "<h1>Exactly eight answers are required for this assessment.</h1>")

    answers = [row[1] for row in rows]
    additional_notes = load_additional_notes(conversation_id)
    try:
        assessment = analyze_work_anamnesis(
            age=conversation[3],
            gender=conversation[4],
            occupation=conversation[5],
            employment_status=conversation[6],
            education=conversation[7],
            relationship_status=conversation[8],
            answers=answers,
            model=model,
            prompt_version=prompt_version,
            life_area=area_name,
            additional_notes=additional_notes,
        )
    except Exception as exc:
        # Show a readable error without exposing internal details to a user.
        return page(
            "Assessment failed",
            "<h1>The analysis could not be completed.</h1>"
            f"<p>{escape_html(str(exc))}</p>"
            f"<a class='button' href='/api/anamnesis/answers?conversation_id={conversation_id}'>Back to selection</a>",
        )

    return render_result(
        conversation_id=conversation_id,
        area_name=area_name,
        answers=answers,
        assessment=assessment,
        model=model,
        prompt_version=prompt_version,
    )


@router.post("/refine", response_class=HTMLResponse)
async def refine_anamnesis(
    conversation_id: int = Form(...),
    model: str = Form(...),
    prompt_version: str = Form(...),
    previous_assessment: str = Form(...),
    fit_primary: str = Form(...),
    fit_secondary: str = Form(...),
    fit_explanation: str = Form(...),
    suggested_state: str = Form(""),
    refinement_text: str = Form(""),
):
    if model not in OPENAI_MODELS:
        raise HTTPException(status_code=400, detail="Unknown model selected.")
    if prompt_version not in PROMPT_VERSIONS:
        raise HTTPException(status_code=400, detail="Unknown prompt version selected.")
    fits = [fit_primary, fit_secondary, fit_explanation]
    if any(value not in FIT_LABELS for value in fits):
        raise HTTPException(status_code=400, detail="Invalid feedback value.")
    if suggested_state and suggested_state not in EMOTIONAL_STATES:
        suggested_state = ""

    try:
        previous = json.loads(previous_assessment)
        if previous.get("primary_emotional_state") not in CONSCIOUSNESS_LEVEL_BY_NAME:
            raise ValueError
    except (ValueError, AttributeError):
        return page("Invalid request", "<h1>The first assessment could not be read. Please run the assessment again.</h1>")

    conversation, answers_or_error = load_anamnesis(conversation_id)
    if conversation is None:
        return answers_or_error
    answers = answers_or_error
    area_name = conversation[2]

    feedback = {
        "fit_primary": fit_primary,
        "fit_secondary": fit_secondary,
        "fit_explanation": fit_explanation,
        "suggested_state": suggested_state,
        "refinement_text": refinement_text.strip()[:2000],
        "model": model,
        "prompt_version": prompt_version,
        "first_primary_state": previous["primary_emotional_state"],
    }
    back_link = (
        "<a class='button secondary' href='javascript:history.back()'>Back to the result</a>"
    )

    if all(value == "yes" for value in fits):
        # Everything fits: the first assessment becomes the final result, no new model call.
        feedback["confirmed"] = True
        save_feedback(conversation_id, feedback)
        final = dict(previous)
        final["metrics"] = {}
    else:
        if not feedback["refinement_text"] and not suggested_state:
            return page(
                "Refinement missing",
                "<h1>Please describe what is missing or different.</h1>"
                "<p>The text helps the model to refine your assessment.</p>" + back_link,
            )
        if refine_assessment is None:
            return page("Refinement unavailable", "<h1>The refinement needs the updated ai_assessment.py.</h1>")
        try:
            final = refine_assessment(
                age=conversation[3],
                gender=conversation[4],
                occupation=conversation[5],
                employment_status=conversation[6],
                education=conversation[7],
                relationship_status=conversation[8],
                answers=answers,
                previous_assessment=previous,
                feedback=feedback,
                model=model,
                prompt_version=prompt_version,
                life_area=area_name,
                additional_notes=load_additional_notes(conversation_id),
            )
        except Exception as exc:
            return page(
                "Refinement failed",
                "<h1>The final assessment could not be completed.</h1>"
                f"<p>{escape_html(str(exc))}</p>" + back_link,
            )
        feedback["final_primary_state"] = final["primary_emotional_state"]
        save_feedback(conversation_id, feedback)

    return render_result(
        conversation_id=conversation_id,
        area_name=area_name,
        answers=answers,
        assessment=final,
        model=model,
        prompt_version=prompt_version,
        stage="final",
        previous=previous,
        feedback=feedback,
    )


@router.post("/suggest-topics")
async def suggest_topics(life_area: str = Form(...), answers: str = Form(...)):
    """Topic ideas for the optional Q9 field, derived from the eight answers."""
    key = normalize_life_area(life_area)
    if key not in LIFE_AREAS:
        raise HTTPException(status_code=400, detail="Unknown life area.")
    try:
        answer_list = [str(answer)[:3000] for answer in json.loads(answers)]
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid answers.")
    if len(answer_list) != 8 or any(not answer.strip() for answer in answer_list):
        raise HTTPException(status_code=400, detail="Eight answers are required.")

    if suggest_additional_topics is not None:
        try:
            result = suggest_additional_topics(LIFE_AREAS[key]["name"], answer_list)
            if result.get("topics"):
                return JSONResponse({"topics": result["topics"], "source": "ai"})
        except Exception:
            pass  # fall back to the life area's keywords
    return JSONResponse({"topics": fallback_topics(key, answer_list), "source": "fallback"})