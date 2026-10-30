"""
Anamnesis routes for Letting Go AI.

Flow:
1. Select life area and enter profile + eight answers.
2. Review saved answers and select model/prompt.
3. Start the assessment.
"""

from html import escape

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse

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


def page(title, body):
    return HTMLResponse(f"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape_html(title)}</title>
<style>
body {{font-family:Arial,sans-serif;max-width:900px;margin:32px auto;padding:0 18px;line-height:1.55;color:#222}}
h1,h2 {{line-height:1.25}} .intro,.panel {{padding:18px;border:1px solid #ddd;border-radius:10px;margin:18px 0}}
.field {{margin:18px 0}} label {{display:block;font-weight:600;margin-bottom:6px}}
input,select,textarea {{box-sizing:border-box;width:100%;padding:10px;font:inherit;border:1px solid #aaa;border-radius:5px}}
textarea {{min-height:105px;resize:vertical}} .example {{color:#555;font-size:.93em;margin-top:5px}}
button,.button {{display:inline-block;padding:11px 18px;font:inherit;border:0;border-radius:5px;background:#222;color:white;text-decoration:none;cursor:pointer;margin:8px 8px 8px 0}}
button:focus,input:focus,select:focus,textarea:focus {{outline:2px solid #555;outline-offset:2px}}
small,.muted {{color:#555}} .evidence li {{margin-bottom:8px}} .metric {{padding:8px 0;border-bottom:1px solid #eee}}
.prompt-options {{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-top:10px}}
.prompt-option {{position:relative;display:block;border:1px solid #bbb;border-radius:8px;padding:14px;cursor:pointer;background:#fff}}
.prompt-option:hover,.prompt-option:focus-within {{border-color:#222;background:#fafafa}}
.prompt-option input {{width:auto;margin-right:8px}}
.prompt-option .prompt-description {{display:block;font-weight:normal;color:#555;margin:8px 0 0 24px}}
.prompt-tooltip {{display:none;position:absolute;z-index:20;top:100%;left:0;width:min(680px,85vw);max-height:340px;overflow:auto;white-space:normal;background:#fff;border:1px solid #777;border-radius:8px;box-shadow:0 5px 18px #0002;padding:14px;margin-top:6px;color:#222}}
.prompt-option:hover .prompt-tooltip,.prompt-option:focus-within .prompt-tooltip {{display:block}}
.prompt-tooltip pre {{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.45 monospace;margin:8px 0 0}}
</style>
</head><body>{body}</body></html>""")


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
    body = f"""
<h1>Letting Go AI</h1>
<div class="intro">
<p>For testing, the profile fields and all eight answers are prefilled with sample data. Select any life area to load its eight sample answers. You can edit all fields before submitting.</p>
<p class="muted">The prefilled profile is test data, not a statement about the current user.</p>
<p class="muted">The assessment is a conceptual reflection aid and
not a psychological diagnosis or scientifically validated measurement.</p>
</div>
<form action="/api/anamnesis/submit" method="post">
<div class="panel">
<h2>1. Select a life area</h2>
<div class="field"><label for="life_area">Life area</label>
<select id="life_area" name="life_area" required>
{area_options}
</select></div>
<p id="area_description"></p>
</div>
<div class="panel">
<h2>2. About you</h2>
<div class="field"><label for="age">Age</label><input type="number" id="age" name="age" min="1" max="120" value="40" required></div>
<div class="field"><label for="gender">Gender</label>
<select id="gender" name="gender" required>
<option value="">Please select</option><option value="female">Female</option>
<option value="male" selected>Male</option><option value="diverse">Diverse</option>
<option value="prefer_not_to_say">Prefer not to say</option></select></div>
<div class="field"><label for="occupation">Current or most recent occupation</label><input id="occupation" name="occupation" value="IT software engineer" required></div>
<div class="field"><label for="employment_status">Employment status</label>
<select id="employment_status" name="employment_status" required>
<option value="">Please select</option><option value="employed">Employed</option>
<option value="self_employed">Self-employed</option><option value="unemployed" selected>Unemployed</option>
<option value="student">Student</option><option value="retired">Retired</option>
<option value="other">Other</option></select></div>
<div class="field"><label for="education">Highest level of education</label><input id="education" name="education" value="Master&#39;s degree" required></div>
<div class="field"><label for="relationship_status">Relationship status</label>
<select id="relationship_status" name="relationship_status" required>
<option value="">Please select</option><option value="single" selected>Single</option>
<option value="relationship">In a relationship</option><option value="married">Married</option>
<option value="divorced">Divorced</option><option value="widowed">Widowed</option>
<option value="prefer_not_to_say">Prefer not to say</option></select></div>
<p class="muted">This information is context only and must not determine the emotional assessment on its own.</p>
</div>
<div class="panel">
<h2>3. Answer the anamnesis questions</h2>
<p class="muted">Selected life area: <strong id="selected_life_area"></strong></p>
<p>Answer as concretely as feels right to you. The examples are only suggestions.</p>
<div id="questions"></div>
</div>
<button type="submit">Save answers and continue</button>
</form>
<script>
const questions = {questions_json};
const sampleAnswers = {sample_answers_json};
const descriptions = {descriptions_json};
const areaNames = {area_names_json};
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

  const answers = answersByArea[key] || sampleAnswers[key];
  questionsContainer.innerHTML = questions[key].map((q, i) => `
    <div class="field">
      <label for="q${{i+1}}">${{i+1}}. ${{escapeHtml(q)}}</label>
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
    q1: str = Form(...),
    q2: str = Form(...),
    q3: str = Form(...),
    q4: str = Form(...),
    q5: str = Form(...),
    q6: str = Form(...),
    q7: str = Form(...),
    q8: str = Form(...),
):
    key = normalize_life_area(life_area)
    answers = [q1, q2, q3, q4, q5, q6, q7, q8]
    if any(not answer.strip() for answer in answers):
        return page("Missing answer", "<h1>Please answer all eight questions.</h1><a class='button' href='/api/anamnesis/'>Go back</a>")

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
                 AND question_id IS NOT NULL
               ORDER BY question_id""",
            (conversation_id,),
        )
        rows = cursor.fetchall()
    finally:
        connection.close()

    if len(rows) != 8:
        return page("Incomplete anamnesis", "<h1>Exactly eight answers were not found.</h1>")

    body = f"""
<h1>Your anamnesis: {escape_html(area_name)}</h1>
<div class="panel"><h2>Profile</h2>
<p><strong>Age:</strong> {escape_html(conversation[3])}</p>
<p><strong>Gender:</strong> {escape_html(str(conversation[4]).replace("_", " ").title())}</p>
<p><strong>Current or most recent occupation:</strong> {escape_html(conversation[5])}</p>
<p><strong>Employment status:</strong> {escape_html(str(conversation[6]).replace("_", " ").title())}</p>
<p><strong>Highest level of education:</strong> {escape_html(conversation[7])}</p>
<p><strong>Relationship status:</strong> {escape_html(str(conversation[8]).replace("_", " ").title())}</p></div>
<h2>Your answers</h2>
"""
    for question_id, answer, created_at in rows:
        question_text = QUESTIONS[key][question_id - 1]
        body += f"""<div class="panel">
<h3>{question_id}. {escape_html(question_text)}</h3>
<p style="white-space:pre-wrap">{escape_html(answer)}</p>
<small>Saved: {escape_html(created_at)}</small></div>"""

    model_options = "".join(
        f'<option value="{escape_html(model)}">{escape_html(label)}</option>'
        for model, label in OPENAI_MODELS.items()
    )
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
<div class="panel">
<h2>4. Configure and start the assessment</h2>
<form action="/api/anamnesis/assess" method="post">
<input type="hidden" name="conversation_id" value="{conversation_id}">
<div class="field"><label for="model">Assessment model (text generation)</label>
<select id="model" name="model" required>{model_options}</select>
<p class="muted">Choose one of the available text-generation models for the assessment. The embedding model used for RAG retrieval is configured separately.</p></div>
<div class="field"><span><strong>Prompt version</strong> — hover over a prompt to preview its full instructions.</span>
<div class="prompt-options">{prompt_options}</div></div>
<button type="submit">Start assessment</button>
</form></div>
<a class="button" href="/api/anamnesis/">Start a new anamnesis</a>
"""
    return page("Your answers - Letting Go AI", body)


@router.post("/assess", response_class=HTMLResponse)
async def assess_anamnesis(
    conversation_id: int = Form(...),
    model: str = Form("gpt-4o-mini"),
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
                 AND question_id IS NOT NULL
               ORDER BY question_id""",
            (conversation_id,),
        )
        rows = cursor.fetchall()
    finally:
        connection.close()

    if len(rows) != 8 or [row[0] for row in rows] != list(range(1, 9)):
        return page("Incomplete anamnesis", "<h1>Exactly eight answers are required for this assessment.</h1>")

    answers = [row[1] for row in rows]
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
        )
    except Exception as exc:
        # Show a readable error without exposing internal details to a user.
        return page(
            "Assessment failed",
            "<h1>The analysis could not be completed.</h1>"
            f"<p>{escape_html(str(exc))}</p>"
            f"<a class='button' href='/api/anamnesis/answers?conversation_id={conversation_id}'>Back to selection</a>",
        )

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

    recommendations_html = ""
    if isinstance(recommendations, dict):
        recommendations_html = "<ul>" + "".join(
            f"<li>{escape_html(item)}</li>" for item in recommendations.values()
        ) + "</ul>"
    elif isinstance(recommendations, (list, tuple)):
        items_html = []
        for item in recommendations:
            if isinstance(item, dict):
                text = escape_html(item.get("text", ""))
                source_ids = item.get("source_ids", [])
                source_text = escape_html(", ".join(source_ids)) if source_ids else "not specified"
                items_html.append(f"<li>{text}<br><small>Knowledge source IDs: {source_text}</small></li>")
            else:
                items_html.append(f"<li>{escape_html(item)}</li>")
        recommendations_html = "<ul>" + "".join(items_html) + "</ul>"
    elif recommendations:
        recommendations_html = f"<p>{escape_html(recommendations)}</p>"
    else:
        recommendations_html = "<p>No recommendations were returned.</p>"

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
<div class="panel"><h2>RAG retrieval and sources</h2>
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
    body = f"""
<h1>Assessment: {escape_html(area_name)}</h1>
<div class="panel">
<p><strong>Primary emotional state:</strong> {escape_html(state)}</p>
<p><strong>Conceptual reference value:</strong> {level}</p>
<p><strong>Secondary emotional states:</strong> {escape_html(secondary_text)}</p>
<p><strong>Confidence:</strong> {confidence:.2f}</p>
<p><strong>Explanation:</strong> {escape_html(assessment["explanation"])}</p>
</div>
<div class="panel"><h2>Evidence from your answers</h2><ul class="evidence">{evidence_html}</ul></div>
<div class="panel"><h2>Reflection and action suggestions</h2>{recommendations_html}</div>
{rag_panel}
<div class="panel"><h2>Performance and cost</h2>
<div class="metric"><strong>Model:</strong> {escape_html(metrics.get("model", model))}</div>
<div class="metric"><strong>Prompt:</strong> {escape_html(PROMPT_DISPLAY_NAMES.get(prompt_version, metrics.get("prompt_name", PROMPT_VERSIONS[prompt_version])))}</div>
<div class="metric"><strong>Input tokens:</strong> {metrics.get("input_tokens", 0)}</div>
<div class="metric"><strong>Output tokens:</strong> {metrics.get("output_tokens", 0)}</div>
<div class="metric"><strong>Total tokens:</strong> {metrics.get("total_tokens", 0)}</div>
<div class="metric"><strong>Latency:</strong> {metrics.get("latency_seconds", 0)} seconds ({metrics.get("latency_ms", 0)} ms)</div>
<div class="metric"><strong>Estimated input cost:</strong> {money(metrics.get("input_cost"))}</div>
<div class="metric"><strong>Estimated output cost:</strong> {money(metrics.get("output_cost"))}</div>
<div class="metric"><strong>Estimated total cost:</strong> {money(metrics.get("total_cost"))}</div>
<p class="muted">Costs are estimates based on the prices configured in the code.</p>
</div>
<div class="intro"><strong>Note:</strong> The Hawkins model is a conceptual/spiritual framework, not a scientifically validated measurement instrument or a diagnosis.</div>
<a class="button" href="/api/anamnesis/answers?conversation_id={conversation_id}">Choose model or prompt again</a>
<a class="button" href="/api/anamnesis/">Start a new anamnesis</a>
"""
    return page("Assessment - Letting Go AI", body)
