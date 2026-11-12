"""
Letting Go AI - AI Assessment Service.

Supports twelve life areas, two prompt versions, three OpenAI models,
three Anthropic Claude models and Google Gemini 3.8 Flash,
structured output validation, token usage, latency, and estimated API cost.

The Hawkins framework is conceptual and is not a scientifically validated
psychological measurement system.
"""

import json
import os
import time
from pathlib import Path

import copy

from dotenv import load_dotenv
from openai import OpenAI

try:  # Optional: only needed when a Claude model is selected.
    from anthropic import Anthropic
except ImportError:  # pragma: no cover
    Anthropic = None

try:  # Optional: only needed when a Gemini model is selected.
    from google import genai
except ImportError:  # pragma: no cover
    genai = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_FILE)

OPENAI_MODEL = os.getenv(
    "ASSESSMENT_MODEL",
    os.getenv("OPENAI_MODEL", "gpt-5-mini"),
)

OPENAI_ONLY_MODELS = {
    "gpt-4o-mini": "GPT-4o mini",
    "gpt-4.1-mini": "GPT-4.1 mini",
    "gpt-5-mini": "GPT-5 mini",
}

CLAUDE_MODELS = {
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-opus-5-5": "Claude Opus 5.5",
}

GEMINI_MODELS = {
    "gemini-3.8-flash": "Gemini 3.8 Flash",
}

# Provider per model ID: decides which API client is used.
MODEL_PROVIDERS = {
    **{model: "openai" for model in OPENAI_ONLY_MODELS},
    **{model: "anthropic" for model in CLAUDE_MODELS},
    **{model: "google" for model in GEMINI_MODELS},
}
PROVIDER_NAMES = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google Gemini"}

# All selectable models. The name OPENAI_MODELS is kept because the router
# imports it for the model dropdown and for validation.
OPENAI_MODELS = {**OPENAI_ONLY_MODELS, **CLAUDE_MODELS, **GEMINI_MODELS}
AVAILABLE_MODELS = OPENAI_MODELS

# Approximate USD prices per one million tokens; verify current pricing.
# Claude Haiku 5.5: rate for prompts up to 100K tokens (longer prompts cost more).
MODEL_PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00},
    # Introductory price until 2026-12-31; from 2027-01-01: input 1.50, output 7.50.
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
}

# UI descriptions: how each model is expected to approach the anamnesis
# (eight answers → one primary state on the Hawkins scale). These are
# qualitative tendencies based on model class, not measured results; compare
# models on your own test cases before drawing conclusions.
MODEL_DESCRIPTIONS = {
    "gpt-4o-mini": {
        "reasoning": "No reasoning step",
        "speed": "Very fast",
        "analysis": (
            "Classifies directly from the wording of the answers. Tends to follow "
            "explicit emotion words (e.g. 'anxious' → Fear) and may miss quieter "
            "patterns or contradictions across Q1–Q8. Useful as a cheap baseline."
        ),
    },
    "gpt-4.1-mini": {
        "reasoning": "No reasoning step",
        "speed": "Fast",
        "analysis": (
            "Strong at following structured instructions, so it applies the rules "
            "of Prompt B (evidence first, demographics only as context) reliably. "
            "Interpretation stays close to the text; mixed states are named but "
            "weighed less deeply."
        ),
    },
    "gpt-5-mini": {
        "reasoning": "Reasoning model",
        "speed": "Moderate",
        "analysis": (
            "Thinks before answering and weighs the overall pattern rather than "
            "the most frequent emotion word. Better at noticing when, for example, "
            "fear and emerging courage both appear, and at lowering confidence for "
            "ambiguous answers."
        ),
    },
    "claude-haiku-5-5": {
        "reasoning": "Adaptive thinking (default effort: medium)",
        "speed": "Fastest Claude model",
        "analysis": (
            "Built for classification and extraction at low cost. Gives a clear "
            "primary state with short, answer-based evidence. A good choice for "
            "many test runs; for subtle or conflicting answers the larger Claude "
            "models go deeper."
        ),
    },
    "claude-sonnet-5-5": {
        "reasoning": "Adaptive thinking (default effort: high)",
        "speed": "Fast",
        "analysis": (
            "Balances depth and speed. Separates the external situation from the "
            "user's interpretation of it, links evidence to specific questions, and "
            "explains the choice of primary vs. secondary states in calm, "
            "nonjudgmental language."
        ),
    },
    "claude-opus-5-5": {
        "reasoning": "Adaptive thinking, always on (default effort: medium)",
        "speed": "Slower",
        "analysis": (
            "The most thorough Claude option. Expected to handle layered or "
            "contradictory answers best, e.g. self-criticism next to growing "
            "acceptance, and to justify confidence carefully. Highest cost per "
            "assessment in this list."
        ),
    },
    "gemini-3.8-flash": {
        "reasoning": "Thinking model (default level: medium)",
        "speed": "Fast",
        "analysis": (
            "Google's fast reasoning model. Weighs the answers as a whole before "
            "choosing a state, similar to the other thinking models, at a low "
            "price. Availability can vary when the service is under heavy load."
        ),
    },
}

# Upper limit for Claude's response. Claude models think adaptively before
# answering, and thinking tokens count toward this limit.
CLAUDE_MAX_TOKENS = int(os.getenv("CLAUDE_MAX_TOKENS", "8000"))

CONSCIOUSNESS_LEVELS = {
    "Shame": 20,
    "Guilt": 30,
    "Fear": 100,
    "Desire": 125,
    "Anger": 150,
    "Pride": 175,
    "Courage": 200,
    "Willingness": 310,
    "Acceptance": 350,
    "Love": 500,
}
EMOTIONAL_STATES = list(CONSCIOUSNESS_LEVELS)

LIFE_AREAS = {'self_identity': {'name': 'Self & Identity', 'description': 'Personality, appearance, and self-confidence.', 'keywords': ['Personality', 'Appearance', 'Self-confidence']}, 'self_worth_resources': {'name': 'Self-Worth & Resources', 'description': 'Money, possessions, and personal values.', 'keywords': ['Money', 'Possessions', 'Values']}, 'communication_mind': {'name': 'Communication & Mind', 'description': 'Communication, learning, and siblings.', 'keywords': ['Communication', 'Learning', 'Siblings']}, 'family_security': {'name': 'Family & Inner Security', 'description': 'Family, home, and roots.', 'keywords': ['Family', 'Home', 'Roots']}, 'creativity_joy_romance': {'name': 'Creativity, Joy & Romance', 'description': 'Creativity, romance, and pleasure.', 'keywords': ['Creativity', 'Romance', 'Pleasure']}, 'work_routine_wellbeing': {'name': 'Work, Routine & Wellbeing', 'description': 'Work, habits, and health.', 'keywords': ['Work', 'Habits', 'Health']}, 'relationships_partnership': {'name': 'Relationships & Partnership', 'description': 'Partnership, marriage, and cooperation.', 'keywords': ['Partnership', 'Marriage', 'Cooperation']}, 'intimacy_loss_transformation': {'name': 'Intimacy, Loss & Transformation', 'description': 'Intimacy, sexuality, and transformation.', 'keywords': ['Intimacy', 'Sexuality', 'Transformation']}, 'meaning_beliefs_expansion': {'name': 'Meaning, Beliefs & Expansion', 'description': 'Philosophy, spirituality, and travel.', 'keywords': ['Philosophy', 'Spirituality', 'Travel']}, 'career_purpose_achievement': {'name': 'Career, Purpose & Achievement', 'description': 'Career, reputation, and achievement.', 'keywords': ['Career', 'Reputation', 'Achievement']}, 'friendship_community': {'name': 'Friendship & Community', 'description': 'Friendship, community, and aspirations.', 'keywords': ['Friendship', 'Community', 'Aspirations']}, 'subconscious_surrender': {'name': 'Subconscious & Surrender', 'description': 'Unconscious patterns, solitude, and surrender.', 'keywords': ['Unconscious patterns', 'Solitude', 'Surrender']}}


QUESTIONS = {'self_identity': ['In which recent situation were you most aware of how you present yourself to others?', 'What did you feel when you noticed how someone reacted to you?', 'Which part of yourself do you find easiest to show, and which part do you tend to hide?', 'When do you most often doubt your own abilities or worth?', 'What do you tell yourself when you make a mistake or receive criticism?', 'How do you behave when you want others to like or approve of you?', 'What would you do differently if you felt more comfortable being yourself?', 'What feeling comes up when you imagine being seen by others without trying to impress them?'], 'self_worth_resources': ['What is your current situation with money, possessions, or material security?', 'What feelings arise when you check your bank balance or think about your income?', 'When do you compare your financial situation or possessions with those of other people?', 'How do you feel when you spend money on yourself or something you enjoy?', 'What thoughts arise when you need to ask for payment, negotiate a price, or request a raise?', 'What do you fear might happen if your material security changed?', 'How much does your sense of personal value depend on what you own or earn?', 'What would help you distinguish your personal worth from your financial circumstances?'], 'communication_mind': ['What recent conversation has stayed on your mind, and why?', 'What do you feel when you need to express an opinion that someone may disagree with?', 'In which situations do you hold back a question, thought, or feeling?', 'What happens inside you when someone misunderstands or criticizes what you said?', 'When do you notice yourself replaying conversations or imagining what you should have said?', 'How do you usually respond when a discussion becomes uncomfortable?', 'What is difficult for you about listening to a different point of view?', "What could change if you allowed yourself to communicate honestly without needing to control the other person's reaction?"], 'family_security': ['What current family situation or memory affects you most at the moment?', 'What feelings arise when you think about your childhood home or family environment?', 'Which expectations from your family still influence your choices today?', 'How do you feel when you disagree with a parent or another close family member?', "In what situations do you feel responsible for another family member's emotions or wellbeing?", 'How comfortable are you setting boundaries with family, and what makes it difficult?', 'What helps you feel safe, settled, and at home in your life today?', 'What would you like to accept or release about your family history without denying what happened?'], 'creativity_joy_romance': ['What activity recently gave you a sense of enjoyment, play, or creative energy?', 'What feelings arise when you share something you have created with other people?', 'When do you turn an enjoyable activity into a task you must perform well?', 'What happens when you are the centre of attention or receive admiration?', 'In romantic situations, what do you most hope the other person will think or feel about you?', 'What feelings arise when you show someone that you are attracted to them?', 'What tends to stop you from doing something simply because it brings you joy?', 'What might you allow yourself to enjoy if you did not need to prove anything or guarantee a particular outcome?'], 'work_routine_wellbeing': ['Which part of your daily work or routine currently creates the most pressure?', 'What feelings arise when you look at your tasks and responsibilities for the day?', 'When do you postpone a task, and what do you experience just before postponing it?', 'How do you react when your work contains a mistake or does not meet your expectations?', 'What happens when you need rest but still have things left to do?', 'Which daily habit supports you, and which habit leaves you feeling worse?', 'How do you respond when your body signals tiredness, stress, or the need for a break?', 'What could a more balanced and realistic day look like without requiring everything to be perfect?'], 'relationships_partnership': ['What relationship situation is most important to you right now?', 'What feelings arise when you want closeness or reassurance from a partner?', 'How do you react when the other person is distant, unavailable, or disagrees with you?', 'What do you fear might happen if you express a need or set a boundary?', 'Which expectations do you have of a partner that are difficult to communicate openly?', 'How do you usually handle conflict: speak directly, withdraw, appease, or react in another way?', 'When do you feel most able to be yourself in a relationship, and when do you feel you must adapt?', "What feeling could you acknowledge in yourself before trying to change your partner's response?"], 'intimacy_loss_transformation': ['What situation involving intimacy, trust, shared resources, or a major change is affecting you?', 'What feelings arise when you consider becoming emotionally or physically vulnerable with someone?', 'What helps you feel safe enough to communicate your boundaries and needs?', 'When do you notice a desire to control an outcome because uncertainty feels uncomfortable?', 'What loss, ending, or change has been difficult for you to accept?', 'What thoughts or feelings arise when you depend on another person or allow them to depend on you?', 'How do you respond when trust is strained or when you feel exposed?', 'What might letting go mean here while still respecting your boundaries and taking practical care of yourself?'], 'meaning_beliefs_expansion': ['What question about meaning, faith, or your direction in life occupies you most right now?', 'What beliefs give you comfort or a sense of certainty?', 'What do you feel when an experience challenges a belief that matters to you?', "When do you feel pressure to find a single, definite answer about your life's purpose?", 'How do you respond when you encounter a worldview that differs strongly from yours?', 'What new experience, study, or journey has changed how you see the world?', 'Are there spiritual or philosophical expectations you place on yourself that create pressure?', 'What could it feel like to remain curious without needing to resolve every question immediately?'], 'career_purpose_achievement': ['What career goal, professional decision, or public responsibility is most important to you now?', 'What feelings arise when you think about your professional progress or reputation?', 'What does success mean to you, and whose expectations influence that definition?', 'What do you tell yourself when you fall short of a goal or compare yourself with a successful person?', 'How do you feel when you need to take responsibility, lead others, or be visible?', 'Is there a goal you pursue mainly for recognition or approval? What is that experience like?', 'What fear or uncertainty makes it difficult to take your next professional step?', "What would meaningful achievement look like if it reflected your values rather than only other people's approval?"], 'friendship_community': ['What recent interaction with a friend, group, or community has affected you emotionally?', 'How do you feel when you enter a group where you do not know many people?', 'When do you feel included and accepted, and what makes those moments different?', 'What do you do when you fear that a friend may be disappointed in you?', 'How comfortable are you initiating contact or asking someone to spend time with you?', 'What feelings arise when friends achieve something you also want?', 'In which groups do you feel you can be yourself, and where do you feel you must fit in?', 'What is one small step toward connection you could take without requiring a guaranteed response?'], 'subconscious_surrender': ['What feeling or concern keeps returning even when you try to distract yourself from it?', 'When you are alone and things become quiet, what thoughts or feelings tend to appear?', 'What do you usually do when an uncomfortable emotion arises unexpectedly?', 'Is there a situation you avoid because you are unsure what feelings it might bring up?', 'What are you trying to control even though you cannot fully determine the outcome?', 'What does taking time alone feel like for you: restorative, uncomfortable, lonely, or something else?', 'What expectation about yourself or life is especially difficult to loosen your grip on?', 'What would it mean to acknowledge your current experience without judging it or forcing an immediate solution?']}


QUESTION_EXAMPLES = {'self_identity': ['During a meeting, I noticed that I spoke more confidently than I felt because I wanted my colleagues to see me as competent.', 'When a colleague looked away while I was speaking, I felt embarrassed and immediately wondered whether I had said something foolish.', 'I easily show my sense of humour and practical skills, but I tend to hide uncertainty because I worry that people will lose respect for me.', 'I doubt myself most when I compare my progress with people who seem more successful or socially confident.', "My first thought is often, 'I should have known better.' After some time, I can usually remind myself that mistakes are part of learning.", 'I sometimes agree too quickly, explain myself at length, or avoid expressing an unpopular opinion.', 'I would speak more honestly, ask questions without feeling ashamed, and stop trying to appear certain when I am not.', 'I feel exposed at first, but also relieved at the thought of not having to perform all the time.'], 'self_worth_resources': ['My income is limited at the moment, so I monitor my spending carefully. I have enough for essentials, but unexpected costs make me nervous.', 'I feel tense before opening the app and then either relieved or worried, depending on the number I see.', 'I notice it when friends talk about buying a home or taking expensive holidays. I can feel behind even though I do not know their full circumstances.', 'I enjoy it while choosing the item, but sometimes feel guilty afterward and wonder whether I should have saved the money.', 'I worry that I will sound demanding or that the other person will reject me, so I sometimes ask for less than I believe is fair.', 'I fear losing my independence and having to rely on other people, which would make me feel vulnerable.', 'More than I would like. When my income is low, I sometimes interpret it as evidence that I am not doing enough with my life.', 'Remembering the ways I contribute through care, creativity, and reliability would help me see that income is one part of life, not a measure of my worth.'], 'communication_mind': ['I keep thinking about a conversation where I did not explain my idea clearly. I replay it because I wish I had sounded more confident.', 'I feel nervous and anticipate conflict, although part of me also wants to be honest.', 'I often stay quiet in groups when I think my question might be obvious or might interrupt the flow.', 'My chest tightens and I want to defend myself immediately. Later, I can usually consider whether there was a misunderstanding on both sides.', 'It happens most after meetings or difficult messages, especially in the evening when I have fewer distractions.', 'I tend to become quiet or over-explain. I am learning to pause and ask what the other person means instead.', 'I sometimes interpret disagreement as a sign that I have failed to persuade someone, rather than as an opportunity to understand their perspective.', 'I could say what I mean more clearly, accept that others may disagree, and spend less time trying to guess how every sentence will be received.'], 'family_security': ['A recent phone call with a family member brought back the feeling that I am expected to solve problems even when I am already overwhelmed.', 'I feel both warmth about familiar memories and sadness about times when emotions were not discussed openly.', 'I still feel pressure to choose a stable path and avoid decisions that might worry or disappoint my family.', 'I feel guilty and tense, and I often soften my opinion to keep the conversation peaceful.', 'When someone is upset, I quickly try to fix the problem or reassure them, even if they have not asked me to.', 'I can set boundaries about practical matters, but emotional boundaries are harder because I fear being seen as selfish.', 'A quiet home, predictable routines, a few trusted people, and time outdoors help me feel grounded.', 'I would like to accept that some things were missing in my upbringing while letting go of the belief that I must keep proving myself to earn approval.'], 'creativity_joy_romance': ['Cooking a new recipe recently made me feel absorbed and playful because I focused on experimenting rather than getting everything right.', 'I feel excited but also exposed, because the work reflects something personal and I cannot control how people respond.', 'When I start comparing my results with professionals or decide that a hobby should become productive, I lose some of the fun.', 'I enjoy being appreciated, but I also become self-conscious and wonder whether I can live up to the impression I have made.', 'I hope they find me interesting, kind, and attractive, and I worry that my nervousness will make me seem less confident.', 'I feel excitement mixed with fear of rejection, so I sometimes wait for a sign that it is safe before being direct.', 'I tell myself that I should be doing something more useful, or I worry that I will not be good at it.', 'I would make art, flirt more naturally, and try new activities without turning each experience into a test of my ability.'], 'work_routine_wellbeing': ['Unclear priorities create the most pressure because I try to handle everything at once and then struggle to decide where to begin.', 'I feel overwhelmed when the list looks long, followed by frustration with myself for not starting immediately.', 'I postpone tasks when they feel ambiguous or when I fear doing them badly. Just before avoiding them, I feel tension and look for an easier activity.', 'I initially criticise myself and focus on what went wrong. Once I calm down, I can usually identify a practical correction.', 'I feel guilty while resting and keep mentally listing unfinished tasks, so the break does not always restore my energy.', 'A short morning walk helps me feel clearer, while scrolling on my phone late at night leaves me tired and distracted.', 'I often push through at first and notice the cost later. I am trying to pause earlier instead of waiting until I am exhausted.', 'I would choose three main priorities, schedule breaks, and accept that some tasks can wait until tomorrow.'], 'relationships_partnership': ['I want to build a closer connection with someone I am dating, but I am unsure how openly to express what I want.', 'I feel longing and tenderness, along with anxiety that asking for reassurance might make me seem needy.', 'I tend to analyse their messages and wonder whether I did something wrong. Sometimes I withdraw instead of asking directly.', 'I fear disappointing the other person or causing them to leave, even when the need I want to express is reasonable.', 'I hope for consistency, affection, and honest communication, but I sometimes expect the other person to notice these needs without my saying them.', 'My first instinct is to avoid conflict or make peace quickly. I want to learn to stay present and discuss the issue without blaming either person.', 'I feel most myself when we can laugh and speak openly. I adapt too much when I fear that a disagreement will threaten the connection.', 'I could acknowledge my fear of rejection and soothe myself before asking for clarification or reassurance.'], 'intimacy_loss_transformation': ['I am trying to become more emotionally open with someone, but uncertainty about how they will respond makes me cautious.', 'I feel curiosity and desire, but also fear of being judged or losing control of how I am perceived.', "A calm conversation, mutual respect, time to build trust, and knowing that 'no' will be accepted without pressure.", 'I notice it when I repeatedly check for messages or try to predict whether a relationship will work before we have talked openly.', 'A friendship that gradually faded has been hard to accept because I keep wondering whether I could have prevented it.', 'I appreciate mutual support, but I worry that depending on someone could make me vulnerable or that I might become responsible for too much.', 'I become guarded and look for signs that I might be hurt. It takes time for me to explain what bothered me directly.', "It could mean accepting that I cannot guarantee another person's choices, while communicating clearly, moving at a pace that feels safe, and protecting my boundaries."], 'meaning_beliefs_expansion': ['I am wondering what kind of work and contribution would feel meaningful rather than merely impressive to other people.', 'I find comfort in believing that learning from experience matters and that I do not need to understand everything immediately.', 'I feel unsettled and defensive at first, then curious if I give myself time to consider the evidence.', 'I feel it when I compare my life with people who seem to have a clear calling or when I worry that time is passing.', "I sometimes want to defend my position straight away, but I am trying to ask questions and understand the experiences behind the other person's view.", 'Learning about a different culture helped me see that many habits I considered universal are shaped by the environment I grew up in.', 'I sometimes expect myself to remain calm and accepting all the time, and then judge myself when I feel anger or fear.', 'It might feel lighter and more open. I could explore ideas without treating uncertainty as proof that I am lost.'], 'career_purpose_achievement': ['My main goal is to move into a role where I can combine technical learning with project work and communication.', 'I feel motivated by what I have learned, but anxious when I compare my current position with the career path I expected to have by now.', 'Success means doing useful work, earning a stable living, and having room for a life outside work. Some of my definition still comes from family and social expectations.', 'I sometimes tell myself I am behind. A more balanced view is that people have different starting points, resources, and timelines.', 'I feel engaged when the goal is clear, but nervous about being judged if the outcome is uncertain.', 'Part of me wants a prestigious title because I imagine it would prove that I am capable. That motivation feels exciting briefly but also exhausting.', 'I worry that I will choose the wrong direction or discover that I am not as capable as I hope, so I sometimes delay applying or sharing my work.', 'It would mean building skills, contributing to a team, earning enough to be independent, and choosing work that fits my values and energy.'], 'friendship_community': ['I enjoyed a group gathering but felt disappointed afterward because I did not manage to have the deeper conversations I had hoped for.', 'I feel curious but self-conscious, and I spend too much time wondering how to join a conversation.', 'I feel included when people ask follow-up questions, remember something I said, and make room for different opinions.', 'I often send extra explanations or offer to help, even when a simple honest conversation would be enough.', 'I can do it when I have a clear reason, but a casual invitation feels risky because I might interpret a decline as personal rejection.', 'I feel happy for them and sometimes envious or sad about my own progress. I am trying to let both feelings exist without judging myself.', 'I feel more natural in small groups built around a shared interest. In status-focused groups, I monitor myself and try to appear more successful.', 'I could message one person I enjoyed talking with and suggest a coffee, while accepting that their schedule or response is outside my control.'], 'subconscious_surrender': ['A recurring concern is that I am falling behind in life. It often returns when I am tired or have spent too much time comparing myself with others.', 'At first I feel restless, then worries about the future and a sense of loneliness tend to surface.', 'I usually distract myself with my phone or work. Sometimes I can pause, name the feeling, and notice where it appears in my body.', 'I sometimes avoid contacting someone I care about because I fear rejection and do not want to experience the disappointment.', 'I try to control how others perceive me and whether plans will work out, even though their reactions and many circumstances are not mine to decide.', 'It can be restorative when I choose it deliberately, but uncomfortable when I am alone because I feel excluded or uncertain about my future.', 'I find it difficult to release the expectation that I should already have achieved certain milestones by this age.', 'It would mean admitting that I feel worried and lonely today without calling myself a failure, then choosing one kind and practical next step.']}


# Prompt A: detailed baseline.
SYSTEM_PROMPT = """
You are the assessment engine of Letting Go AI. Analyze a user's answers
about the selected life area. The selected life area and the eight answers
will be provided in the user message.

Use David R. Hawkins' "Letting Go: The Pathway of Surrender" and Map of
Consciousness only as a conceptual and spiritual framework. It is not a
scientifically validated psychological measurement system. Do not present
the assessment as a diagnosis, medical assessment, or objective measurement.

CORE PRINCIPLES
1. Use the user's own answers as the primary evidence.
2. Do not infer an emotional state from age, gender, education, occupation,
   employment status, relationship status, housing status, or other demographics.
3. Focus on emotions, motivations, fears, desires, frustrations, resistance,
   needs, and willingness to take constructive action.
4. Distinguish the external situation from the user's interpretation and feelings.
5. Identify exactly one primary emotional state and up to three secondary states.
6. Do not simply select the most frequently mentioned emotion; consider the
   overall pattern and context.
7. Provide concrete evidence and refer to question IDs Q1–Q8. Never invent
   quotations, circumstances, experiences, or motives.
8. If answers are ambiguous or contradictory, lower confidence accordingly.
9. Confidence is a subjective confidence in this interpretation, not a
   statistically calibrated probability.
10. Use calm, reflective, nonjudgmental language. Do not portray the state as
    a permanent personality trait or as evidence that the user is inferior.

CONCEPTUAL REFERENCE VALUES
Shame 20; Guilt 30; Fear 100; Desire 125; Anger 150; Pride 175;
Courage 200; Willingness 310; Acceptance 350; Love 500.
These are conceptual values, not objective measurements. The application
will map the primary state to its reference value.

LET-GO APPROACH
Encourage awareness of feelings, allowing them to be present without
suppression, noticing resistance, and considering constructive next steps.
Do not encourage denial, suppression, bypassing, or forcibly eliminating
emotions. Do not assume every difficulty can be solved through emotional
change; practical constraints may be real.

OUTPUT
Return only JSON matching the provided schema exactly. Keep the explanation
concise and specific. Do not add Markdown or extra fields.
"""

# Prompt B: priority-based and label-based.
PRIORITY_LABEL_SYSTEM_PROMPT = """
ROLE
You are the emotional assessment engine of Letting Go AI. Assess answers
about the life area named in the user message using the Hawkins framework
as a conceptual lens, not as a scientifically validated measurement.

INSTRUCTION
Identify one dominant emotional state expressed in the user's eight answers.
Choose exactly one primary state from Shame, Guilt, Fear, Desire, Anger,
Pride, Courage, Willingness, Acceptance, Love. Identify up to three secondary
states only when the answers support them.

PRIORITY-BASED RULES
Priority 1 — Evidence: Use only evidence in the answers. Do not invent
facts, quotes, experiences, motives, or context. Refer to Q1–Q8.
Priority 2 — Safety: Do not diagnose or present this as an objective or
scientifically validated measurement. Use respectful, nonjudgmental language.
Priority 3 — Classification: Select one primary state; secondary states
must have evidence. Lower confidence when answers are ambiguous.
Priority 4 — Context: Demographics and external circumstances must not by
themselves determine the emotional classification. Acknowledge practical
constraints where relevant.
Priority 5 — Non-permanence: Describe a possible current pattern, not a
permanent personality trait.
Priority 6 — Conceptual reference only: Shame 20; Guilt 30; Fear 100;
Desire 125; Anger 150; Pride 175; Courage 200; Willingness 310;
Acceptance 350; Love 500. These are not objective scientific measurements.
The application assigns the mapped reference value.

LET-GO APPROACH
Do not advise emotional suppression, denial, bypassing, or forced release.
Use awareness, acceptance of the present feeling, and realistic next steps.

OUTPUT LENGTH CONTROL
Keep explanation ideally within 60 words. Avoid repetition and generic advice.

LABEL-BASED OUTPUT
Return exactly the supplied JSON schema fields:
primary_emotional_state, secondary_emotional_states, consciousness_level,
confidence, main_evidence, explanation, growth_potentials.
main_evidence must be grounded in the answers and reference question IDs.
confidence must be between 0 and 1. Return JSON only, with no extra fields.
"""

# Shared addition for both prompts: growth potentials above the current state.
GROWTH_POTENTIAL_INSTRUCTIONS = """
GROWTH POTENTIALS
Also return growth_potentials: one or two states ABOVE the primary state on
the scale (Shame 20 … Love 500) for which the answers already show a seed,
for example a moment of willingness, a first step despite fear, or a
softer, more accepting view of a situation.
- Prefer the next reachable state; skip levels only when the answers clearly
  support it. Order them from lower to higher.
- evidence: one sentence naming the seed in the answers, with question IDs
  (Q1–Q8, or F for a refinement). Never invent evidence.
- steps: two or three small, concrete, realistic steps in the Let-Go spirit
  (notice the feeling, allow it without judging, release resistance, take one
  practical action). No forced positivity, no promises of outcomes.
- Describe potentials as possibilities, not as targets the user must reach.
- If the primary state is Love or no seed is visible, return an empty list.
"""

SYSTEM_PROMPTS = {
    "baseline": SYSTEM_PROMPT.rstrip() + "\n" + GROWTH_POTENTIAL_INSTRUCTIONS,
    "priority_label": PRIORITY_LABEL_SYSTEM_PROMPT.rstrip() + "\n" + GROWTH_POTENTIAL_INSTRUCTIONS,
}
PROMPT_VERSIONS = {
    "baseline": "Prompt A - Baseline",
    "priority_label": "Prompt B - Priority-Based & Label-Based",
}

ASSESSMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "primary_emotional_state": {
            "type": "string",
            "enum": EMOTIONAL_STATES,
        },
        "secondary_emotional_states": {
            "type": "array",
            "items": {"type": "string", "enum": EMOTIONAL_STATES},
        },
        "consciousness_level": {
            "type": "integer",
            "enum": list(CONSCIOUSNESS_LEVELS.values()),
        },
        "confidence": {"type": "number"},
        "main_evidence": {
            "type": "array",
            "items": {"type": "string"},
        },
        "explanation": {"type": "string"},
        "growth_potentials": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "state": {"type": "string", "enum": EMOTIONAL_STATES},
                    "evidence": {"type": "string"},
                    "steps": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["state", "evidence", "steps"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "primary_emotional_state",
        "secondary_emotional_states",
        "consciousness_level",
        "confidence",
        "main_evidence",
        "explanation",
        "growth_potentials",
    ],
    "additionalProperties": False,
}


def build_assessment_prompt(
    age,
    gender,
    occupation,
    employment_status,
    education,
    relationship_status,
    answers,
    life_area="Work",
    additional_notes="",
):
    """Build the user prompt for the selected life area."""
    if not isinstance(answers, (list, tuple)) or len(answers) != 8:
        raise ValueError("The anamnesis must contain exactly 8 answers.")

    raw_area = str(life_area or "").strip().lower()
    key = raw_area.replace(" ", "_")
    # Accept internal keys, display names, and the legacy Work/Housing names.
    aliases = {
        "work": "work_routine_wellbeing",
        "housing": "family_security",
        "wohnsituation": "family_security",
    }
    key = aliases.get(raw_area, aliases.get(key, key))
    if key not in LIFE_AREAS:
        name_to_key = {v["name"].strip().lower(): k for k, v in LIFE_AREAS.items()}
        key = name_to_key.get(raw_area, "")
    if not key:
        raise ValueError(f"Unsupported life area: {life_area}")

    question_list = QUESTIONS[key]
    parts = [
        f'Selected life area: {LIFE_AREAS[key]["name"]}',
        f'Description: {LIFE_AREAS[key]["description"]}',
        "",
        "USER CONTEXT (context only; do not infer emotions from demographics)",
        f"Age: {age}",
        f"Gender: {gender}",
        f"Occupation: {occupation}",
        f"Employment status: {employment_status}",
        f"Education: {education}",
        f"Relationship status: {relationship_status}",
        "",
        "ANAMNESIS ANSWERS",
        "",
    ]
    for i, (question, answer) in enumerate(zip(question_list, answers), start=1):
        parts.extend([f"Q{i}: {question}", f"Answer: {str(answer).strip()}", ""])
    notes = str(additional_notes or "").strip()
    if notes:
        parts.extend([
            "Q9 (optional): Anything else about this life area that the questions did not cover?",
            f"Answer: {notes}",
            "(Q9 is the user's own addition; treat it as evidence like Q1–Q8 and cite it as Q9.)",
            "",
        ])
    parts.append("Assess the answers according to the system instructions.")
    return "\n".join(parts)


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"OPENAI_API_KEY is missing. Add it to the project .env file: {ENV_FILE}"
        )
    return OpenAI(api_key=api_key)


def get_anthropic_client():
    if Anthropic is None:
        raise RuntimeError(
            "The 'anthropic' package is not installed. Run: pip install anthropic"
        )
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"ANTHROPIC_API_KEY is missing. Add it to the project .env file: {ENV_FILE}"
        )
    return Anthropic(api_key=api_key)


def get_gemini_client():
    if genai is None:
        raise RuntimeError(
            "The 'google-genai' package is not installed. Run: pip install google-genai"
        )
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"GEMINI_API_KEY is missing. Add it to the project .env file: {ENV_FILE}"
        )
    return genai.Client(api_key=api_key)


def build_portable_schema(strip_additional_properties=False):
    """
    Copy of ASSESSMENT_SCHEMA for Claude and Gemini structured outputs.
    The integer enum is removed for compatibility; validate_assessment()
    sets consciousness_level from the primary state anyway.
    """
    schema = copy.deepcopy(ASSESSMENT_SCHEMA)
    schema["properties"]["consciousness_level"].pop("enum", None)
    if strip_additional_properties:
        schema.pop("additionalProperties", None)
        schema["properties"]["growth_potentials"]["items"].pop("additionalProperties", None)
    return schema


def strip_additional_properties(schema):
    """Deep copy of a JSON schema without any additionalProperties keys (for Gemini)."""
    if isinstance(schema, dict):
        return {k: strip_additional_properties(v) for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(schema, list):
        return [strip_additional_properties(v) for v in schema]
    return schema


def build_claude_schema():
    return build_portable_schema()


def call_openai(selected_model, system_prompt, user_prompt, schema=None, schema_name="life_area_emotional_assessment"):
    """Return (output_text, input_tokens, output_tokens) from OpenAI."""
    client = get_openai_client()
    response = client.responses.create(
        model=selected_model,
        instructions=system_prompt,
        input=user_prompt,
        text={
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": schema or ASSESSMENT_SCHEMA,
            }
        },
    )
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", 0) if usage else 0
    output_tokens = getattr(usage, "output_tokens", 0) if usage else 0
    return response.output_text, input_tokens, output_tokens


def call_claude(selected_model, system_prompt, user_prompt, schema=None, schema_name=None):
    """Return (output_text, input_tokens, output_tokens) from Anthropic."""
    client = get_anthropic_client()
    response = client.messages.create(
        model=selected_model,
        max_tokens=CLAUDE_MAX_TOKENS,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": schema or build_claude_schema(),
            }
        },
    )
    if getattr(response, "stop_reason", None) == "max_tokens":
        raise ValueError(
            "Claude stopped before finishing the assessment. "
            "Increase CLAUDE_MAX_TOKENS in the .env file."
        )
    # The response can also contain thinking blocks; only text blocks hold the JSON.
    output_text = "".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    )
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", 0) if usage else 0
    output_tokens = getattr(usage, "output_tokens", 0) if usage else 0
    return output_text, input_tokens, output_tokens


def call_gemini(selected_model, system_prompt, user_prompt, schema=None, schema_name=None):
    """Return (output_text, input_tokens, output_tokens) from Google Gemini."""
    client = get_gemini_client()
    response = client.models.generate_content(
        model=selected_model,
        contents=user_prompt,
        config={
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "response_json_schema": (
                strip_additional_properties(schema) if schema
                else build_portable_schema(strip_additional_properties=True)
            ),
        },
    )
    usage = getattr(response, "usage_metadata", None)
    input_tokens = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
    # Thinking tokens are billed as output tokens.
    output_tokens = (
        (getattr(usage, "candidates_token_count", 0) or 0)
        + (getattr(usage, "thoughts_token_count", 0) or 0)
    ) if usage else 0
    return response.text, input_tokens, output_tokens


def calculate_estimated_cost(model, input_tokens, output_tokens):
    pricing = MODEL_PRICING.get(model)
    if pricing is None:
        return {"input_cost": None, "output_cost": None, "total_cost": None}
    input_cost = input_tokens * pricing["input"] / 1_000_000
    output_cost = output_tokens * pricing["output"] / 1_000_000
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def next_state_above(state):
    """The next higher state on the scale, or None at the top."""
    ordered = sorted(CONSCIOUSNESS_LEVELS, key=CONSCIOUSNESS_LEVELS.get)
    index = ordered.index(state)
    return ordered[index + 1] if index + 1 < len(ordered) else None


def normalize_growth_potentials(potentials, primary):
    """
    Keep at most two valid potentials above the primary state, ordered from
    lower to higher. Without any, fall back to the next state on the scale
    (without evidence or steps) so the UI can still show the direction.
    """
    primary_level = CONSCIOUSNESS_LEVELS[primary]
    cleaned, seen = [], set()
    for item in potentials if isinstance(potentials, list) else []:
        if not isinstance(item, dict):
            continue
        state = item.get("state")
        if state not in CONSCIOUSNESS_LEVELS or state in seen:
            continue
        if CONSCIOUSNESS_LEVELS[state] <= primary_level:
            continue
        steps = [str(step).strip() for step in item.get("steps", []) if str(step).strip()][:3]
        cleaned.append({
            "state": state,
            "consciousness_level": CONSCIOUSNESS_LEVELS[state],
            "evidence": str(item.get("evidence", "")).strip(),
            "steps": steps,
        })
        seen.add(state)
    cleaned.sort(key=lambda item: item["consciousness_level"])
    cleaned = cleaned[:2]
    if not cleaned:
        fallback = next_state_above(primary)
        if fallback:
            cleaned = [{
                "state": fallback,
                "consciousness_level": CONSCIOUSNESS_LEVELS[fallback],
                "evidence": "",
                "steps": [],
            }]
    return cleaned


def validate_assessment(assessment):
    if not isinstance(assessment, dict):
        raise ValueError("The assessment must be a JSON object.")

    required = [
        "primary_emotional_state",
        "secondary_emotional_states",
        "consciousness_level",
        "confidence",
        "main_evidence",
        "explanation",
    ]
    missing = [key for key in required if key not in assessment]
    if missing:
        raise ValueError("Missing assessment fields: " + ", ".join(missing))

    primary = assessment["primary_emotional_state"]
    if primary not in CONSCIOUSNESS_LEVELS:
        raise ValueError(f"Invalid primary emotional state: {primary}")
    assessment["consciousness_level"] = CONSCIOUSNESS_LEVELS[primary]

    secondary = assessment["secondary_emotional_states"]
    if not isinstance(secondary, list):
        raise ValueError("secondary_emotional_states must be a list.")
    assessment["secondary_emotional_states"] = [
        state for state in secondary
        if state in CONSCIOUSNESS_LEVELS and state != primary
    ][:3]

    confidence = assessment["confidence"]
    if not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a number.")
    assessment["confidence"] = max(0.0, min(1.0, float(confidence)))

    if not isinstance(assessment["main_evidence"], list):
        raise ValueError("main_evidence must be a list.")
    if not isinstance(assessment["explanation"], str):
        raise ValueError("explanation must be a string.")
    assessment["growth_potentials"] = normalize_growth_potentials(
        assessment.get("growth_potentials"), primary
    )
    return assessment


def analyze_with_openai(user_prompt, model=None, prompt_version="baseline", extra_instructions=""):
    """Return (assessment, metrics) for one model/prompt combination."""
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError("user_prompt must be a non-empty string.")

    selected_model = model or OPENAI_MODEL
    if selected_model not in OPENAI_MODELS:
        raise ValueError(
            f"Unsupported model: {selected_model}. "
            f"Available models: {', '.join(OPENAI_MODELS)}"
        )
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(
            f"Unsupported prompt version: {prompt_version}. "
            f"Available prompts: {', '.join(PROMPT_VERSIONS)}"
        )

    provider = MODEL_PROVIDERS[selected_model]
    provider_name = PROVIDER_NAMES[provider]
    call = {
        "openai": call_openai,
        "anthropic": call_claude,
        "google": call_gemini,
    }[provider]

    system_prompt = SYSTEM_PROMPTS[prompt_version]
    if extra_instructions:
        system_prompt = system_prompt.rstrip() + "\n\n" + extra_instructions.strip() + "\n"

    start = time.perf_counter()
    output_text, input_tokens, output_tokens = call(
        selected_model, system_prompt, user_prompt
    )
    latency = time.perf_counter() - start

    if not output_text:
        raise ValueError(f"The {provider_name} API returned an empty assessment.")
    try:
        assessment = json.loads(output_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"The {provider_name} API did not return valid JSON.") from exc

    assessment = validate_assessment(assessment)
    costs = calculate_estimated_cost(selected_model, input_tokens, output_tokens)

    metrics = {
        "provider": provider,
        "model": selected_model,
        "prompt_version": prompt_version,
        "prompt_name": PROMPT_VERSIONS[prompt_version],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency_seconds": round(latency, 4),
        "latency_ms": round(latency * 1000, 2),
        "input_cost": costs["input_cost"],
        "output_cost": costs["output_cost"],
        "total_cost": costs["total_cost"],
        "estimated_cost_usd": costs["total_cost"],
    }
    return assessment, metrics


def analyze_work_anamnesis(
    age,
    gender,
    occupation,
    employment_status,
    education,
    relationship_status,
    answers,
    model=None,
    prompt_version="baseline",
    life_area="Work",
    additional_notes="",
):
    """
    Compatibility name retained for existing router imports.
    The life_area argument accepts an internal key or any configured display name.
    """
    user_prompt = build_assessment_prompt(
        age=age,
        gender=gender,
        occupation=occupation,
        employment_status=employment_status,
        education=education,
        relationship_status=relationship_status,
        answers=answers,
        life_area=life_area,
        additional_notes=additional_notes,
    )
    assessment, metrics = analyze_with_openai(
        user_prompt=user_prompt,
        model=model,
        prompt_version=prompt_version,
    )
    metrics["life_area"] = life_area
    assessment["metrics"] = metrics
    return assessment


def analyze_life_area(
    age,
    gender,
    occupation,
    employment_status,
    education,
    relationship_status,
    answers,
    life_area,
    model=None,
    prompt_version="baseline",
    additional_notes="",
):
    """Generic alias for new code; existing Work callers remain compatible."""
    return analyze_work_anamnesis(
        age=age,
        gender=gender,
        occupation=occupation,
        employment_status=employment_status,
        education=education,
        relationship_status=relationship_status,
        answers=answers,
        model=model,
        prompt_version=prompt_version,
        life_area=life_area,
        additional_notes=additional_notes,
    )


# ---------------------------------------------------------------------------
# Refinement: user feedback on the first result → final assessment
# ---------------------------------------------------------------------------
FEEDBACK_FIT_LABELS = {
    "yes": "Fits",
    "partly": "Partly fits",
    "no": "Does not fit",
}

REFINEMENT_INSTRUCTIONS = """
REFINEMENT ROUND
The user has seen a first assessment and given feedback on how well it
matches their subjective experience. Produce the FINAL assessment.

1. Re-read all eight answers (Q1–Q8) together with the user's feedback.
   Treat the free-text refinement as additional first-person evidence and
   cite it as "F" in main_evidence, just like Q1–Q8.
2. The user's subjective view matters and may correct a misreading of the
   answers. However, do not adopt a suggested state automatically: choose it
   only if the answers and the refinement together support it. If you keep
   the first primary state, explain respectfully why.
3. If the user rejected the first result, do not simply repeat it with
   different wording; reconsider the overall pattern.
4. In the explanation, begin with one sentence that states what changed
   compared with the first assessment (or that it was confirmed) and why.
5. All core principles and output rules from above still apply.
"""


def _summarize_previous_assessment(previous):
    """Reduce the first assessment to the fields the model needs."""
    if not isinstance(previous, dict):
        raise ValueError("The first assessment is missing or invalid.")
    primary = previous.get("primary_emotional_state")
    if primary not in CONSCIOUSNESS_LEVELS:
        raise ValueError("The first assessment has an invalid primary state.")
    return {
        "primary_emotional_state": primary,
        "consciousness_level": CONSCIOUSNESS_LEVELS[primary],
        "secondary_emotional_states": [
            s for s in previous.get("secondary_emotional_states", []) if s in CONSCIOUSNESS_LEVELS
        ][:3],
        "confidence": previous.get("confidence"),
        "main_evidence": [str(e) for e in previous.get("main_evidence", [])][:8],
        "explanation": str(previous.get("explanation", "")),
        "growth_potentials": [
            {"state": p.get("state"), "evidence": p.get("evidence", ""), "steps": p.get("steps", [])}
            for p in previous.get("growth_potentials", []) if isinstance(p, dict)
        ][:2],
    }


def build_refinement_prompt(base_prompt, previous_assessment, feedback):
    """Append the first assessment and the user's feedback to the original prompt."""
    previous = _summarize_previous_assessment(previous_assessment)
    fit = lambda key: FEEDBACK_FIT_LABELS.get(feedback.get(key), "Not answered")  # noqa: E731
    suggested = feedback.get("suggested_state")
    suggested_text = suggested if suggested in CONSCIOUSNESS_LEVELS else "No suggestion"
    refinement_text = str(feedback.get("refinement_text") or "").strip() or "No additional text."

    parts = [
        base_prompt.rsplit("Assess the answers according to the system instructions.", 1)[0].rstrip(),
        "",
        "FIRST ASSESSMENT (shown to the user)",
        json.dumps(previous, ensure_ascii=False, indent=2),
        "",
        "USER FEEDBACK ON THE FIRST ASSESSMENT",
        f"Primary state ({previous['primary_emotional_state']}) matches my experience: "
        f"{fit('fit_primary')}",
        f"Secondary states match my experience: {fit('fit_secondary')}",
        f"Explanation and evidence are recognisable to me: {fit('fit_explanation')}",
        f"State that feels closer to me: {suggested_text}",
        f"F (refinement in the user's own words): {refinement_text}",
        "",
        "Produce the final assessment according to the system instructions.",
    ]
    return "\n".join(parts)


def refine_assessment(
    age,
    gender,
    occupation,
    employment_status,
    education,
    relationship_status,
    answers,
    previous_assessment,
    feedback,
    model=None,
    prompt_version="baseline",
    life_area="Work",
    additional_notes="",
):
    """
    Second round: re-assess the eight answers plus the user's feedback with the
    same model and prompt version as the first assessment.
    """
    base_prompt = build_assessment_prompt(
        age=age,
        gender=gender,
        occupation=occupation,
        employment_status=employment_status,
        education=education,
        relationship_status=relationship_status,
        answers=answers,
        life_area=life_area,
        additional_notes=additional_notes,
    )
    user_prompt = build_refinement_prompt(base_prompt, previous_assessment, feedback)
    assessment, metrics = analyze_with_openai(
        user_prompt=user_prompt,
        model=model,
        prompt_version=prompt_version,
        extra_instructions=REFINEMENT_INSTRUCTIONS,
    )
    metrics["life_area"] = life_area
    metrics["refinement"] = True
    assessment["metrics"] = metrics
    return assessment


# ---------------------------------------------------------------------------
# Topic suggestions for the optional free-text field (Q9)
# ---------------------------------------------------------------------------
# Model for the suggestions. They are made before the user picks the
# assessment model, so a fast and cheap model is used by default.
SUGGESTION_MODEL = os.getenv("SUGGESTION_MODEL", OPENAI_MODEL)

TOPIC_SUGGESTION_PROMPT = """
You help a user complete a reflective anamnesis about ONE life area.
The user has answered eight questions. Suggest topics they may want to add
in an optional free-text field ("anything the questions did not cover").

RULES
1. Stay strictly within the selected life area (its name, description and
   keywords). Never suggest topics from other life areas.
2. Base each topic on something the answers hint at but do not explore
   (a person, situation, habit, wish or feeling mentioned in passing), or on
   an aspect of this life area the eight questions do not cover.
3. Do not repeat what is already answered in depth.
4. topic: 2–5 words. question: one short, open, nonjudgmental question
   (max. 20 words) that invites the user to write about it.
5. No diagnoses, no assessment of the emotional state, no assumptions based
   on demographics. Do not invent facts about the user.
6. Return 3 to 5 topics as JSON matching the schema. No Markdown.
"""

TOPIC_SUGGESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "question": {"type": "string"},
                },
                "required": ["topic", "question"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["topics"],
    "additionalProperties": False,
}


def resolve_life_area_key(life_area):
    """Internal key for a key, display name or legacy name; '' if unknown."""
    raw = str(life_area or "").strip().lower()
    key = raw.replace(" ", "_")
    aliases = {"work": "work_routine_wellbeing", "housing": "family_security",
               "wohnsituation": "family_security"}
    key = aliases.get(raw, aliases.get(key, key))
    if key in LIFE_AREAS:
        return key
    name_to_key = {v["name"].strip().lower(): k for k, v in LIFE_AREAS.items()}
    return name_to_key.get(raw, "")


def suggest_additional_topics(life_area, answers, model=None):
    """
    Return {"topics": [{"topic", "question"}], "metrics": {...}} with 3–5
    topic ideas for the optional Q9 field, derived from the eight answers.
    """
    key = resolve_life_area_key(life_area)
    if not key:
        raise ValueError(f"Unsupported life area: {life_area}")
    if not isinstance(answers, (list, tuple)) or len(answers) != 8:
        raise ValueError("Eight answers are required for topic suggestions.")

    selected_model = model or SUGGESTION_MODEL
    if selected_model not in MODEL_PROVIDERS:
        selected_model = "gpt-5-mini"
    area = LIFE_AREAS[key]
    parts = [
        f"Selected life area: {area['name']}",
        f"Description: {area['description']}",
        f"Keywords: {', '.join(area['keywords'])}",
        "",
        "ANSWERS",
        "",
    ]
    for i, (question, answer) in enumerate(zip(QUESTIONS[key], answers), start=1):
        parts.extend([f"Q{i}: {question}", f"Answer: {str(answer).strip()}", ""])
    parts.append("Suggest topics according to the rules.")

    call = {"openai": call_openai, "anthropic": call_claude, "google": call_gemini}[
        MODEL_PROVIDERS[selected_model]
    ]
    start = time.perf_counter()
    output_text, input_tokens, output_tokens = call(
        selected_model,
        TOPIC_SUGGESTION_PROMPT,
        "\n".join(parts),
        schema=TOPIC_SUGGESTION_SCHEMA,
        schema_name="anamnesis_topic_suggestions",
    )
    latency = time.perf_counter() - start
    try:
        data = json.loads(output_text or "")
    except json.JSONDecodeError as exc:
        raise ValueError("The topic suggestions were not valid JSON.") from exc

    topics, seen = [], set()
    for item in data.get("topics", []) if isinstance(data, dict) else []:
        if not isinstance(item, dict):
            continue
        topic = " ".join(str(item.get("topic", "")).split())[:60]
        question = " ".join(str(item.get("question", "")).split())[:200]
        if topic and question and topic.lower() not in seen:
            topics.append({"topic": topic, "question": question})
            seen.add(topic.lower())
    costs = calculate_estimated_cost(selected_model, input_tokens, output_tokens)
    return {
        "topics": topics[:5],
        "metrics": {
            "model": selected_model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": round(latency * 1000, 2),
            "total_cost": costs["total_cost"],
        },
    }