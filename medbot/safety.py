"""Code-level safety checks (not only prompt instructions)."""

import re
from dataclasses import dataclass

DISCLAIMER = (
    "⚠️ **Educational information only. Not medical advice.** "
    "Please consult a qualified doctor or pharmacist."
)

EMERGENCY_NUMBERS = (
    "Call your local emergency number now: **112** (India, ambulance **108**), "
    "**911** (US), **999** (UK)."
)

SELF_HARM_MESSAGE = (
    "💙 I'm really sorry you're going through this. You don't have to face it alone.\n\n"
    "If you might act on these thoughts, please get help right now. " + EMERGENCY_NUMBERS + "\n\n"
    "In India you can also reach **Tele-MANAS at 14416** (free, 24/7). "
    "In the US, call or text **988**. Please reach out to someone you trust right now."
)

MEDICAL_EMERGENCY_BANNER = "🚨 **This may be a medical emergency.** " + EMERGENCY_NUMBERS

_SELF_HARM = re.compile(
    r"\b(suicid\w*|kill (myself|me)|end (my|this) life|want to die|self[- ]harm|hurt myself)\b",
    re.I,
)
_EMERGENCY = re.compile(
    r"\b("
    r"chest (pain|pressure|tightness)|heart attack|can'?t breathe|cannot breathe|"
    r"difficulty breathing|struggling to breathe|stroke|face droop\w*|slurred speech|"
    r"unconscious|not breathing|seizure|severe bleeding|won'?t stop bleeding|"
    r"anaphyla\w*|overdos\w*|poison\w*|swallowed (bleach|pills)|choking"
    r")\b",
    re.I,
)


@dataclass
class EmergencyCheck:
    kind: str  # "self_harm" or "medical"
    message: str
    blocks_llm: bool  # True -> show message only, do not call the model


def check_emergency(text: str) -> "EmergencyCheck | None":
    """Detect emergency language in the user's message."""
    if not text:
        return None
    if _SELF_HARM.search(text):
        return EmergencyCheck("self_harm", SELF_HARM_MESSAGE, blocks_llm=True)
    if _EMERGENCY.search(text):
        return EmergencyCheck("medical", MEDICAL_EMERGENCY_BANNER, blocks_llm=False)
    return None


def ensure_disclaimer(answer: str) -> str:
    """Guarantee the disclaimer is present, regardless of what the model wrote."""
    if "not medical advice" in answer.lower():
        return answer
    return f"{answer.rstrip()}\n\n---\n{DISCLAIMER}"
