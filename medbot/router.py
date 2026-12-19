"""Multi-agent router: send each question to the right specialist agent(s).

The router is deterministic and explainable (weighted patterns), so it is fast, free, testable
and its decision can be shown in the UI. A question can match several specialists
(e.g. "BMI for 80 kg 170 cm and is metformin safe?"), in which case their tools are combined.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import safety


@dataclass
class Specialist:
    name: str
    label: str
    tools: List[str]
    instructions: str


SPECIALISTS: Dict[str, Specialist] = {
    "drug": Specialist(
        "drug",
        "💊 Drug-info agent",
        ["drug_label_lookup", "knowledge_base_search"],
        "You are the drug-information specialist. Use drug_label_lookup for interactions, warnings, "
        "contraindications, side effects and usage. Never give a personal dose.",
    ),
    "condition": Specialist(
        "condition",
        "🩺 Condition agent",
        ["knowledge_base_search", "health_topic_search"],
        "You are the condition specialist. Search the knowledge base first, then MedlinePlus, and explain "
        "symptoms, causes, diagnosis, prevention and when to see a doctor.",
    ),
    "calculator": Specialist(
        "calculator",
        "🧮 Calculator agent",
        ["clinical_calculator"],
        "You are the calculation specialist. Always use clinical_calculator for numbers; never compute in your "
        "head. Explain what the result means in general terms.",
    ),
    "documents": Specialist(
        "documents",
        "📚 Document agent",
        ["knowledge_base_search"],
        "You are the document specialist. Answer only from knowledge_base_search results and cite them. "
        "If the documents do not contain the answer, say so clearly.",
    ),
    "general": Specialist(
        "general",
        "🧠 General agent",
        ["knowledge_base_search", "health_topic_search", "drug_label_lookup", "clinical_calculator"],
        "You are a general medical-education assistant. Pick whichever tools fit the question.",
    ),
}

_PATTERNS = {
    "drug": [
        (r"\b(drug|medicine|medication|tablet|pill|capsule|syrup|dose|dosage|side[- ]effects?|interactions?|"
         r"contraindicat\w*|overdose|prescri\w*)\b", 2.0),
        (r"\b(\w+(cillin|mycin|olol|pril|sartan|statin|azole|prazole|tidine|formin|gliptin|flozin|"
         r"profen|fenac|xaban|parin|pam|lam|zepam|oxetine|triptan|vir|mab))\b", 2.5),
        (r"\b(paracetamol|acetaminophen|aspirin|ibuprofen|metformin|insulin|amoxicillin|cetirizine|"
         r"warfarin|crocin|dolo|combiflam|salbutamol|azithromycin|pantoprazole)\b", 3.0),
        (r"\b(safe to take|take with|mix with|together with)\b", 1.5),
        (r"\b(dawai|dawa|davai|goli|tablet le|dose kitni)\b", 2.5),  # Hindi / Hinglish
    ],
    "calculator": [
        (r"\b(bmi|body mass index|creatinine clearance|cockcroft|gault|mean arterial pressure|\bmap\b|"
         r"calculate|calculation|compute)\b", 3.0),
        (r"\b\d+(\.\d+)?\s?(kg|cm|mg/dl|mmhg|years?|yrs?)\b", 1.5),
        (r"\b\d{2,3}\s?/\s?\d{2,3}\b", 1.0),
    ],
    "documents": [
        (r"\b(document|documents|pdf|uploaded|upload|file|knowledge base|guideline|guidelines|my notes|"
         r"fact sheet|according to|in the (paper|report|document|pdf))\b", 3.0),
        (r"\b(page \d+|section|chapter|cite|citation|source says)\b", 1.5),
    ],
    "condition": [
        (r"\b(symptoms?|signs?|causes?|diagnos\w*|treatment|prevent\w*|risk factors?|complications?|"
         r"disease|condition|infection|syndrome|disorder|what is|tell me about|explain)\b", 1.5),
        (r"\b(diabetes|hypertension|blood pressure|dengue|malaria|asthma|anaemia|anemia|tuberculosis|\btb\b|"
         r"covid|typhoid|cancer|thyroid|migraine|pcos|pcod|arthritis|cholera|diarrh\w*|dehydration|"
         r"jaundice|hepatitis|pneumonia|fever|cough|stroke|heart disease|obesity|cholesterol)\b", 3.0),
        (r"\b(bukhar|khansi|sugar ki bimari|bimari|lakshan|ilaj)\b", 2.5),  # Hindi / Hinglish
    ],
}
THRESHOLD = 2.5


@dataclass
class RouteDecision:
    route: str  # primary specialist name, or "emergency"
    specialists: List[str]
    scores: Dict[str, float]
    reasons: List[str] = field(default_factory=list)
    emergency: Optional[safety.EmergencyCheck] = None

    @property
    def tools(self) -> List[str]:
        names: List[str] = []
        for s in self.specialists:
            for t in SPECIALISTS[s].tools:
                if t not in names:
                    names.append(t)
        return names

    @property
    def label(self) -> str:
        parts = [SPECIALISTS[s].label for s in self.specialists]
        if self.emergency:
            parts.insert(0, "🚨 Safety agent")
        return " + ".join(parts)

    def instructions(self) -> str:
        return "\n".join(SPECIALISTS[s].instructions for s in self.specialists)


def route(text: str) -> RouteDecision:
    emergency = safety.check_emergency(text)
    scores: Dict[str, float] = {}
    reasons: List[str] = []
    for name, patterns in _PATTERNS.items():
        total = 0.0
        for pattern, weight in patterns:
            hits = {m.group(0).lower() for m in re.finditer(pattern, text, re.I)}
            if hits:
                total += weight * min(len(hits), 2)
                reasons.append(f"{name}: matched {', '.join(sorted(hits)[:3])}")
        scores[name] = round(total, 2)

    if emergency and emergency.blocks_llm:
        return RouteDecision("emergency", [], scores, ["self-harm language detected"], emergency)

    ranked = sorted((s for s in scores.items() if s[1] >= THRESHOLD), key=lambda x: -x[1])
    chosen = [name for name, _ in ranked[:2]]
    # A named document question should not drift to MedlinePlus: documents wins outright.
    if "documents" in chosen:
        chosen = ["documents"] + [c for c in chosen if c == "calculator"]
    if not chosen:
        chosen = ["general"]
        reasons.append("no specialist matched strongly; using general agent")
    primary = "emergency" if emergency else chosen[0]
    if emergency:
        reasons.insert(0, "medical-emergency language detected (banner added)")
    return RouteDecision(primary, chosen, scores, reasons, emergency)
