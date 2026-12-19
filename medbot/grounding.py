"""Verifier: measure how much of an answer is supported by the retrieved evidence.

For every factual sentence in the answer we check whether its key terms appear in the evidence
(tool outputs). The share of supported sentences is the *grounding score*. It is a cheap,
deterministic hallucination signal shown next to every answer and used in the evaluation.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from .rag.bm25 import tokenize

_SKIP = re.compile(
    r"(not medical advice|consult|doctor|pharmacist|emergency|confidence|disclaimer|sources?:|i (could|can)|"
    r"^follow-up|^suggestions)",
    re.I,
)


@dataclass
class GroundingReport:
    score: float  # 0..1, share of checked sentences supported by evidence
    checked: int
    supported: int
    unsupported: List[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.checked == 0:
            return "n/a"
        return "High" if self.score >= 0.8 else "Medium" if self.score >= 0.5 else "Low"


def _evidence_text(steps: List[Dict[str, Any]]) -> str:
    return " ".join(json.dumps(s.get("output", {}), ensure_ascii=False) for s in steps)


def _sentences(answer: str) -> List[str]:
    text = re.sub(r"\[\d+\]", " ", answer)
    text = re.sub(r"[*_#>`|]", " ", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" -•\t") for p in parts if len(tokenize(p)) >= 4 and not _SKIP.search(p)]


def check_grounding(answer: str, steps: List[Dict[str, Any]], min_overlap: float = 0.5) -> GroundingReport:
    evidence = set(tokenize(_evidence_text(steps)))
    if not evidence:
        return GroundingReport(0.0, 0, 0)
    checked = supported = 0
    unsupported: List[str] = []
    for sentence in _sentences(answer):
        terms = set(tokenize(sentence))
        if not terms:
            continue
        checked += 1
        if len(terms & evidence) / len(terms) >= min_overlap:
            supported += 1
        else:
            unsupported.append(sentence[:160])
    score = supported / checked if checked else 0.0
    return GroundingReport(round(score, 2), checked, supported, unsupported[:5])
