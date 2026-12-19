"""Real tools the agent can call via OpenAI function calling.

* drug_label_lookup  - official FDA drug label text (openFDA API)
* health_topic_search - MedlinePlus (US National Library of Medicine) health topics
* clinical_calculator - deterministic BMI / Cockcroft-Gault / MAP calculators
* knowledge_base_search - hybrid (Qdrant dense + BM25) search over indexed documents (RAG)

All tools return plain dicts (JSON-serialisable) and raise ToolError on bad input
or network problems, so the agent can report failures instead of crashing.
"""

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List

import requests

HTTP_TIMEOUT_S = 10
HEADERS = {"User-Agent": "medbot-education-demo/2.0"}
OPENFDA_URL = "https://api.fda.gov/drug/label.json"
MEDLINEPLUS_URL = "https://wsearch.nlm.nih.gov/ws/query"

LABEL_SECTIONS = [
    "drug_interactions",
    "warnings",
    "contraindications",
    "indications_and_usage",
    "dosage_and_administration",
    "adverse_reactions",
]


class ToolError(Exception):
    """Expected, user-reportable tool failure."""


def _clean(text: str, limit: int) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _number(params: Dict[str, Any], key: str) -> float:
    try:
        value = float(params[key])
    except (KeyError, TypeError, ValueError):
        raise ToolError(f"Missing or non-numeric value for '{key}'.")
    if value <= 0:
        raise ToolError(f"'{key}' must be greater than zero.")
    return value


# --------------------------------------------------------------------------- #
# Tool implementations
# --------------------------------------------------------------------------- #
def drug_label_lookup(drug_name: str, section: str = "drug_interactions") -> Dict[str, Any]:
    if section not in LABEL_SECTIONS:
        raise ToolError(f"section must be one of {LABEL_SECTIONS}")
    name = (drug_name or "").replace('"', "").strip()
    if not name:
        raise ToolError("drug_name is required.")

    search = f'openfda.generic_name:"{name}" openfda.brand_name:"{name}"'  # space = OR
    try:
        resp = requests.get(
            OPENFDA_URL, params={"search": search, "limit": 10}, headers=HEADERS, timeout=HTTP_TIMEOUT_S
        )
    except requests.RequestException as exc:
        raise ToolError(f"openFDA is unreachable: {exc.__class__.__name__}")

    if resp.status_code == 404:
        return {"found": False, "drug": name, "note": "No FDA label found for this name."}
    if not resp.ok:
        raise ToolError(f"openFDA returned HTTP {resp.status_code}.")

    results = resp.json().get("results") or []
    if not results:
        return {"found": False, "drug": name, "note": "No FDA label found for this name."}

    # Many labels (esp. OTC) omit some sections: use the first label that has this one.
    label = next((r for r in results if r.get(section)), results[0])
    text = " ".join(label.get(section, []))
    openfda = label.get("openfda", {})
    return {
        "found": True,
        "drug": name,
        "brand_names": openfda.get("brand_name", [])[:3],
        "section": section,
        "text": _clean(text, 1800) or "This label has no text for the requested section.",
        "sources": [{"title": f"FDA label ({name}) - {section}", "url": resp.url}],
    }


def health_topic_search(query: str) -> Dict[str, Any]:
    query = (query or "").strip()
    if not query:
        raise ToolError("query is required.")
    try:
        resp = requests.get(
            MEDLINEPLUS_URL,
            params={"db": "healthTopics", "term": query, "retmax": 3},
            headers=HEADERS,
            timeout=HTTP_TIMEOUT_S,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except (requests.RequestException, ET.ParseError) as exc:
        raise ToolError(f"MedlinePlus is unavailable: {exc.__class__.__name__}")

    topics: List[Dict[str, str]] = []
    for doc in root.iter("document"):
        fields = {c.get("name"): "".join(c.itertext()) for c in doc.findall("content")}
        topics.append(
            {
                "title": _clean(fields.get("title", ""), 120),
                "summary": _clean(fields.get("FullSummary") or fields.get("snippet", ""), 900),
                "url": doc.get("url", ""),
            }
        )
    if not topics:
        return {"found": False, "query": query, "note": "No MedlinePlus topics matched."}
    return {
        "found": True,
        "query": query,
        "topics": topics,
        "sources": [{"title": t["title"] or "MedlinePlus", "url": t["url"]} for t in topics],
    }


def clinical_calculator(calculator: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
    p = parameters or {}
    if calculator == "bmi":
        weight, height_cm = _number(p, "weight_kg"), _number(p, "height_cm")
        bmi = weight / (height_cm / 100) ** 2
        category = (
            "underweight" if bmi < 18.5 else "normal" if bmi < 25 else "overweight" if bmi < 30 else "obese"
        )
        result = {"bmi": round(bmi, 1), "who_category": category}
    elif calculator == "cockcroft_gault":
        age, weight = _number(p, "age_years"), _number(p, "weight_kg")
        creat = _number(p, "serum_creatinine_mg_dl")
        sex = str(p.get("sex", "")).lower()
        if sex not in ("male", "female"):
            raise ToolError("sex must be 'male' or 'female'.")
        crcl = (140 - age) * weight / (72 * creat) * (0.85 if sex == "female" else 1.0)
        result = {"creatinine_clearance_ml_min": round(max(crcl, 0), 1)}
    elif calculator == "mean_arterial_pressure":
        sys_, dia = _number(p, "systolic"), _number(p, "diastolic")
        result = {"map_mmhg": round((sys_ + 2 * dia) / 3, 1)}
    else:
        raise ToolError("calculator must be 'bmi', 'cockcroft_gault' or 'mean_arterial_pressure'.")
    result.update(calculator=calculator, note="Educational calculation only.")
    return result


def knowledge_base_search(query: str, kb=None, top_k: int = 4) -> Dict[str, Any]:
    """RAG retrieval over the indexed documents. `kb` is injected by run_tool, not by the model."""
    query = (query or "").strip()
    if not query:
        raise ToolError("query is required.")
    if kb is None:
        raise ToolError("The knowledge base is not loaded.")
    hits = kb.search(query, k=max(1, min(int(top_k or 4), 8)))
    if not hits:
        return {"found": False, "query": query, "note": "No matching passages in the knowledge base."}
    passages, sources = [], []
    for h in hits:
        where = f"{h['source']}" + (f" - {h['section']}" if h["section"] else "") + (f" (p. {h['page']})" if h["page"] > 1 else "")
        passages.append({"source": where, "text": h["text"], "relevance": h["score"]})
        sources.append({"title": where, "url": h["url"], "excerpt": h["text"][:300]})
    return {"found": True, "query": query, "passages": passages, "sources": sources}


# --------------------------------------------------------------------------- #
# Registry + OpenAI function-calling schemas
# --------------------------------------------------------------------------- #
@dataclass
class Tool:
    label: str
    spec: Dict[str, Any]
    func: Callable[..., Dict[str, Any]]


def _spec(name: str, description: str, properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS: Dict[str, Tool] = {
    "drug_label_lookup": Tool(
        "FDA drug label lookup",
        _spec(
            "drug_label_lookup",
            "Fetch official FDA label text for a drug (interactions, warnings, contraindications, etc.).",
            {
                "drug_name": {"type": "string", "description": "Generic or brand name, e.g. 'ibuprofen'."},
                "section": {"type": "string", "enum": LABEL_SECTIONS},
            },
            ["drug_name"],
        ),
        drug_label_lookup,
    ),
    "health_topic_search": Tool(
        "MedlinePlus health topics",
        _spec(
            "health_topic_search",
            "Search MedlinePlus for trusted patient-education summaries about a condition or symptom.",
            {"query": {"type": "string", "description": "Condition or topic, e.g. 'type 2 diabetes'."}},
            ["query"],
        ),
        health_topic_search,
    ),
    "clinical_calculator": Tool(
        "Clinical calculators",
        _spec(
            "clinical_calculator",
            "Run a deterministic calculation: bmi (weight_kg, height_cm), cockcroft_gault "
            "(age_years, weight_kg, serum_creatinine_mg_dl, sex), mean_arterial_pressure (systolic, diastolic).",
            {
                "calculator": {"type": "string", "enum": ["bmi", "cockcroft_gault", "mean_arterial_pressure"]},
                "parameters": {"type": "object", "description": "Inputs for the chosen calculator."},
            },
            ["calculator", "parameters"],
        ),
        clinical_calculator,
    ),
    "knowledge_base_search": Tool(
        "Knowledge base (RAG)",
        _spec(
            "knowledge_base_search",
            "Search the indexed medical documents (fact sheets and any user-uploaded PDFs/notes) and return "
            "the most relevant passages with their sources. Use for condition facts and document questions.",
            {
                "query": {"type": "string", "description": "A focused search query, e.g. 'dengue warning signs'."},
                "top_k": {"type": "integer", "description": "Number of passages (1-8, default 4)."},
            },
            ["query"],
        ),
        knowledge_base_search,
    ),
}

NEEDS_KB = {"knowledge_base_search"}


def tool_label(name: str) -> str:
    """Display label that never crashes on a tool name the model invented."""
    return TOOLS[name].label if name in TOOLS else name


def get_specs(enabled: Iterable[str]) -> List[Dict[str, Any]]:
    return [TOOLS[name].spec for name in enabled if name in TOOLS]


def run_tool(name: str, raw_arguments: str, enabled: Iterable[str], kb=None) -> Dict[str, Any]:
    """Execute a tool call safely; always returns a JSON-serialisable dict."""
    if name not in TOOLS or name not in set(enabled):
        return {"error": f"Tool '{name}' is not available."}
    try:
        args = json.loads(raw_arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError
    except ValueError:
        return {"error": "Tool arguments were not valid JSON."}
    args.pop("kb", None)  # never let the model inject internals
    if name in NEEDS_KB:
        args["kb"] = kb
    try:
        return TOOLS[name].func(**args)
    except ToolError as exc:
        return {"error": str(exc)}
    except TypeError:
        return {"error": "Unexpected or missing tool arguments."}
    except Exception as exc:  # e.g. embedding API down: report, never crash the chat
        return {"error": f"Tool '{name}' failed: {exc.__class__.__name__}"}
