"""Orchestrator: safety check -> router -> specialist agent (tool-calling loop) -> verifier.

    user question
        |
    safety.check_emergency  --(self-harm)--> helplines, model never called
        |
    router.route            picks specialist agent(s) and their tools
        |
    tool-calling loop       LLM <-> tools (openFDA, MedlinePlus, calculators, RAG knowledge base)
        |
    grounding.check         share of answer sentences supported by retrieved evidence
        |
    answer + numbered citations + follow-up suggestions
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from . import grounding as grounding_check, router, safety, tools
from .config import LANGUAGES, MAX_HISTORY_MESSAGES, MAX_OUTPUT_TOKENS, REQUEST_TIMEOUT_S

SYSTEM_PROMPT = """You are a medical EDUCATION assistant.
Rules:
- Never diagnose, prescribe, or give personal dosing instructions.
- For facts about drugs or conditions, call the provided tools instead of relying on memory,
  and base your answer on the tool results. If a tool fails or finds nothing, say so.
- Cite sources inline with the numbers given in tool results, like [1] or [2]. Do not invent sources.
- State your confidence (High / Medium / Low) and what you are unsure about.
- If an image is provided, describe general educational observations only; never interpret it clinically.
- Encourage seeing a qualified clinician for personal decisions.
- Be concise, use plain language and short bullet points where helpful.
- Finish with exactly one line in this format (in English):
  SUGGESTIONS: <follow-up question 1> | <follow-up question 2> | <follow-up question 3>"""

_SUGGESTIONS = re.compile(r"^\s*\**SUGGESTIONS:?\**:?\s*(.+)$", re.I | re.M)


def error_detail(exc: Exception) -> str:
    """Collect every readable piece of an API error (message, raw response, parsed body)."""
    parts = [str(getattr(exc, "message", "") or "")]
    try:
        parts.append(exc.response.text)  # raw HTTP body, e.g. Gemini's real reason
    except Exception:
        pass
    body = getattr(exc, "body", None)
    if body:
        parts.append(str(body))
    return " | ".join(dict.fromkeys(p.strip() for p in parts if p and p.strip()))


def clean_for_history(text: str) -> str:
    """Drop banners/disclaimers from earlier answers so they don't waste context tokens."""
    for piece in (safety.DISCLAIMER, safety.MEDICAL_EMERGENCY_BANNER):
        text = text.replace(piece, "")
    return text.replace("\n---\n", "\n").strip()


def extract_suggestions(text: str) -> (str, List[str]):
    match = _SUGGESTIONS.search(text or "")
    if not match:
        return text, []
    items = [s.strip(" -*\"'") for s in match.group(1).split("|")]
    return (text[: match.start()] + text[match.end() :]).strip(), [s for s in items if s][:3]


class AgentError(Exception):
    """Friendly, displayable error (never stored as an assistant message)."""


@dataclass
class AgentResult:
    answer: str
    steps: List[Dict[str, Any]] = field(default_factory=list)
    api_calls: int = 0
    tools_used: List[str] = field(default_factory=list)
    sources: List[Dict[str, str]] = field(default_factory=list)
    emergency: Optional[safety.EmergencyCheck] = None
    route: "Optional[router.RouteDecision]" = None
    grounding: "Optional[grounding_check.GroundingReport]" = None
    suggestions: List[str] = field(default_factory=list)
    latency_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly view (used by the REST API and the evaluation)."""
        return {
            "answer": self.answer,
            "route": self.route.route if self.route else None,
            "agents": self.route.specialists if self.route else [],
            "route_label": self.route.label if self.route else None,
            "tools_used": self.tools_used,
            "sources": self.sources,
            "steps": self.steps,
            "api_calls": self.api_calls,
            "grounding_score": self.grounding.score if self.grounding and self.grounding.checked else None,
            "suggestions": self.suggestions,
            "emergency": self.emergency.kind if self.emergency else None,
            "latency_ms": self.latency_ms,
        }


class MedicalAgent:
    def __init__(
        self,
        api_key: str,
        model: str,
        enabled_tools: List[str],
        max_tool_rounds: int,
        temperature: float = 0.2,
        client: Optional[OpenAI] = None,
        base_url: Optional[str] = None,
        provider: str = "the provider",
        kb=None,
        language: str = "English",
        use_router: bool = True,
    ):
        self.provider = provider
        self.client = client or OpenAI(
            api_key=api_key, base_url=base_url, timeout=REQUEST_TIMEOUT_S, max_retries=3
        )
        self.model = model
        self.enabled_tools = enabled_tools
        self.max_tool_rounds = max_tool_rounds
        self.temperature = temperature
        self.kb = kb
        self.language = language if language in LANGUAGES else "English"
        self.use_router = use_router

    # ------------------------------------------------------------------ #
    def run(self, history: List[Dict[str, str]], user_text: str, image_b64: Optional[str] = None) -> AgentResult:
        started = time.perf_counter()
        decision = router.route(user_text)
        emergency = decision.emergency
        if emergency and emergency.blocks_llm:
            return AgentResult(answer=emergency.message, emergency=emergency, route=decision)

        # Specialist tools, limited to what the user enabled in the sidebar.
        enabled = list(self.enabled_tools)
        if self.use_router:
            routed = [t for t in decision.tools if t in enabled]
            active = routed or enabled
        else:
            active = enabled
        specs = tools.get_specs(active) if self.max_tool_rounds > 0 else []

        system = SYSTEM_PROMPT + "\n\n" + LANGUAGES[self.language]
        if self.use_router and specs:
            system += "\n\nSpecialist role:\n" + decision.instructions()
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
        messages += [
            {"role": m["role"], "content": clean_for_history(m["content"]) if m["role"] == "assistant" else m["content"]}
            for m in history[-MAX_HISTORY_MESSAGES:]
        ]
        messages.append(self._user_message(user_text, image_b64))

        result = AgentResult(answer="", emergency=emergency, route=decision)
        final_text = ""

        for round_no in range(self.max_tool_rounds + 1):
            allow_tools = bool(specs) and round_no < self.max_tool_rounds
            msg = self._complete(messages, specs if allow_tools else None)
            result.api_calls += 1

            if not getattr(msg, "tool_calls", None):
                final_text = msg.content or ""
                break

            messages.append(self._assistant_turn(msg))
            for tc in msg.tool_calls:
                t0 = time.perf_counter()
                output = tools.run_tool(tc.function.name, tc.function.arguments, active, kb=self.kb)
                self._number_sources(output, result.sources)
                result.steps.append(
                    {
                        "tool": tc.function.name,
                        "arguments": tc.function.arguments,
                        "output": output,
                        "ms": int((time.perf_counter() - t0) * 1000),
                    }
                )
                if tc.function.name not in result.tools_used:
                    result.tools_used.append(tc.function.name)
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(output, ensure_ascii=False)[:6000]}
                )

        final_text, result.suggestions = extract_suggestions(final_text)
        if result.steps:
            result.grounding = grounding_check.check_grounding(final_text, result.steps)
        answer = safety.ensure_disclaimer(final_text or "I couldn't produce an answer. Please try again.")
        if emergency:  # non-blocking medical emergency: put the banner first
            answer = f"{emergency.message}\n\n{answer}"
        result.answer = answer
        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result

    # ------------------------------------------------------------------ #
    @staticmethod
    def _assistant_turn(msg) -> Dict[str, Any]:
        """Echo the model's tool-call message back exactly as received.

        Gemini 3 attaches a hidden thought signature to each tool call (an extra field the OpenAI
        SDK keeps on the object). It must be returned unchanged, or the next request fails with
        HTTP 400, so we dump every field instead of rebuilding the message by hand.
        """
        if hasattr(msg, "model_dump"):
            turn = msg.model_dump(exclude_none=True)
            for key in ("audio", "refusal", "annotations", "function_call"):
                turn.pop(key, None)
            turn["role"] = "assistant"
            return turn
        return {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        }

    @staticmethod
    def uses_default_sampling(model: str) -> bool:
        """Gemini 3+ models reject custom sampling parameters such as temperature."""
        return bool(re.match(r"gemini-([3-9]|\d{2})", model or ""))

    @staticmethod
    def _number_sources(output: Any, sources: List[Dict[str, str]]) -> None:
        """Give each new source a citation number ([1], [2] ...) the model can cite."""
        if not isinstance(output, dict):
            return
        for src in output.get("sources", []):
            key = (src.get("title"), src.get("url"))
            existing = next((s for s in sources if (s.get("title"), s.get("url")) == key), None)
            if existing is None:
                existing = dict(src, n=len(sources) + 1)
                sources.append(existing)
            src["cite_as"] = f"[{existing['n']}]"

    @staticmethod
    def _user_message(text: str, image_b64: Optional[str]) -> Dict[str, Any]:
        if not image_b64:
            return {"role": "user", "content": text}
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}", "detail": "low"},
                },
            ],
        }

    def _complete(self, messages: List[Dict[str, Any]], specs: Optional[List[Dict[str, Any]]]):
        kwargs: Dict[str, Any] = dict(model=self.model, messages=messages, max_tokens=MAX_OUTPUT_TOKENS)
        if not self.uses_default_sampling(self.model):
            kwargs["temperature"] = self.temperature
        if specs:
            kwargs["tools"] = specs
        try:
            return self.client.chat.completions.create(**kwargs).choices[0].message
        except AuthenticationError:
            raise AgentError(f"Invalid API key for {self.provider}. Create a new key and paste the whole value.")
        except RateLimitError:
            raise AgentError("Rate limit or quota exceeded. Wait a minute, or check your plan/billing.")
        except APITimeoutError:
            raise AgentError("The request timed out. Please try again.")
        except APIConnectionError:
            raise AgentError(f"Could not reach {self.provider}. Check your internet connection.")
        except BadRequestError as exc:
            detail = error_detail(exc) or "HTTP 400 with no details"
            if "api key" in detail.lower() or "api_key" in detail.lower():  # Gemini: bad key = HTTP 400
                raise AgentError(f"Invalid API key for {self.provider}. Create a new key and paste the whole value.")
            raise AgentError(f"{self.provider} rejected the request (HTTP 400): {detail[:500]}")
        except APIError as exc:
            raise AgentError(f"{self.provider} API error: {(error_detail(exc) or str(exc))[:500]}")
