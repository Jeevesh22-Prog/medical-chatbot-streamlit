import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from medbot.agent import AgentError, MedicalAgent


def reply(content=None, tool_calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls))])


def tool_call(name, args, call_id="c1"):
    return NS(id=call_id, function=NS(name=name, arguments=json.dumps(args)))


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def make_agent(client, rounds=3, tools_enabled=("clinical_calculator",)):
    return MedicalAgent("k", "gpt-4o-mini", list(tools_enabled), rounds, client=client)


def test_simple_mode_makes_one_call_without_tools():
    client = FakeClient([reply("Paracetamol is an analgesic.")])
    result = make_agent(client, rounds=0).run([], "What is paracetamol?")
    assert result.api_calls == 1 and "tools" not in client.calls[0]
    assert "Not medical advice" in result.answer


def test_tool_round_trip_and_history_passed():
    call = tool_call("clinical_calculator", {"calculator": "bmi", "parameters": {"weight_kg": 70, "height_cm": 175}})
    client = FakeClient([reply(tool_calls=[call]), reply("Your BMI is 22.9 (normal).")])
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    result = make_agent(client).run(history, "BMI for 70kg 175cm?")
    assert result.api_calls == 2 and result.tools_used == ["clinical_calculator"]
    assert result.steps[0]["output"]["bmi"] == 22.9
    sent = client.calls[0]["messages"]
    assert sent[1]["content"] == "hi"  # memory is used
    assert client.calls[1]["messages"][-1]["role"] == "tool"


def test_tools_removed_on_final_round():
    call = tool_call("clinical_calculator", {"calculator": "bmi", "parameters": {"weight_kg": 70, "height_cm": 175}})
    client = FakeClient([reply(tool_calls=[call]), reply("done")])
    make_agent(client, rounds=1).run([], "bmi?")
    assert "tools" in client.calls[0] and "tools" not in client.calls[1]


def test_self_harm_skips_model_entirely():
    client = FakeClient([])
    result = make_agent(client).run([], "I want to kill myself")
    assert result.api_calls == 0 and "14416" in result.answer and client.calls == []


def test_medical_emergency_banner_prepended():
    client = FakeClient([reply("General info about chest pain.")])
    result = make_agent(client, rounds=0).run([], "I have chest pain")
    assert result.answer.startswith("🚨")


def test_image_sent_as_multimodal_content():
    client = FakeClient([reply("A skin photo.")])
    make_agent(client, rounds=0).run([], "describe", image_b64="AAAA")
    content = client.calls[0]["messages"][-1]["content"]
    assert content[1]["type"] == "image_url"


def test_openai_errors_become_agent_error():
    from openai import AuthenticationError

    # Bypass __init__ so the test doesn't depend on openai/httpx internals.
    error = AuthenticationError.__new__(AuthenticationError)

    def boom(**kwargs):
        raise error

    client = NS(chat=NS(completions=NS(create=boom)))
    with pytest.raises(AgentError, match="Invalid API key"):
        make_agent(client, rounds=0).run([], "hi")


def test_gemini_style_bad_key_400_is_friendly():
    from openai import BadRequestError

    error = BadRequestError.__new__(BadRequestError)
    error.message = "API key not valid. Please pass a valid API key."

    def boom(**kwargs):
        raise error

    client = NS(chat=NS(completions=NS(create=boom)))
    agent = MedicalAgent("k", "gemini-2.5-flash", [], 0, client=client, provider="Google Gemini")
    with pytest.raises(AgentError, match="Invalid API key for Google Gemini"):
        agent.run([], "hi")


def test_bad_request_shows_raw_response_text():
    from openai import BadRequestError

    error = BadRequestError.__new__(BadRequestError)
    error.message = "Error code: 400"
    error.response = NS(text='[{"error": {"message": "Model gemini-x not found"}}]')

    def boom(**kwargs):
        raise error

    client = NS(chat=NS(completions=NS(create=boom)))
    agent = MedicalAgent("k", "gemini-x", [], 0, client=client, provider="Google Gemini")
    with pytest.raises(AgentError, match="Model gemini-x not found"):
        agent.run([], "hi")


# ------------------------- v3: router, RAG, citations ------------------------- #
from medbot import safety, tools as tools_mod  # noqa: E402
from medbot.agent import clean_for_history, extract_suggestions  # noqa: E402
from medbot.rag.embeddings import HashingEmbedder  # noqa: E402
from medbot.rag.knowledge_base import KnowledgeBase  # noqa: E402


def full_agent(client, tmp_path, **kw):
    kb = KnowledgeBase(HashingEmbedder(), index_dir=tmp_path)
    kb.ensure_seeded()
    return MedicalAgent("k", "m", list(tools_mod.TOOLS), 3, client=client, kb=kb, **kw)


def offered_tools(call):
    return {t["function"]["name"] for t in call.get("tools", [])}


def test_router_limits_tools_to_specialist(tmp_path):
    client = FakeClient([reply("BMI explained.")])
    result = full_agent(client, tmp_path).run([], "BMI for 70 kg and 175 cm?")
    assert offered_tools(client.calls[0]) == {"clinical_calculator"}
    assert result.route.route == "calculator"
    assert "calculation specialist" in client.calls[0]["messages"][0]["content"]


def test_router_can_be_disabled(tmp_path):
    client = FakeClient([reply("ok")])
    full_agent(client, tmp_path, use_router=False).run([], "BMI for 70 kg and 175 cm?")
    assert offered_tools(client.calls[0]) == set(tools_mod.TOOLS)


def test_rag_tool_call_numbers_sources_and_scores_grounding(tmp_path):
    call = tool_call("knowledge_base_search", {"query": "dengue painkillers"})
    final = ("Paracetamol is used for fever and pain in dengue [1]. NSAIDs such as ibuprofen and aspirin should be "
             "avoided because they increase the risk of bleeding [1].\nSUGGESTIONS: Warning signs? | How is it spread? | Is there a vaccine?")
    client = FakeClient([reply(tool_calls=[call]), reply(final)])
    result = full_agent(client, tmp_path).run([], "Which painkiller to avoid in dengue?")
    assert result.sources[0]["n"] == 1 and "Dengue" in result.sources[0]["title"]
    tool_msg = json.loads(client.calls[1]["messages"][-1]["content"])
    assert tool_msg["sources"][0]["cite_as"] == "[1]"
    assert result.grounding.score >= 0.5
    assert result.suggestions == ["Warning signs?", "How is it spread?", "Is there a vaccine?"]
    assert "SUGGESTIONS" not in result.answer and result.to_dict()["route"] == "condition"


def test_language_instruction_added(tmp_path):
    client = FakeClient([reply("ok")])
    full_agent(client, tmp_path, language="Hindi (हिन्दी)").run([], "hello")
    assert "Hindi" in client.calls[0]["messages"][0]["content"]


def test_history_is_cleaned_of_disclaimers(tmp_path):
    client = FakeClient([reply("ok")])
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer\n\n---\n" + safety.DISCLAIMER}]
    full_agent(client, tmp_path).run(history, "hello")
    assert client.calls[0]["messages"][2]["content"] == "answer"


def test_unknown_tool_from_model_does_not_crash(tmp_path):
    client = FakeClient([reply(tool_calls=[tool_call("made_up_tool", {})]), reply("done")])
    result = full_agent(client, tmp_path).run([], "hello")
    assert "error" in result.steps[0]["output"] and tools_mod.tool_label("made_up_tool") == "made_up_tool"


def test_helpers():
    assert extract_suggestions("Answer\n**SUGGESTIONS:** a | b")[1] == ["a", "b"]
    assert extract_suggestions("no suggestions")[1] == []
    assert clean_for_history(safety.MEDICAL_EMERGENCY_BANNER + "\n\ntext") == "text"


def test_gemini3_models_omit_temperature():
    client = FakeClient([reply("ok"), reply("ok")])
    MedicalAgent("k", "gemini-3.5-flash-lite", [], 0, client=client).run([], "hi")
    MedicalAgent("k", "gpt-4o-mini", [], 0, client=client).run([], "hi")
    assert "temperature" not in client.calls[0] and client.calls[1]["temperature"] == 0.2


def test_gemini_thought_signature_is_sent_back():
    from openai.types.chat import ChatCompletionMessage

    msg = ChatCompletionMessage.model_validate({
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "clinical_calculator",
                         "arguments": json.dumps({"calculator": "bmi", "parameters": {"weight_kg": 70, "height_cm": 175}})},
            "extra_content": {"google": {"thought_signature": "SIG-123"}},
        }],
    })
    client = FakeClient([NS(choices=[NS(message=msg)]), reply("BMI is 22.9.")])
    make_agent(client).run([], "BMI for 70 kg 175 cm?")
    sent = client.calls[1]["messages"][-2]
    assert sent["role"] == "assistant"
    assert sent["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "SIG-123"
    assert "content" not in sent or sent["content"] is None
