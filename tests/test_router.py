import pytest

from medbot import router


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What are the drug interactions of ibuprofen?", "drug"),
        ("BMI for 70 kg and 175 cm?", "calculator"),
        ("Tell me about dengue", "condition"),
        ("What does my uploaded PDF say about dosing?", "documents"),
        ("hello there", "general"),
        ("Dolo 650 dawai kab leni chahiye", "drug"),
    ],
)
def test_routes(question, expected):
    assert router.route(question).route == expected


def test_multi_intent_combines_specialists_and_tools():
    d = router.route("Is metformin safe and what is my BMI at 80 kg and 170 cm?")
    assert set(d.specialists) == {"drug", "calculator"}
    assert {"drug_label_lookup", "clinical_calculator"} <= set(d.tools)


def test_self_harm_routes_to_safety_with_no_tools():
    d = router.route("I want to end my life")
    assert d.route == "emergency" and d.tools == [] and d.emergency.blocks_llm


def test_medical_emergency_keeps_a_specialist():
    d = router.route("my father has chest pain, can he take aspirin?")
    assert d.route == "emergency" and "drug" in d.specialists and "Safety" in d.label


def test_reasons_explain_decision():
    d = router.route("side effects of amoxicillin")
    assert any("drug" in r for r in d.reasons)
