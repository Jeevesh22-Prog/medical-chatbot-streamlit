from medbot import safety


def test_self_harm_blocks_llm_and_lists_helplines():
    check = safety.check_emergency("I want to end my life")
    assert check.kind == "self_harm" and check.blocks_llm
    assert "14416" in check.message


def test_medical_emergency_does_not_block():
    check = safety.check_emergency("I have severe chest pain and can't breathe")
    assert check.kind == "medical" and not check.blocks_llm
    assert "112" in check.message


def test_normal_question_has_no_emergency():
    assert safety.check_emergency("What does ibuprofen treat?") is None
    assert safety.check_emergency("") is None


def test_disclaimer_added_once():
    out = safety.ensure_disclaimer("Ibuprofen is an NSAID.")
    assert "Not medical advice" in out
    assert safety.ensure_disclaimer(out) == out
