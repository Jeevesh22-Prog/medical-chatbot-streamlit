from medbot.grounding import check_grounding

STEPS = [{"output": {"passages": [{"text": "Dengue is spread by Aedes mosquitoes. Avoid ibuprofen and aspirin because of bleeding risk. Paracetamol is used for fever."}]}}]


def test_supported_answer_scores_high():
    answer = "Dengue is spread by Aedes mosquitoes [1]. Avoid ibuprofen and aspirin because they raise bleeding risk [1]."
    report = check_grounding(answer, STEPS)
    assert report.checked == 2 and report.score == 1.0 and report.label == "High"


def test_unsupported_sentence_is_flagged():
    answer = "Dengue is spread by Aedes mosquitoes. Drinking papaya leaf juice cures dengue within two days."
    report = check_grounding(answer, STEPS)
    assert report.score == 0.5 and "papaya" in report.unsupported[0]


def test_disclaimers_are_not_counted_and_no_evidence_gives_na():
    assert check_grounding("Please consult a doctor for personal advice today.", STEPS).checked == 0
    assert check_grounding("Anything at all here today.", []).label == "n/a"
