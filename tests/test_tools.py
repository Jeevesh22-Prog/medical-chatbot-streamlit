import json
from unittest.mock import patch

import requests

from medbot import tools

ALL = list(tools.TOOLS)


class FakeResp:
    def __init__(self, status=200, json_data=None, content=b"", url="https://api.fda.gov/x"):
        self.status_code, self._json, self.content, self.url = status, json_data, content, url
        self.ok = status < 400

    def json(self):
        return self._json

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError()


def test_bmi():
    out = tools.run_tool("clinical_calculator", json.dumps(
        {"calculator": "bmi", "parameters": {"weight_kg": 70, "height_cm": 175}}), ALL)
    assert out["bmi"] == 22.9 and out["who_category"] == "normal"


def test_cockcroft_gault_female_factor():
    male = tools.clinical_calculator("cockcroft_gault", {"age_years": 60, "weight_kg": 70,
                                     "serum_creatinine_mg_dl": 1.0, "sex": "male"})
    female = tools.clinical_calculator("cockcroft_gault", {"age_years": 60, "weight_kg": 70,
                                       "serum_creatinine_mg_dl": 1.0, "sex": "female"})
    assert male["creatinine_clearance_ml_min"] == 77.8
    assert female["creatinine_clearance_ml_min"] == round(77.78 * 0.85, 1)


def test_map():
    assert tools.clinical_calculator("mean_arterial_pressure", {"systolic": 120, "diastolic": 80})["map_mmhg"] == 93.3


def test_calculator_rejects_bad_input():
    out = tools.run_tool("clinical_calculator", json.dumps(
        {"calculator": "bmi", "parameters": {"weight_kg": -5, "height_cm": 170}}), ALL)
    assert "error" in out


def test_disabled_or_unknown_tool_blocked():
    assert "error" in tools.run_tool("health_topic_search", "{}", ["clinical_calculator"])
    assert "error" in tools.run_tool("nope", "{}", ALL)


def test_invalid_json_arguments():
    assert "error" in tools.run_tool("clinical_calculator", "not json", ALL)


def test_drug_label_lookup_success():
    payload = {"results": [{"openfda": {"brand_name": ["Advil"]}, "drug_interactions": ["<p>Avoid with aspirin.</p>"]}]}
    with patch("medbot.tools.requests.get", return_value=FakeResp(json_data=payload)):
        out = tools.drug_label_lookup("ibuprofen")
    assert out["found"] and "Avoid with aspirin." in out["text"] and "<p>" not in out["text"]
    assert out["sources"][0]["url"]


def test_drug_label_lookup_not_found_and_network_error():
    with patch("medbot.tools.requests.get", return_value=FakeResp(status=404)):
        assert tools.drug_label_lookup("zzz")["found"] is False
    with patch("medbot.tools.requests.get", side_effect=requests.ConnectionError()):
        assert "error" in tools.run_tool("drug_label_lookup", '{"drug_name": "x"}', ALL)


def test_health_topic_search_parses_xml():
    xml = (b'<nlmSearchResult><list><document url="https://medlineplus.gov/diabetes.html">'
           b'<content name="title">Diabetes</content>'
           b'<content name="FullSummary">&lt;p&gt;High blood sugar.&lt;/p&gt;</content>'
           b'</document></list></nlmSearchResult>')
    with patch("medbot.tools.requests.get", return_value=FakeResp(content=xml)):
        out = tools.health_topic_search("diabetes")
    assert out["found"] and out["topics"][0]["title"] == "Diabetes"
    assert out["topics"][0]["summary"] == "High blood sugar."


def test_drug_label_lookup_skips_labels_missing_the_section():
    payload = {"results": [
        {"openfda": {"brand_name": ["OTC"]}, "warnings": ["only warnings"]},
        {"openfda": {"brand_name": ["Rx"]}, "drug_interactions": ["Avoid anticoagulants."]},
    ]}
    with patch("medbot.tools.requests.get", return_value=FakeResp(json_data=payload)):
        out = tools.drug_label_lookup("ibuprofen")
    assert out["brand_names"] == ["Rx"] and "anticoagulants" in out["text"]
