from fastapi.testclient import TestClient

import api

client = TestClient(api.app)


def test_health_reports_knowledge_base():
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["knowledge_base"]["chunks"] > 0


def test_search_endpoint():
    res = client.post("/search", json={"query": "warning signs of severe dengue", "k": 2})
    assert res.status_code == 200 and "Dengue" in res.json()["results"][0]["source"]


def test_calculate_endpoint_and_validation():
    ok = client.post("/calculate", json={"calculator": "bmi", "parameters": {"weight_kg": 70, "height_cm": 175}})
    assert ok.json()["bmi"] == 22.9
    bad = client.post("/calculate", json={"calculator": "bmi", "parameters": {"weight_kg": -1, "height_cm": 175}})
    assert bad.status_code == 422


def test_route_endpoint():
    assert client.post("/route", json={"message": "BMI for 70 kg 175 cm"}).json()["route"] == "calculator"


def test_document_upload_list_and_delete():
    res = client.post("/documents", files={"file": ("notes.md", b"# Cholera\nCholera spreads through contaminated water.", "text/markdown")})
    assert res.status_code == 201
    doc_id = res.json()["doc_id"]
    assert any(d["doc_id"] == doc_id for d in client.get("/documents").json()["documents"])
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_bad_upload_rejected():
    assert client.post("/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 422


def test_chat_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert client.post("/chat", json={"message": "hi"}).status_code == 401


def test_chat_uses_agent(monkeypatch):
    from medbot.agent import AgentResult

    monkeypatch.setattr(api.MedicalAgent, "run", lambda self, history, text: AgentResult(answer="ok [1]"))
    res = client.post("/chat", json={"message": "hi", "language": "Hinglish"}, headers={"X-API-Key": "k"})
    assert res.status_code == 200 and res.json()["answer"] == "ok [1]"
