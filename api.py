"""FastAPI REST API for the medical education assistant.

Run:   uvicorn api:app --reload --port 8000
Docs:  http://localhost:8000/docs  (interactive Swagger UI)
"""

import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from medbot import router, tools
from medbot.agent import AgentError, MedicalAgent
from medbot.config import LANGUAGES, MAX_UPLOAD_MB, PROVIDERS
from medbot.rag import get_knowledge_base
from medbot.rag.loaders import LoaderError

PROVIDER_ALIASES = {"gemini": "Google Gemini (free key)", "openai": "OpenAI (paid)"}

app = FastAPI(
    title="Medical Education Assistant API",
    version="3.0.0",
    description="Multi-agent, tool-calling medical education assistant with hybrid RAG (Qdrant + BM25). "
    "Educational use only - not medical advice.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def kb():
    return get_knowledge_base()


# ------------------------------ Schemas ---------------------------------- #
class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: List[Message] = []
    provider: str = Field("gemini", description="'gemini' or 'openai'")
    model: Optional[str] = None
    language: str = "English"
    max_tool_rounds: int = Field(3, ge=0, le=5)
    tools: Optional[List[str]] = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(4, ge=1, le=10)
    mode: str = Field("hybrid", pattern="^(hybrid|dense|keyword)$")


class CalculateRequest(BaseModel):
    calculator: str
    parameters: Dict[str, Any]


class RouteRequest(BaseModel):
    message: str


# ------------------------------ Endpoints -------------------------------- #
@app.get("/health")
def health():
    return {"status": "ok", "knowledge_base": kb().stats(), "tools": list(tools.TOOLS)}


@app.post("/route")
def route(req: RouteRequest):
    """Show which specialist agent(s) would handle a question, and why."""
    d = router.route(req.message)
    return {"route": d.route, "agents": d.specialists, "label": d.label, "tools": d.tools, "scores": d.scores, "reasons": d.reasons}


@app.post("/chat")
def chat(req: ChatRequest, x_api_key: Optional[str] = Header(None)):
    provider = PROVIDER_ALIASES.get(req.provider.lower())
    if not provider:
        raise HTTPException(400, "provider must be 'gemini' or 'openai'")
    cfg = PROVIDERS[provider]
    api_key = x_api_key or os.getenv(cfg["key_env"], "")
    if not api_key:
        raise HTTPException(401, f"Send the key in the X-API-Key header or set {cfg['key_env']}.")
    if req.language not in LANGUAGES:
        raise HTTPException(400, f"language must be one of {list(LANGUAGES)}")
    agent = MedicalAgent(
        api_key=api_key,
        model=req.model or cfg["models"][0],
        enabled_tools=req.tools or list(tools.TOOLS),
        max_tool_rounds=req.max_tool_rounds,
        base_url=cfg["base_url"],
        provider=provider.split(" (")[0],
        kb=kb(),
        language=req.language,
    )
    try:
        result = agent.run([m.model_dump() for m in req.history], req.message)
    except AgentError as exc:
        raise HTTPException(502, str(exc))
    return result.to_dict()


@app.post("/search")
def search(req: SearchRequest):
    """Hybrid retrieval over the knowledge base (no LLM call, no key needed)."""
    return {"query": req.query, "mode": req.mode, "results": kb().search(req.query, k=req.k, mode=req.mode)}


@app.post("/calculate")
def calculate(req: CalculateRequest):
    try:
        return tools.clinical_calculator(req.calculator, req.parameters)
    except tools.ToolError as exc:
        raise HTTPException(422, str(exc))


@app.get("/documents")
def list_documents():
    return {"documents": kb().documents(), "stats": kb().stats()}


@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    try:
        return kb().add_document(data, file.filename or "upload.txt")
    except LoaderError as exc:
        raise HTTPException(422, str(exc))


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if not kb().delete_document(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": doc_id}
