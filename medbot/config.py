"""Central configuration for the app."""

import os
from pathlib import Path

# Both providers expose an OpenAI-compatible chat API, so one client works for both.
PROVIDERS = {
    "Google Gemini (free key)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
        "embedding_model": "gemini-embedding-001",
        "key_env": "GEMINI_API_KEY",
        "key_placeholder": "AIza...",
        "key_help": "Free key (no card): https://aistudio.google.com/apikey",
    },
    "OpenAI (paid)": {
        "base_url": None,
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        "embedding_model": "text-embedding-3-small",
        "key_env": "OPENAI_API_KEY",
        "key_placeholder": "sk-...",
        "key_help": "Create a key at https://platform.openai.com/api-keys (needs billing credit)",
    },
}
DEFAULT_PROVIDER = "Google Gemini (free key)"

# How many tool-calling rounds the agent may use before it must answer.
AGENT_MODES = {
    "Simple (no tools, 1 API call)": 0,
    "Standard (up to 3 tool rounds)": 3,
    "Advanced (up to 5 tool rounds)": 5,
}

# Answer languages offered in the UI (instruction appended to the system prompt).
LANGUAGES = {
    "English": "Answer in clear, simple English.",
    "Hindi (हिन्दी)": "Answer in simple Hindi (Devanagari script). Keep drug names and medical terms in English in brackets.",
    "Hinglish": "Answer in Hinglish (Hindi written in Roman script, mixed with English), as spoken in India.",
}

MAX_HISTORY_MESSAGES = 10  # text messages sent back to the model for context
MAX_OUTPUT_TOKENS = 2048  # Gemini 2.5 'thinking' tokens count toward this
REQUEST_TIMEOUT_S = 30.0
MAX_IMAGE_SIDE_PX = 1024

# ------------------------------ RAG -------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("MEDBOT_DATA_DIR", PROJECT_ROOT / "data"))
SEED_DOCS_DIR = PROJECT_ROOT / "data" / "knowledge_base"
INDEX_DIR = DATA_DIR / "index"  # chunks.json + Qdrant collections (git-ignored)

CHUNK_SIZE = 700  # characters
CHUNK_OVERLAP = 120
TOP_K = 4
RRF_K = 60  # Reciprocal Rank Fusion constant
LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # via fastembed (ONNX, CPU, ~70 MB, free)
MAX_UPLOAD_MB = 20
