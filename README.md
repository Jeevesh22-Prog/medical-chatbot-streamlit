# ⚕️ MedRAG Assistant: multi-agent medical education chatbot with hybrid RAG

[![CI](https://github.com/Jeevesh22-Prog/medical-chatbot-streamlit/actions/workflows/ci.yml/badge.svg)](https://github.com/Jeevesh22-Prog/medical-chatbot-streamlit/actions/workflows/ci.yml)

A medical **education** assistant that answers questions using **real data sources** instead of the
LLM's memory. A router sends each question to a specialist agent. The agent calls tools (FDA drug labels,
MedlinePlus, clinical calculators and a **Qdrant + BM25 hybrid RAG** knowledge base). A verifier then
scores how well the answer is grounded in the evidence it retrieved.

> ⚠️ Educational use only. Not medical advice, diagnosis or treatment.

**Stack:** Python · Streamlit · FastAPI · OpenAI / Gemini function calling · Qdrant · fastembed (bge-small) · BM25 · pypdf · pytest · Docker · GitHub Actions

<!-- Add a screenshot or GIF of the app here: docs/demo.gif -->

## Highlights

| Feature | Details |
|---|---|
| 🧭 **Multi-agent routing** | Drug, Condition, Calculator, Document and General specialist agents, each with its own tools and instructions. Questions with two intents (for example *"Is metformin safe, and what is my BMI?"*) get two agents. The routing decision and its reasons are shown in the UI. |
| 📚 **Hybrid RAG** | Section-aware chunking (700 chars, 120 overlap). Embeddings from local **bge-small** (free, no key), Gemini or OpenAI. Vectors stored in **Qdrant**. Dense and BM25 keyword results are fused with **Reciprocal Rank Fusion**. |
| 📄 **Chat with your documents** | Upload PDFs, TXT or Markdown (for example a WHO/ICMR guideline or your notes). Answers cite the document, section and page. Duplicate uploads are detected. |
| 🔎 **Retrieval playground** | Compare dense, keyword and hybrid ranking for any query, with cosine and RRF scores. No API key needed. |
| ✅ **Grounding verifier** | Every answer gets a grounding score (share of sentences supported by retrieved evidence). Weakly supported sentences are flagged. |
| 🔢 **Inline citations** | Sources are numbered `[1]`, `[2]` across all tools and listed with excerpts and links. |
| 🛡️ **Safety in code** | Self-harm language gets helplines only, and the model is never called (Tele-MANAS 14416, 112, 988). Emergencies get a banner first. A disclaimer is always added. |
| 🇮🇳 **Indian languages** | Answers in English, Hindi or Hinglish. The router understands Hinglish (*dawai, bukhar, lakshan…*). |
| 📊 **Analytics** | Per-session latency, API calls, tool usage, agent distribution and average grounding. |
| 🌐 **REST API** | FastAPI with Swagger docs: `/chat`, `/search`, `/documents`, `/calculate`, `/route`, `/health`. |
| 🧪 **Tested and evaluated** | 67 pytest tests (no network or key needed), an offline evaluation harness, CI on GitHub Actions, and Docker Compose with a Qdrant server. |

## Architecture

```mermaid
flowchart LR
    Q[User question<br/>text / image] --> S{Safety check}
    S -- self-harm --> H[Helplines only<br/>LLM never called]
    S --> R[Router]
    R --> D[💊 Drug agent]
    R --> C[🩺 Condition agent]
    R --> K[🧮 Calculator agent]
    R --> X[📚 Document agent]
    D & C & K & X --> L[LLM tool-calling loop]
    L <--> T1[openFDA labels]
    L <--> T2[MedlinePlus]
    L <--> T3[Clinical calculators]
    L <--> T4[RAG: Qdrant dense + BM25 → RRF]
    L --> V[Grounding verifier]
    V --> A[Answer + citations + follow-ups]
```

```
app.py                 Streamlit UI: chat, knowledge base, analytics, architecture tabs
api.py                 FastAPI REST API (Swagger at /docs)
medbot/
  agent.py             Orchestrator: safety -> router -> tool loop -> verifier
  router.py            Multi-agent router and specialist definitions
  tools.py             openFDA, MedlinePlus, calculators, knowledge-base tool + schemas
  grounding.py         Grounding / hallucination score
  safety.py            Emergency detection, helplines, disclaimer enforcement
  config.py            Providers, models, languages, RAG settings
  rag/
    loaders.py         PDF / TXT / MD loading with page numbers
    chunker.py         Recursive, section-aware chunking with overlap
    embeddings.py      bge-small (fastembed), Gemini/OpenAI, offline fallback
    bm25.py            Dependency-free BM25
    knowledge_base.py  Qdrant index, hybrid search with RRF, ingestion, persistence
data/knowledge_base/   Sample WHO-referenced fact sheets (diabetes, hypertension, dengue, asthma, anaemia, TB, ORS)
eval/                  Labelled question sets + evaluation script
tests/                 67 pytest tests (mocked LLM and HTTP)
```

## Evaluation

`python eval/run_eval.py` runs offline (no key needed). Results on the bundled knowledge base
(7 documents, 37 chunks), using the offline hashing embedder that CI uses:

| Component | Metric | Result |
|---|---|---|
| Router (45 labelled questions) | Exact route accuracy | 93% |
| Router | Needed tool available to the routed agent | 100% |
| Retrieval, hybrid (25 questions) | Hit@3 / MRR | 100% / 0.94 |
| Retrieval, keyword only | Hit@3 / MRR | 100% / 0.98 |
| Retrieval, dense only (hashing) | Hit@3 / MRR | 96% / 0.85 |
| Safety layer (20 messages) | Recall on risky messages | 100% |

Run `python eval/run_eval.py --embedder local` for real semantic embeddings (bge-small).
Run `python eval/run_eval.py --e2e` with `GEMINI_API_KEY` set for end-to-end metrics: correct tool use,
citation rate, average grounding and latency.

*Honest note:* the evaluation sets are small and were written by the author, so treat the numbers as
regression tests, not a benchmark. The last 10 router questions were added afterwards as a held-out
check, and the router was not tuned on them.

## Quick start

1. **Windows:** double-click `run_demo.bat` (macOS/Linux: `./run_demo.sh`). It creates a virtual
   environment, installs dependencies and opens http://localhost:8501. The first run downloads the
   ~70 MB bge-small embedding model.
2. Paste an API key in the sidebar. **Gemini is free:** get a key at https://aistudio.google.com/apikey.
3. Try these:
   - *Which painkiller should be avoided in dengue, and why?* → Condition agent + RAG, with citations
   - *What are the drug interactions of ibuprofen?* → Drug agent + FDA label
   - *Is metformin safe with alcohol, and what is my BMI at 85 kg and 170 cm?* → two agents
   - *TB ke lakshan kya hain?* with the language set to Hinglish
   - Upload a PDF in **Knowledge base**, then ask about it
   - *I have severe chest pain* → emergency banner comes first

### REST API

```bash
uvicorn api:app --port 8000          # or run_api.bat; docs at http://localhost:8000/docs

curl -X POST localhost:8000/search -H "Content-Type: application/json" \
     -d '{"query": "dengue warning signs", "k": 3}'
curl -X POST localhost:8000/chat -H "X-API-Key: $GEMINI_API_KEY" -H "Content-Type: application/json" \
     -d '{"message": "Which painkiller should be avoided in dengue?", "language": "English"}'
curl -F "file=@guideline.pdf" localhost:8000/documents
```

### Docker (UI + API + Qdrant server)

```bash
GEMINI_API_KEY=... docker compose up --build
# UI :8501 · API :8000/docs · Qdrant dashboard :6333/dashboard
```

### Tests

```bash
pytest -q                 # 67 tests, no network or API key needed
```

**CI:** GitHub Actions (`.github/workflows/ci.yml`) runs the tests and the offline evaluation on Python 3.10 and 3.12 for every push.

## Design decisions

- **Hybrid search instead of dense only:** medical questions often hinge on exact terms (drug names,
  HbA1c, rifampicin). BM25 catches those, dense vectors catch paraphrases, and RRF combines the two
  rankings without tuning score weights.
- **Qdrant in memory with a JSON cache:** chunk texts and embeddings are saved to disk and loaded into
  Qdrant at startup. This avoids the single-process file lock of Qdrant's on-disk mode, so the UI and
  the API can share one knowledge base. Set `QDRANT_URL` to use a real Qdrant server.
- **Rule-based router:** it is instant, free, deterministic and explainable, and easy to unit test and
  evaluate. Each specialist gets only the tools it needs, so the LLM sees fewer, more relevant options.
- **Safety before the LLM:** self-harm detection blocks the model call entirely. Safety is not left to
  the prompt.
- **Graceful degradation:** if the embedding model cannot download or an API fails, the app falls back
  to offline embeddings and reports tool errors to the model instead of crashing.

## Limitations

- Not a medical device; answers can be wrong. Emergency detection is keyword-based and can miss
  messages or raise false alarms.
- The grounding score measures word overlap with the evidence, not true factual entailment. It does
  not score Hindi answers.
- openFDA covers US drug labels only, and MedlinePlus is US-oriented, English content.
- Scanned PDFs need OCR before they can be uploaded.

## Roadmap

- Cross-encoder re-ranking and an LLM-as-judge faithfulness metric
- India-specific drug data (CDSCO) and more Indian languages
- Streaming responses and user accounts with saved chats
