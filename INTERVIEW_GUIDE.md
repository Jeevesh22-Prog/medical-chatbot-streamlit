# Interview guide: MedRAG Assistant

Read this before the interview. Every answer below matches the actual code.

## 30-second pitch

"I built a medical education chatbot that answers from trusted sources instead of the LLM's memory.
A router sends each question to a specialist agent: drug, condition, calculator or documents. The agent
calls tools: FDA drug labels, MedlinePlus, clinical calculators, and a hybrid RAG knowledge base built on
Qdrant and BM25. Users can upload their own PDFs. Every answer has numbered citations and a grounding
score that measures how much of it the evidence supports. Safety checks run in code before the LLM. It
has a Streamlit UI and a FastAPI API, 65 tests, an evaluation script, CI and Docker."

## Demo script (3 minutes)

1. **Dengue painkiller question:** show the routing caption, the `[1]` citations, the Sources list and the grounding score.
2. **"Is metformin safe with alcohol, and BMI at 85 kg and 170 cm?":** two agents run, and the calculator gives an exact result.
3. **Knowledge base tab:** upload a PDF, then ask about it. Show the page number in the citation.
4. **Retrieval playground:** switch between dense, keyword and hybrid, and point out the different rankings.
5. **"I have severe chest pain":** the emergency banner comes first. Explain that self-harm messages never reach the LLM.
6. **http://localhost:8000/docs:** show the REST API.

## Likely questions

**What is RAG and why use it?**
Retrieval-Augmented Generation: retrieve relevant passages first, then have the LLM answer from them.
It reduces hallucination, gives citations, and lets you add new knowledge without retraining.

**Walk me through your RAG pipeline.**
Load (pypdf for PDFs, keeping page numbers) → chunk (recursive split on paragraphs, then lines, then
sentences, then words, 700 characters with 120 overlap, tracking the markdown section heading) → embed
(bge-small-en-v1.5 through fastembed, or Gemini/OpenAI embeddings) → store in Qdrant with cosine distance →
at query time, run dense search in Qdrant and BM25 keyword search, then fuse the two rankings with
Reciprocal Rank Fusion → top 4 passages go to the LLM as a tool result.

**Why hybrid search?**
Dense embeddings understand meaning ("mosquito-borne fever" ≈ dengue) but can miss exact terms like
drug names or "HbA1c". BM25 is good at exact terms. RRF combines the rankings by position:
score = Σ 1/(60 + rank). That avoids comparing cosine scores with BM25 scores, which are on different scales.

**Why chunk overlap?**
So that a fact split across a chunk boundary still appears whole in at least one chunk.

**How does the multi-agent routing work?**
`medbot/router.py` scores the question against weighted patterns for each specialist (drug names and
suffixes like *-pril*, units like *kg*/*cm*, words like *PDF*/*guideline*, disease names, and Hinglish
words). It picks the top one or two above a threshold, or the general agent if none match. Each
specialist has its own tool list and instructions, which are added to the system prompt. Routing is
rule-based on purpose: it's instant, free and deterministic. The next step would be an LLM-based
classifier for unclear cases.

**How does tool calling work?**
The tools' JSON schemas are sent with the chat request. The model returns `tool_calls`, my code runs
them (`tools.run_tool`) and appends the results as `tool` messages, and the loop repeats up to N rounds.
On the last round, tools are removed so the model has to answer.

**How do you reduce hallucinations?**
(1) The tools provide the facts and the prompt requires using them. (2) Low temperature (0.2).
(3) Numbered citations. (4) The grounding verifier: for each answer sentence, it checks what share of its
key words appear in the retrieved evidence, and flags sentences below 50%. (5) Calculations are done in
code, never by the LLM.

**What are the limits of your grounding score?**
It measures word overlap, not true meaning. A sentence can reuse evidence words and still be wrong.
An improvement would be an NLI model or an LLM-as-judge faithfulness check.

**How did you evaluate it?**
`eval/run_eval.py` uses 45 labelled questions to measure router accuracy (93%), retrieval Hit@3 and MRR
for keyword, dense and hybrid search (hybrid: 100% Hit@3, MRR 0.94 with offline embeddings), and safety
recall (100% on 20 messages). An optional `--e2e` mode measures correct tool use, citation rate and
grounding with a real LLM. Be honest that the sets are small and that you wrote them yourself.

**Why is Qdrant in memory?**
Qdrant's on-disk local mode locks the folder to one process, but I run the Streamlit UI and the
FastAPI API together. So chunks and embeddings are saved as JSON and loaded into an in-memory Qdrant
collection at startup, which is fast for thousands of chunks. In production you set `QDRANT_URL` and use
the Qdrant server; docker-compose does this.

**How is safety handled?**
`safety.py` runs regex checks before anything else. Self-harm language returns helplines (Tele-MANAS
14416, 112, 988) and the LLM is never called. Medical emergency language prepends a banner. The
disclaimer is added in code even if the model leaves it out.

**How would you scale it?**
Qdrant server or cluster, a background job queue for ingesting large PDFs, caching of frequent queries,
streaming responses, authentication and rate limits on the API, and monitoring of latency and grounding.

**What was hardest?**
A good answer: making retrieval robust to both exact medical terms and paraphrases (which led to hybrid
search plus RRF), and keeping the app working when a model download or API fails (fallback embedder,
tool errors returned to the model instead of crashing).

## Numbers to remember

- 5 specialist agents · 4 tools · 2 LLM providers · 3 answer languages
- Chunks: 700 characters, 120 overlap · top-k 4 · RRF k = 60
- 65 automated tests · 45-question router eval · 25-question retrieval eval · 20-message safety eval
