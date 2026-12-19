"""Streamlit UI for the Medical Education Assistant (multi-agent + hybrid RAG)."""

import base64
import hashlib
import os
import time
from datetime import datetime
from io import BytesIO

import pandas as pd
import streamlit as st
from openai import OpenAI
from PIL import Image

from medbot import router, safety, tools
from medbot.agent import AgentError, MedicalAgent
from medbot.config import (
    AGENT_MODES,
    DEFAULT_PROVIDER,
    LANGUAGES,
    MAX_IMAGE_SIDE_PX,
    MAX_UPLOAD_MB,
    PROVIDERS,
)
from medbot.rag.embeddings import get_embedder
from medbot.rag.knowledge_base import KnowledgeBase
from medbot.rag.loaders import LoaderError

st.set_page_config(page_title="MedRAG Assistant", page_icon="⚕️", layout="wide")

STARTERS = [
    "What are the drug interactions of ibuprofen?",
    "Which painkiller should be avoided in dengue, and why?",
    "BMI for 70 kg and 175 cm?",
    "What HbA1c level is used to diagnose diabetes?",
    "TB ke lakshan kya hain aur ilaj kitne mahine chalta hai?",
    "Is metformin safe with alcohol, and what is my BMI at 85 kg and 170 cm?",
]

for key, default in {"messages": [], "pending": None, "log": []}.items():
    st.session_state.setdefault(key, default)


def default_api_key(env_name: str) -> str:
    """Prefer Streamlit secrets / env var so the key never has to be typed."""
    try:
        if env_name in st.secrets:
            return st.secrets[env_name]
    except Exception:  # no secrets file present
        pass
    return os.getenv(env_name, "")


def encode_image(file) -> tuple:
    """Return (PIL image, base64 JPEG) resized to a sane size."""
    image = Image.open(file)
    image.thumbnail((MAX_IMAGE_SIDE_PX, MAX_IMAGE_SIDE_PX))
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=85)
    return image, base64.b64encode(buffer.getvalue()).decode()


@st.cache_resource(show_spinner="Loading knowledge base and embedding model (first run downloads ~70 MB)...")
def load_kb(embedding_kind: str, provider: str, key_hash: str, _api_key: str) -> KnowledgeBase:
    client = None
    if embedding_kind == "api":
        cfg = PROVIDERS[provider]
        client = OpenAI(api_key=_api_key, base_url=cfg["base_url"], timeout=30, max_retries=2)
    embedder = get_embedder(embedding_kind, client=client, api_model=PROVIDERS[provider]["embedding_model"])
    kb = KnowledgeBase(embedder)
    kb.ensure_seeded()
    return kb


def render_sources(sources, steps, route_label=None, grounding=None, stats=None):
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("⏱️ Time", f"{stats['latency_s']:.1f}s")
        c2.metric("API calls", stats["api_calls"])
        c3.metric("Tools used", stats["tools"])
        c4.metric(
            "Grounding",
            stats["grounding"],
            help="Share of answer sentences supported by retrieved evidence (hallucination check).",
        )
    if route_label:
        st.caption(f"Routed to: **{route_label}**")
    if not (steps or sources):
        return
    if sources:
        with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
            for src in sources:
                title = f"[{src['title']}]({src['url']})" if src.get("url") else src["title"]
                st.markdown(f"**[{src.get('n', '•')}]** {title}")
                if src.get("excerpt"):
                    st.caption(src["excerpt"] + "…")
    with st.expander("🔧 Agent trace (tool calls)", expanded=False):
        for step in steps:
            st.markdown(f"**{tools.tool_label(step['tool'])}** `{step['arguments']}` · {step.get('ms', 0)} ms")
            st.json(step["output"], expanded=False)
        if grounding and grounding.get("unsupported"):
            st.markdown("**Sentences with weak evidence support (check these):**")
            for s in grounding["unsupported"]:
                st.markdown(f"- _{s}_")


def chat_markdown() -> str:
    lines = [f"# MedRAG Assistant chat export\n_{datetime.now():%d %b %Y, %H:%M}_\n"]
    for m in st.session_state.messages:
        lines.append(f"## {'You' if m['role'] == 'user' else 'Assistant'}\n\n{m['content']}\n")
        for src in (m.get("meta") or {}).get("sources", []):
            lines.append(f"- [{src.get('n', '')}] {src['title']} {src.get('url', '')}")
    lines.append(f"\n---\n{safety.DISCLAIMER}")
    return "\n".join(lines)


# ----------------------------- Sidebar ----------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")
    provider_names = list(PROVIDERS)
    provider = st.selectbox("Provider", provider_names, index=provider_names.index(DEFAULT_PROVIDER))
    cfg = PROVIDERS[provider]
    api_key = st.text_input(
        "API key",
        type="password",
        value=default_api_key(cfg["key_env"]),
        placeholder=cfg["key_placeholder"],
        help=cfg["key_help"] + f". Or set {cfg['key_env']} in env / .streamlit/secrets.toml.",
        key=f"api_key_{provider}",
    )
    api_key = api_key.strip().strip("\"'").strip()  # tolerate pasted quotes/whitespace
    st.caption(cfg["key_help"])
    model = st.selectbox("Model", cfg["models"])
    custom_model = st.text_input("Custom model name (optional)", help="Use this if a model above is retired.")
    model = custom_model.strip() or model
    language = st.selectbox("Answer language", list(LANGUAGES))
    mode = st.radio("Agent mode", list(AGENT_MODES), index=1)
    use_router = st.toggle("Multi-agent routing", value=True, help="Send each question to specialist agent(s).")

    with st.expander("Advanced"):
        embedding_choice = st.selectbox(
            "Embeddings for RAG",
            ["Local bge-small (free)", "Provider API", "Offline hashing"],
            help="Local runs on your CPU with no key. Provider API uses Gemini/OpenAI embeddings.",
        )
        enabled = st.multiselect(
            "Tools",
            list(tools.TOOLS),
            default=list(tools.TOOLS),
            format_func=tools.tool_label,
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1, help="Lower = more factual. Ignored by Gemini 3+ models, which use their own defaults.")

    c1, c2 = st.columns(2)
    if c1.button("🗑️ Clear chat", width="stretch"):
        st.session_state.messages, st.session_state.log = [], []
        st.rerun()
    c2.download_button(
        "⬇️ Export",
        chat_markdown(),
        file_name="medrag-chat.md",
        mime="text/markdown",
        width="stretch",
        disabled=not st.session_state.messages,
    )
    st.caption("Data: openFDA · MedlinePlus (NLM) · WHO fact sheets · your documents. Educational use only.")

embedding_kind = {"Local bge-small (free)": "local", "Provider API": "api", "Offline hashing": "hashing"}[embedding_choice]
if embedding_kind == "api" and not api_key:
    st.sidebar.warning("Provider API embeddings need an API key; using offline embeddings.")
    embedding_kind = "hashing"
kb = load_kb(embedding_kind, provider, hashlib.sha256(api_key.encode()).hexdigest()[:8], api_key)

# ------------------------------- Main ------------------------------------ #
st.title("⚕️ MedRAG Assistant")
st.caption("Multi-agent medical education assistant · hybrid RAG (Qdrant + BM25) · openFDA · MedlinePlus")
st.warning(
    "Educational information only — not medical advice, diagnosis or treatment. "
    "In an emergency call **112** (India) / 911 (US) / 999 (UK)."
)

tab_chat, tab_kb, tab_stats, tab_about = st.tabs(["💬 Chat", "📚 Knowledge base", "📊 Analytics", "🏗️ How it works"])

# ------------------------------- Chat ------------------------------------ #
with tab_chat:
    if not st.session_state.messages:
        st.markdown("**Try one of these:**")
        cols = st.columns(3)
        for i, q in enumerate(STARTERS):
            if cols[i % 3].button(q, key=f"starter_{i}", width="stretch"):
                st.session_state.pending = q
                st.rerun()

    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if "image" in message:
                st.image(message["image"], width=300)
            st.markdown(message["content"])
            meta = message.get("meta")
            if meta:
                render_sources(meta["sources"], meta["steps"], meta.get("route_label"), meta.get("grounding"), meta.get("stats"))
                if idx == len(st.session_state.messages) - 1 and meta.get("suggestions"):
                    st.markdown("**Ask next:**")
                    for j, s in enumerate(meta["suggestions"]):
                        if st.button(f"↪ {s}", key=f"sugg_{idx}_{j}"):
                            st.session_state.pending = s
                            st.rerun()

prompt = st.chat_input(
    "Ask a medical education question (you can attach an image)...",
    accept_file=True,
    file_type=["png", "jpg", "jpeg"],
)
text, files = None, []
if st.session_state.pending:
    text, st.session_state.pending = st.session_state.pending, None
elif prompt:
    text = (prompt.text or "").strip() or "Please describe this image for educational purposes."
    files = prompt.files or []

def handle_question(text, files):
    with tab_chat:
        decision = router.route(text)
        needs_llm = not (decision.emergency and decision.emergency.blocks_llm)
        if needs_llm and not api_key:
            st.error(f"Enter your {provider} API key in the sidebar (or set {cfg['key_env']}).")
            return

        user_message = {"role": "user", "content": text}
        image_b64 = None
        if files:
            try:
                image, image_b64 = encode_image(files[0])
                user_message["image"] = image
            except Exception:
                st.error("Could not read that image. Please upload a valid PNG or JPG.")
                return

        with st.chat_message("user"):
            if "image" in user_message:
                st.image(user_message["image"], width=300)
            st.markdown(text)

        # Text-only history for model context (images are not re-sent every turn)
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        st.session_state.messages.append(user_message)

        with st.chat_message("assistant"):
            try:
                agent = MedicalAgent(
                    api_key=api_key or "not-needed",
                    model=model,
                    enabled_tools=enabled,
                    max_tool_rounds=AGENT_MODES[mode],
                    temperature=temperature,
                    base_url=cfg["base_url"],
                    provider=provider.split(" (")[0],
                    kb=kb,
                    language=language,
                    use_router=use_router,
                )
                with st.status(f"Routing to {decision.label}...", expanded=False) as status:
                    result = agent.run(history, text, image_b64)
                    status.update(label=f"Answered by {decision.label}", state="complete")

                g = result.grounding
                grounding_meta = {"score": g.score, "unsupported": g.unsupported} if g and g.checked else None
                meta = {
                    "steps": result.steps,
                    "sources": result.sources,
                    "route_label": result.route.label if result.route else None,
                    "grounding": grounding_meta,
                    "suggestions": result.suggestions,
                    "stats": {
                        "latency_s": result.latency_ms / 1000,
                        "api_calls": result.api_calls,
                        "tools": len(result.tools_used),
                        "grounding": f"{g.score:.0%}" if g and g.checked else "n/a",
                    },
                }
                st.session_state.messages.append({"role": "assistant", "content": result.answer, "meta": meta})
                st.session_state.log.append(
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "question": text[:60],
                        "route": result.route.route if result.route else "-",
                        "agents": ", ".join(result.route.specialists) if result.route else "-",
                        "tools": ", ".join(result.tools_used) or "-",
                        "latency_s": round(result.latency_ms / 1000, 2),
                        "api_calls": result.api_calls,
                        "grounding": g.score if g and g.checked else None,
                        "sources": len(result.sources),
                    }
                )
                st.rerun()  # redraw so sources and follow-up buttons appear
            except AgentError as exc:
                # Show the error, but do not save it into the chat history
                st.session_state.messages.pop()  # drop the user message that got no answer
                st.error(f"❌ {exc}")


if text:
    handle_question(text, files)

# --------------------------- Knowledge base ------------------------------ #
with tab_kb:
    stats = kb.stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", stats["documents"])
    c2.metric("Chunks indexed", stats["chunks"])
    c3.metric("Embedding model", stats["embedder"])
    st.caption(f"Vector store: {stats['vector_store']} · collection `{stats['collection']}` · hybrid search = dense + BM25 with Reciprocal Rank Fusion")

    uploads = st.file_uploader(
        f"Add your own documents (PDF, TXT, MD · up to {MAX_UPLOAD_MB} MB) — e.g. a WHO/ICMR guideline or your class notes",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploads and st.button("📥 Index uploaded files", type="primary"):
        for up in uploads:
            data = up.getvalue()
            if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"{up.name}: larger than {MAX_UPLOAD_MB} MB.")
                continue
            try:
                with st.spinner(f"Chunking and embedding {up.name}..."):
                    info = kb.add_document(data, up.name)
                if info["duplicate"]:
                    st.info(f"{up.name} is already indexed.")
                else:
                    st.success(f"Indexed {up.name}: {info['chunks']} chunks from {info['pages']} page(s).")
            except LoaderError as exc:
                st.error(str(exc))

    st.subheader("Indexed documents")
    for doc in kb.documents():
        c1, c2, c3, c4 = st.columns([5, 1, 1, 1])
        title = f"[{doc['source']}]({doc['url']})" if doc["url"] else doc["source"]
        c1.markdown(f"{'📄' if not doc['seed'] else '📘'} {title}")
        c2.caption(f"{doc['chunks']} chunks")
        c3.caption(f"{doc['pages']} page(s)")
        if c4.button("Delete", key=f"del_{doc['doc_id']}"):
            kb.delete_document(doc["doc_id"])
            st.rerun()

    st.subheader("🔍 Retrieval playground")
    st.caption("See exactly what the RAG step retrieves, and compare dense vs keyword vs hybrid ranking. No API key needed.")
    q = st.text_input("Search query", "which painkiller to avoid in dengue")
    search_mode = st.radio("Mode", ["hybrid", "dense", "keyword"], horizontal=True)
    if q:
        hits = kb.search(q, k=5, mode=search_mode)
        if not hits:
            st.info("No matches.")
        for rank, h in enumerate(hits, 1):
            where = h["source"] + (f" › {h['section']}" if h["section"] else "") + (f" · p.{h['page']}" if h["page"] > 1 else "")
            ranks = f"dense #{h['dense_rank'] or '-'} · keyword #{h['keyword_rank'] or '-'} · RRF {h['score']}"
            if h["similarity"] is not None:
                ranks += f" · cosine {h['similarity']}"
            with st.container(border=True):
                st.markdown(f"**{rank}. {where}**  \n<small>{ranks}</small>", unsafe_allow_html=True)
                st.write(h["text"])

# ------------------------------ Analytics -------------------------------- #
with tab_stats:
    log = st.session_state.log
    if not log:
        st.info("Ask a few questions in the Chat tab to see analytics for this session.")
    else:
        df = pd.DataFrame(log)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Questions", len(df))
        c2.metric("Avg latency", f"{df['latency_s'].mean():.1f}s")
        c3.metric("Avg API calls", f"{df['api_calls'].mean():.1f}")
        grounded = df["grounding"].dropna()
        c4.metric("Avg grounding", f"{grounded.mean():.0%}" if len(grounded) else "n/a")
        left, right = st.columns(2)
        with left:
            st.markdown("**Questions per agent**")
            st.bar_chart(df["route"].value_counts())
        with right:
            st.markdown("**Tool usage**")
            tool_counts = df["tools"].str.split(", ").explode()
            st.bar_chart(tool_counts[tool_counts != "-"].value_counts())
        st.markdown("**Request log**")
        st.dataframe(df, width="stretch", hide_index=True)

# ---------------------------- How it works ------------------------------- #
with tab_about:
    st.markdown("### Architecture")
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4ff", fontname="Helvetica"];
          q [label="User question\\n(text / image)"]; s [label="Safety check\\n(self-harm, emergency)", fillcolor="#ffecec"];
          r [label="Router\\n(multi-agent)"]; a [label="Specialist agent(s)\\nLLM tool-calling loop"];
          fda [label="openFDA\\ndrug labels"]; ml [label="MedlinePlus"]; calc [label="Clinical\\ncalculators"];
          rag [label="RAG: Qdrant dense\\n+ BM25 → RRF"]; v [label="Verifier\\n(grounding score)"];
          out [label="Answer + [n] citations\\n+ follow-ups", fillcolor="#eaffea"];
          q -> s -> r -> a; a -> fda; a -> ml; a -> calc; a -> rag; a -> v -> out;
          s -> out [label="helplines", style=dashed];
        }
        """
    )
    st.markdown(
        """
| Layer | What it does |
|---|---|
| **Safety** | Regex checks run *before* the LLM. Self-harm → helplines only (model never called). Emergencies → banner first. Disclaimer enforced in code. |
| **Router** | Scores the question for drug, condition, calculator and document intents and picks 1–2 specialist agents, each with its own tools and instructions. |
| **RAG** | Documents are chunked (700 chars, 120 overlap, section-aware), embedded (bge-small / Gemini / OpenAI) and stored in Qdrant. Search fuses dense vectors and BM25 keywords with Reciprocal Rank Fusion. |
| **Verifier** | Measures how many answer sentences are supported by the retrieved evidence and flags weak ones. |
| **API** | The same agent is exposed as a FastAPI REST service (`/chat`, `/search`, `/documents`, `/calculate`, `/route`). |
"""
    )

st.markdown("---")
st.caption(safety.DISCLAIMER)
