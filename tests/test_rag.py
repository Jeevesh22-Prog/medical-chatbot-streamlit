import pytest

from medbot import tools
from medbot.rag.bm25 import BM25
from medbot.rag.chunker import chunk_pages
from medbot.rag.embeddings import HashingEmbedder, get_embedder
from medbot.rag.knowledge_base import KnowledgeBase
from medbot.rag.loaders import LoaderError, Page, load_bytes


@pytest.fixture()
def kb(tmp_path):
    kb = KnowledgeBase(HashingEmbedder(), index_dir=tmp_path)
    kb.ensure_seeded()
    return kb


def test_chunker_respects_size_overlap_and_sections():
    text = "# Intro\n" + ("Sentence about dengue fever. " * 60) + "\n# Treatment\nUse paracetamol."
    chunks = chunk_pages([Page(text, 1)], "d1", "Doc", size=300, overlap=50)
    assert all(len(c.text) <= 360 for c in chunks)
    assert chunks[0].section == "Intro" and chunks[-1].section == "Treatment"
    assert len({c.id for c in chunks}) == len(chunks)


def test_loader_rejects_unsupported_and_empty_files():
    with pytest.raises(LoaderError):
        load_bytes(b"data", "file.docx")
    with pytest.raises(LoaderError):
        load_bytes(b"   ", "empty.txt")


def test_bm25_ranks_relevant_document_first():
    bm = BM25(["dengue is spread by mosquitoes", "asthma inhalers help breathing", "tb treatment takes six months"])
    assert bm.search("how long does tb treatment take", 3)[0][0] == 2


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(64)
    a, b = e.embed(["fever and cough"])[0], e.embed(["fever and cough"])[0]
    assert a == b and abs(sum(x * x for x in a) - 1) < 1e-6


def test_get_embedder_falls_back_when_local_model_unavailable(monkeypatch):
    import medbot.rag.embeddings as emb

    def broken(*a, **k):
        raise RuntimeError("no internet")

    monkeypatch.setattr(emb, "LocalEmbedder", broken)
    emb._cache.clear()
    assert isinstance(get_embedder("local"), HashingEmbedder)


def test_seed_documents_indexed(kb):
    stats = kb.stats()
    assert stats["documents"] >= 7 and stats["chunks"] > 20
    assert all(d["url"].startswith("https://www.who.int") for d in kb.documents())


@pytest.mark.parametrize("mode", ["hybrid", "dense", "keyword"])
def test_search_finds_the_right_document(kb, mode):
    hits = kb.search("which painkiller should be avoided in dengue", k=3, mode=mode)
    assert any("Dengue" in h["source"] for h in hits)


def test_hybrid_reports_both_rankings(kb):
    top = kb.search("HbA1c diagnosis of diabetes", k=1)[0]
    assert top["section"] == "Diagnosis" and top["dense_rank"] and top["keyword_rank"]


def test_upload_duplicate_delete_and_persistence(kb, tmp_path):
    info = kb.add_document(b"Malaria is spread by Anopheles mosquitoes at night.", "malaria_notes.txt")
    assert info["chunks"] == 1 and not info["duplicate"]
    assert kb.add_document(b"Malaria is spread by Anopheles mosquitoes at night.", "copy.txt")["duplicate"]
    assert kb.search("Anopheles", k=1)[0]["doc_id"] == info["doc_id"]

    reopened = KnowledgeBase(HashingEmbedder(), index_dir=tmp_path)  # e.g. the API process
    assert reopened.stats()["chunks"] == kb.stats()["chunks"]

    assert kb.delete_document(info["doc_id"]) and not kb.delete_document(info["doc_id"])
    assert all(h["doc_id"] != info["doc_id"] for h in kb.search("Anopheles", k=5))


def test_search_can_be_limited_to_documents(kb):
    doc = next(d for d in kb.documents() if "Asthma" in d["source"])
    hits = kb.search("treatment", k=5, doc_ids=[doc["doc_id"]])
    assert hits and all(h["doc_id"] == doc["doc_id"] for h in hits)


def test_knowledge_base_tool_returns_passages_and_sources(kb):
    out = tools.run_tool("knowledge_base_search", '{"query": "TB treatment duration"}', ["knowledge_base_search"], kb=kb)
    assert out["found"] and "Tuberculosis" in out["passages"][0]["source"]
    assert out["sources"][0]["url"]


def test_knowledge_base_tool_ignores_injected_kb_argument(kb):
    out = tools.run_tool("knowledge_base_search", '{"query": "asthma", "kb": "evil"}', ["knowledge_base_search"], kb=kb)
    assert out["found"]
