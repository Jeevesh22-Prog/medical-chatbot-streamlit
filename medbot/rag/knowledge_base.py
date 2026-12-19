"""Knowledge base: ingestion, Qdrant vector index and hybrid (dense + BM25) retrieval.

Storage design
--------------
* ``chunks.json``            - every chunk's text + metadata (source of truth)
* ``vectors-<embedder>.json`` - cached embeddings, so restarts do not re-embed
* Qdrant collection          - in-memory by default (rebuilt from the caches in seconds),
                               or a real Qdrant server when ``QDRANT_URL`` is set (docker compose)

Keeping Qdrant in memory avoids the file lock of Qdrant's on-disk local mode, so the Streamlit
UI and the FastAPI server can share one knowledge base folder at the same time.
"""

import hashlib
import json
import os
import re
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    VectorParams,
)

from ..config import CHUNK_OVERLAP, CHUNK_SIZE, INDEX_DIR, RRF_K, SEED_DOCS_DIR, TOP_K
from .bm25 import BM25
from .chunker import Chunk, chunk_pages
from .embeddings import Embedder, get_embedder
from .loaders import load_bytes

_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)


def _front_matter(text: str) -> (dict, str):
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[match.end() :]


class KnowledgeBase:
    def __init__(self, embedder: Optional[Embedder] = None, index_dir: Path = INDEX_DIR, qdrant_url: str = None):
        self.embedder = embedder or get_embedder("auto")
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_path = self.index_dir / "chunks.json"
        self._lock = threading.RLock()
        url = qdrant_url or os.getenv("QDRANT_URL")
        self.qdrant = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self.backend = f"Qdrant server ({url})" if url else "Qdrant (in-memory)"
        self.collection = re.sub(r"[^a-zA-Z0-9_-]", "_", f"medbot_{self.embedder.name}")
        self.chunks: List[Chunk] = []
        self._mtime = None
        self._bm25: Optional[BM25] = None
        self._reload(force=True)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    @property
    def _vectors_path(self) -> Path:
        return self.index_dir / f"vectors-{self.collection}.json"

    def _reload(self, force: bool = False) -> None:
        """Re-read chunks.json if another process (UI / API) changed it."""
        mtime = self.chunks_path.stat().st_mtime if self.chunks_path.exists() else None
        if not force and mtime == self._mtime:
            return
        with self._lock:
            raw = json.loads(self.chunks_path.read_text(encoding="utf-8")) if mtime else []
            self.chunks = [Chunk(**c) for c in raw]
            self._mtime = mtime
            self._bm25 = BM25([self._search_text(c) for c in self.chunks]) if self.chunks else None
            self._rebuild_vectors()

    def _save(self) -> None:
        tmp = self.chunks_path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.chunks_path)
        self._mtime = self.chunks_path.stat().st_mtime
        self._bm25 = BM25([self._search_text(c) for c in self.chunks]) if self.chunks else None

    @staticmethod
    def _search_text(c: Chunk) -> str:
        return f"{c.source} {c.section} {c.text}"

    def _load_vector_cache(self) -> Dict[str, List[float]]:
        if self._vectors_path.exists():
            return json.loads(self._vectors_path.read_text(encoding="utf-8"))
        return {}

    def _rebuild_vectors(self) -> None:
        cache = self._load_vector_cache()
        missing = [c for c in self.chunks if c.id not in cache]
        if missing:
            for c, v in zip(missing, self.embedder.embed([self._search_text(c) for c in missing])):
                cache[c.id] = v
        live = {c.id for c in self.chunks}
        cache = {k: v for k, v in cache.items() if k in live}
        if missing or len(cache) != len(live):
            self._vectors_path.write_text(json.dumps(cache), encoding="utf-8")
        if self.qdrant.collection_exists(self.collection):
            self.qdrant.delete_collection(self.collection)
        dim = len(next(iter(cache.values()))) if cache else (self.embedder.dim or 1)
        self.qdrant.create_collection(self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        self._upsert([(c, cache[c.id]) for c in self.chunks])

    def _upsert(self, pairs) -> None:
        points = [
            PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)), vector=v, payload={"chunk_id": c.id, "doc_id": c.doc_id})
            for c, v in pairs
        ]
        for i in range(0, len(points), 256):
            self.qdrant.upsert(self.collection, points=points[i : i + 256])

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def add_document(self, data: bytes, filename: str, url: str = "", seed: bool = False) -> dict:
        """Load, chunk, embed and index one file. Re-uploading the same file is a no-op."""
        self._reload()
        doc_id = hashlib.sha1(data).hexdigest()[:12]
        with self._lock:
            existing = [c for c in self.chunks if c.doc_id == doc_id]
            if existing:
                return self._doc_summary(doc_id, existing, duplicate=True)
            pages = load_bytes(data, filename)
            title = Path(filename).stem.replace("_", " ").replace("-", " ").title()
            if filename.lower().endswith(".md"):
                meta, body = _front_matter(pages[0].text)
                pages[0].text, title, url = body, meta.get("title", title), url or meta.get("url", "")
            new = chunk_pages(pages, doc_id, title, CHUNK_SIZE, CHUNK_OVERLAP, url=url)
            for c in new:
                c.metadata = {"filename": filename, "seed": seed}
            vectors = self.embedder.embed([self._search_text(c) for c in new])
            cache = self._load_vector_cache()
            cache.update({c.id: v for c, v in zip(new, vectors)})
            self._vectors_path.write_text(json.dumps(cache), encoding="utf-8")
            self.chunks += new
            self._upsert(list(zip(new, vectors)))
            self._save()
            return self._doc_summary(doc_id, new)

    def add_directory(self, folder: Path = SEED_DOCS_DIR, seed: bool = True) -> List[dict]:
        results = []
        for path in sorted(Path(folder).glob("*")):
            if path.suffix.lower() in (".md", ".txt", ".pdf"):
                results.append(self.add_document(path.read_bytes(), path.name, seed=seed))
        return results

    def ensure_seeded(self) -> None:
        """Index the bundled sample documents the first time the app runs."""
        self._reload()
        if not self.chunks and SEED_DOCS_DIR.exists():
            self.add_directory(SEED_DOCS_DIR, seed=True)

    def delete_document(self, doc_id: str) -> bool:
        self._reload()
        with self._lock:
            before = len(self.chunks)
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            if len(self.chunks) == before:
                return False
            self.qdrant.delete(
                self.collection,
                points_selector=Filter(must=[FieldCondition(key="doc_id", match=MatchAny(any=[doc_id]))]),
            )
            self._save()
            return True

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def search(self, query: str, k: int = TOP_K, mode: str = "hybrid", doc_ids: Optional[List[str]] = None) -> List[dict]:
        """mode: 'hybrid' (dense + BM25 fused with Reciprocal Rank Fusion), 'dense' or 'keyword'."""
        self._reload()
        if not self.chunks or not query.strip():
            return []
        by_id = {c.id: c for c in self.chunks}
        allowed = set(doc_ids) if doc_ids else None
        pool = max(k * 4, 20)

        dense: List[str] = []
        if mode in ("hybrid", "dense"):
            flt = Filter(must=[FieldCondition(key="doc_id", match=MatchAny(any=list(allowed)))]) if allowed else None
            hits = self.qdrant.query_points(
                self.collection, query=self.embedder.embed_query(query), limit=pool, query_filter=flt
            ).points
            dense = [h.payload["chunk_id"] for h in hits]
            dense_scores = {h.payload["chunk_id"]: h.score for h in hits}
        keyword: List[str] = []
        if mode in ("hybrid", "keyword") and self._bm25:
            keyword = [
                self.chunks[i].id
                for i, _ in self._bm25.search(query, pool * 2)
                if not allowed or self.chunks[i].doc_id in allowed
            ][:pool]

        fused: Dict[str, float] = {}
        for ranking in (dense, keyword):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

        results = []
        for cid, score in sorted(fused.items(), key=lambda x: -x[1])[:k]:
            c = by_id[cid]
            results.append(
                {
                    "chunk_id": cid,
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "section": c.section,
                    "page": c.page,
                    "url": c.url,
                    "text": c.text,
                    "score": round(score, 4),
                    "dense_rank": dense.index(cid) + 1 if cid in dense else None,
                    "keyword_rank": keyword.index(cid) + 1 if cid in keyword else None,
                    "similarity": round(dense_scores[cid], 3) if dense and cid in dense_scores else None,
                }
            )
        return results

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @staticmethod
    def _doc_summary(doc_id: str, chunks: List[Chunk], duplicate: bool = False) -> dict:
        first = chunks[0]
        return {
            "doc_id": doc_id,
            "source": first.source,
            "filename": first.metadata.get("filename", ""),
            "url": first.url,
            "chunks": len(chunks),
            "pages": max(c.page for c in chunks),
            "seed": bool(first.metadata.get("seed")),
            "duplicate": duplicate,
        }

    def documents(self) -> List[dict]:
        self._reload()
        groups: Dict[str, List[Chunk]] = {}
        for c in self.chunks:
            groups.setdefault(c.doc_id, []).append(c)
        return [self._doc_summary(d, cs) for d, cs in groups.items()]

    def stats(self) -> dict:
        self._reload()
        return {
            "documents": len({c.doc_id for c in self.chunks}),
            "chunks": len(self.chunks),
            "embedder": self.embedder.name,
            "vector_store": self.backend,
            "collection": self.collection,
        }


_kb_cache: Dict[str, KnowledgeBase] = {}
_kb_lock = threading.Lock()


def get_knowledge_base(embedder: Optional[Embedder] = None) -> KnowledgeBase:
    """One shared knowledge base per embedder (seeded with the sample documents)."""
    embedder = embedder or get_embedder("auto")
    with _kb_lock:
        if embedder.name not in _kb_cache:
            kb = KnowledgeBase(embedder)
            kb.ensure_seeded()
            _kb_cache[embedder.name] = kb
        return _kb_cache[embedder.name]
