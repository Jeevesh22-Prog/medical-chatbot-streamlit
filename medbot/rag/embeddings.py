"""Embedding back-ends.

* LocalEmbedder   - BAAI/bge-small-en-v1.5 through fastembed (free, CPU, no API key)
* ApiEmbedder     - Gemini / OpenAI embeddings through the OpenAI-compatible API
* HashingEmbedder - deterministic offline fallback (used in tests and CI)

`get_embedder()` picks the best one available and never raises, so the app keeps working
even when a model cannot be downloaded.
"""

import hashlib
import logging
import math
import os
import re
from typing import List, Optional

from ..config import LOCAL_EMBEDDING_MODEL

log = logging.getLogger(__name__)


class Embedder:
    name = "base"
    dim = 0

    def embed(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> List[float]:
        return self.embed([text])[0]


class HashingEmbedder(Embedder):
    """Feature-hashed word + character-trigram vectors. No model, no network."""

    def __init__(self, dim: int = 512):
        self.dim, self.name = dim, f"hashing-{dim}"

    def _vector(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        words = re.findall(r"[a-z0-9]+", text.lower())
        grams = words + [w[i : i + 3] for w in words for i in range(max(len(w) - 2, 1))]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._vector(t) for t in texts]


class LocalEmbedder(Embedder):
    def __init__(self, model_name: str = LOCAL_EMBEDDING_MODEL):
        from fastembed import TextEmbedding  # optional dependency

        self.model = TextEmbedding(model_name)
        self.name = f"local-{model_name.split('/')[-1]}"
        self.dim = len(next(iter(self.model.embed(["dimension probe"]))))

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [list(map(float, v)) for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        return list(map(float, next(iter(self.model.query_embed(text)))))


class ApiEmbedder(Embedder):
    def __init__(self, client, model: str):
        self.client, self.model = client, model
        self.name = f"api-{model}"
        self.dim = len(self.embed(["dimension probe"])[0])

    def embed(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), 64):  # batch to stay under request limits
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + 64])
            out += [d.embedding for d in resp.data]
        return out


_cache: dict = {}


def get_embedder(kind: str = "auto", client=None, api_model: Optional[str] = None) -> Embedder:
    """kind: 'auto' | 'local' | 'api' | 'hashing'. Falls back to hashing on any failure.

    'auto' honours the MEDBOT_EMBEDDER env var (e.g. 'hashing' in CI), else tries the local model.
    """
    if kind == "auto":
        kind = os.getenv("MEDBOT_EMBEDDER", "local")
    key = (kind, api_model, id(client) if kind == "api" else None)
    if key in _cache:
        return _cache[key]
    embedder: Embedder
    try:
        if kind == "api" and client is not None and api_model:
            embedder = ApiEmbedder(client, api_model)
        elif kind in ("auto", "local"):
            embedder = LocalEmbedder()
        else:
            embedder = HashingEmbedder()
    except Exception as exc:  # missing package, no internet for first download, bad key...
        log.warning("Embedder '%s' unavailable (%s); using offline hashing embedder.", kind, exc)
        embedder = HashingEmbedder()
    _cache[key] = embedder
    return embedder
