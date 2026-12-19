"""Small, dependency-free Okapi BM25 for the keyword half of hybrid search."""

import math
import re
from collections import Counter
from typing import List, Tuple

_STOPWORDS = set(
    "a an and are as at be by for from has have how i in is it of on or that the this to was what when "
    "which who why with you your can do does my me should".split()
)


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


class BM25:
    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int) -> List[Tuple[int, float]]:
        terms = tokenize(query)
        scores = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = 1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1)
                    score += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
            if score > 0:
                scores.append((i, score))
        return sorted(scores, key=lambda x: -x[1])[:k]
