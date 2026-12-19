"""Retrieval-augmented generation: loaders, chunking, embeddings, Qdrant + BM25 hybrid search."""

from .knowledge_base import KnowledgeBase, get_knowledge_base

__all__ = ["KnowledgeBase", "get_knowledge_base"]
