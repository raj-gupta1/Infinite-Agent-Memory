"""Hybrid retrieval: BM25 + vectors fused with RRF, rendered as citable evidence."""

from .evidence import Evidence, format_evidence, turn_date
from .fusion import RRF_K, rrf
from .retriever import MODES, Retriever

__all__ = ["Evidence", "MODES", "RRF_K", "Retriever", "format_evidence", "rrf", "turn_date"]
