
"""
Local BGE-M3 embeddings + cosine similarity.

Uses sentence-transformers instead of the CRC Multivac API.
"""

import math
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-m3"
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# CPU for initial testing. We can switch to GPU later.
model = SentenceTransformer(
    EMBED_MODEL,
    device=device
)

_cache: dict[str, list[float]] = {}


def embed(text: str, kind: str = "document"):
    """
    Return an embedding vector for text, or None for empty input.
    kind can be "query" or "document".
    """
    text = (text or "").strip()

    if not text:
        return None

    if kind not in ("query", "document"):
        raise ValueError("kind must be 'query' or 'document'")

    # Include kind in cache key in case query/document handling changes.
    cache_key = (kind, text)

    if cache_key in _cache:
        return _cache[cache_key]

    vec = model.encode(
        text,
        normalize_embeddings=True
    )

    result = vec.tolist()
    _cache[cache_key] = result

    return result


def cosine(a, b) -> float:
    """Cosine similarity between two vectors."""
    if not a or not b:
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))

    if na == 0.0 or nb == 0.0:
        return 0.0

    return dot / (na * nb)


def embeddings_available() -> bool:
    """Check whether the local embedding model works."""
    try:
        return embed("healthcheck", kind="query") is not None
    except Exception as e:
        print(f"[embeddings] unavailable: {e}")
        return False
