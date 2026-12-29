"""RAG policy retrieval module for TicketPilot (Week 3).

Chunks local `.txt` policy documents, embeds each chunk once using
`gemini-embedding-001`, caches vectors in a JSON file keyed by SHA-256
content hash, and retrieves top-k chunks via cosine similarity.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

logger = logging.getLogger("ticketpilot.rag")

POLICIES_DIR = Path(__file__).parent / "policies"
CACHE_PATH = Path(__file__).parent / "policy_embeddings_cache.json"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"

_CLIENT: genai.Client | None = None


def _get_client() -> genai.Client:
    """Lazily initialize and reuse a Gemini client for embeddings."""
    global _CLIENT
    if _CLIENT is None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Add it to .env before calling search_policy_docs."
            )
        _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def set_client(client: genai.Client | None) -> None:
    """Inject a Gemini client (used by triage.py and unit tests)."""
    global _CLIENT
    _CLIENT = client


def _hash_text(text: str) -> str:
    """Return a stable SHA-256 hash for a text chunk."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def chunk_text(
    text: str,
    max_words: int = 200,
    overlap_words: int = 30,
) -> list[str]:
    """Split a policy document into focused overlapping word chunks.

    Prefers splitting on blank lines (paragraph boundaries) so individual
    rules stay intact inside chunks.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = para.split()
        if current_parts and current_words + len(para_words) > max_words:
            chunk = "\n\n".join(current_parts)
            chunks.append(chunk)

            # Carry small overlap from the end of the previous chunk
            if overlap_words > 0:
                tail_words = chunk.split()[-overlap_words:]
                current_parts = [" ".join(tail_words)]
                current_words = len(tail_words)
            else:
                current_parts = []
                current_words = 0

        current_parts.append(para)
        current_words += len(para_words)

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def load_policy_chunks(
    policies_dir: Path = POLICIES_DIR,
    max_words: int = 200,
    overlap_words: int = 30,
) -> list[dict[str, str]]:
    """Read all `.txt` policy files and return chunk metadata dicts."""
    chunks: list[dict[str, str]] = []
    for file_path in sorted(policies_dir.glob("*.txt")):
        raw_text = file_path.read_text(encoding="utf-8")
        doc_chunks = chunk_text(raw_text, max_words=max_words, overlap_words=overlap_words)
        for idx, chunk_str in enumerate(doc_chunks, start=1):
            chunks.append(
                {
                    "chunk_id": f"{file_path.stem}#chunk-{idx}",
                    "source": file_path.name,
                    "hash": _hash_text(chunk_str),
                    "text": chunk_str,
                }
            )
    return chunks


def _load_cache(cache_path: Path = CACHE_PATH) -> dict[str, list[float]]:
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        logger.warning("Could not read embeddings cache at %s; rebuilding.", cache_path)
    return {}


def _save_cache(cache: dict[str, list[float]], cache_path: Path = CACHE_PATH) -> None:
    cache_path.write_text(json.dumps(cache), encoding="utf-8")


def _embed_texts(
    texts: list[str],
    client: genai.Client | None = None,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[list[float]]:
    """Embed one or more strings using the Gemini embeddings API."""
    if not texts:
        return []
    active_client = client or _get_client()
    response = active_client.models.embed_content(model=model, contents=texts)
    return [list(emb.values) for emb in response.embeddings]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_policy_index(
    policies_dir: Path = POLICIES_DIR,
    cache_path: Path = CACHE_PATH,
    client: genai.Client | None = None,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Ensure every policy chunk has a cached embedding vector.

    Returns (indexed_chunks, stats) where stats contains hits and misses.
    """
    chunks = load_policy_chunks(policies_dir=policies_dir)
    cache = _load_cache(cache_path=cache_path)

    missing_chunks = [c for c in chunks if c["hash"] not in cache]
    hits = len(chunks) - len(missing_chunks)
    misses = len(missing_chunks)

    if missing_chunks:
        logger.info(
            "Embedding %d new/changed policy chunk(s) (%d cache hit(s))...",
            misses,
            hits,
        )
        new_vectors = _embed_texts(
            [c["text"] for c in missing_chunks],
            client=client,
            model=model,
        )
        for chunk, vec in zip(missing_chunks, new_vectors):
            cache[chunk["hash"]] = vec
        _save_cache(cache, cache_path=cache_path)
    else:
        logger.info("RAG cache hit: all %d policy chunk(s) loaded from %s", hits, cache_path.name)

    indexed = [
        {**chunk, "embedding": cache[chunk["hash"]]}
        for chunk in chunks
    ]
    return indexed, {"total_chunks": len(chunks), "cache_hits": hits, "cache_misses": misses}


def search_policy_docs(
    query: str,
    top_k: int = 3,
    min_score: float = 0.0,
    policies_dir: Path = POLICIES_DIR,
    cache_path: Path = CACHE_PATH,
    client: genai.Client | None = None,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Retrieve the top-k most relevant policy chunks for a query using cosine similarity."""
    clean_query = query.strip()
    if not clean_query:
        return {"query": query, "results": [], "cache_stats": {}}

    k = max(1, min(int(top_k), 5))
    indexed_chunks, stats = build_policy_index(
        policies_dir=policies_dir,
        cache_path=cache_path,
        client=client,
        model=model,
    )
    query_vec = _embed_texts([clean_query], client=client, model=model)[0]

    scored: list[dict[str, Any]] = []
    for chunk in indexed_chunks:
        score = cosine_similarity(query_vec, chunk["embedding"])
        if score >= min_score:
            scored.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "score": round(score, 4),
                    "text": chunk["text"],
                }
            )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return {
        "query": clean_query,
        "top_k": k,
        "cache_stats": stats,
        "results": scored[:k],
    }


def main() -> None:
    """Quick CLI utility to build/check the cache or test retrieval."""
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="TicketPilot Week 3 RAG index & search utility.")
    parser.add_argument("--query", type=str, default=None, help="Search query to test retrieval.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to return.")
    args = parser.parse_args()

    indexed, stats = build_policy_index()
    print(
        f"Indexed {stats['total_chunks']} chunks from {POLICIES_DIR.name}/ "
        f"(cache hits: {stats['cache_hits']}, misses: {stats['cache_misses']})"
    )
    if args.query:
        res = search_policy_docs(args.query, top_k=args.top_k)
        print(f"\nQuery: {res['query']} (top_k={res['top_k']})")
        for item in res["results"]:
            print(f"  - [{item['chunk_id']}] score={item['score']} ({item['source']})")
            preview = item["text"].replace("\n", " ")[:180]
            print(f"    {preview}...")


if __name__ == "__main__":
    main()
