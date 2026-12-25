"""Hybrid retrieval over the local Nutlin-3a literature corpus.

Combines dense Gemini embeddings with TF-IDF lexical scoring. Document vectors are
embedded once and cached in data/embeddings.npz, so a demo only spends one API call
per question. Without an API key the module degrades to TF-IDF alone and stays fully
offline.
"""

import hashlib
import json
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CORPUS_PATH = DATA / "corpus.json"
CURATED_PATH = DATA / "literature.json"
CACHE_PATH = DATA / "embeddings.npz"

GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"
OPENAI_EMBED_URL = "https://api.openai.com/v1/embeddings"
DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_OPENAI_EMBED_MODEL = "text-embedding-3-small"
EMBED_DIMENSIONS = 768
BATCH_SIZE = 32

DENSE_WEIGHT = 0.65
MIN_SCORE = 0.08
_LOCK = threading.Lock()


def load_corpus():
    path = CORPUS_PATH if CORPUS_PATH.exists() else CURATED_PATH
    entries = json.loads(path.read_text(encoding="utf-8"))
    for entry in entries:
        entry.setdefault("topic", "curated")
        entry.setdefault("source", "curated")
        entry.setdefault("pinned", True)
        entry.setdefault("keywords", "")
    return entries


def passage(entry):
    return " ".join(filter(None, (entry.get("title"), entry.get("keywords"), entry.get("summary"))))


def fingerprint(entries):
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(entry["id"].encode())
        digest.update(passage(entry).encode())
    return digest.hexdigest()


def embedding_settings(kind="document"):
    """Return (url, model, key) for the configured embedding provider, or None."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        model = os.environ.get("GEMINI_EMBED_MODEL", "").strip() or DEFAULT_GEMINI_EMBED_MODEL
        return GEMINI_EMBED_URL, model, gemini_key
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        model = os.environ.get("OPENAI_EMBED_MODEL", "").strip() or DEFAULT_OPENAI_EMBED_MODEL
        return OPENAI_EMBED_URL, model, openai_key
    return None


def embed_texts(texts, *, settings=None, timeout=60):
    """Embed a list of texts. Raises OSError / ValueError when the API is unusable."""
    import json as _json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    settings = settings or embedding_settings()
    if settings is None:
        raise ValueError("No embedding provider is configured.")
    url, model, key = settings
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def call(payload):
        request = Request(url, data=_json.dumps(payload).encode(), headers=headers)
        with urlopen(request, timeout=timeout) as response:
            return _json.load(response)

    # Providers disagree on whether "dimensions" and a "models/" prefix are accepted,
    # so fall back through the variants rather than failing the whole index build.
    variants = [
        {"model": model, "dimensions": EMBED_DIMENSIONS},
        {"model": model},
        {"model": f"models/{model}"},
    ]
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        chunk = texts[start:start + BATCH_SIZE]
        body = None
        for position, variant in enumerate(variants):
            try:
                body = call({**variant, "input": chunk})
            except HTTPError as error:
                if error.code in (400, 404) and position < len(variants) - 1:
                    continue
                raise
            variants = [variant]  # the working shape; reuse it for later batches
            break
        rows = sorted(body["data"], key=lambda item: item.get("index", 0))
        vectors.extend(row["embedding"] for row in rows)
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


class Index:
    """Lexical index, plus dense vectors when a cached or fresh embedding set exists."""

    def __init__(self):
        self.entries = load_corpus()
        self.fingerprint = fingerprint(self.entries)
        passages = [passage(entry) for entry in self.entries]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        self.lexical = self.vectorizer.fit_transform(passages)
        self.dense = self._load_cache()

    def _load_cache(self):
        if not CACHE_PATH.exists():
            return None
        try:
            with np.load(CACHE_PATH, allow_pickle=False) as cache:
                if str(cache["fingerprint"]) != self.fingerprint:
                    return None
                matrix = cache["vectors"].astype(np.float32)
        except (OSError, ValueError, KeyError):
            return None
        return matrix if matrix.shape[0] == len(self.entries) else None

    def build_dense(self, *, force=False):
        """Embed every passage and cache it. Returns the number of vectors stored."""
        if self.dense is not None and not force:
            return self.dense.shape[0]
        matrix = embed_texts([passage(entry) for entry in self.entries])
        np.savez_compressed(
            CACHE_PATH, vectors=matrix, fingerprint=np.array(self.fingerprint),
            ids=np.array([entry["id"] for entry in self.entries]),
        )
        self.dense = matrix
        return matrix.shape[0]

    @property
    def dense_ready(self):
        return self.dense is not None

    def stats(self):
        topics = {}
        for entry in self.entries:
            topics[entry.get("topic", "curated")] = topics.get(entry.get("topic", "curated"), 0) + 1
        return {
            "papers": len(self.entries),
            "curated": sum(1 for entry in self.entries if entry.get("pinned")),
            "topics": topics,
            "dense": self.dense_ready,
            "retrieval": "hybrid" if self.dense_ready else "lexical",
        }

    def _lexical_scores(self, question):
        return (self.lexical @ self.vectorizer.transform([question]).T).toarray().ravel()

    def _dense_scores(self, question):
        if self.dense is None:
            return None
        try:
            vector = _query_vector(question, self.fingerprint)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return self.dense @ vector

    def search(self, question, *, limit=4, topic=None):
        question = (question or "").strip()
        if not question:
            return []
        lexical = self._lexical_scores(question)
        dense = self._dense_scores(question)
        if dense is None:
            combined, mode = lexical, "lexical"
        else:
            combined = DENSE_WEIGHT * _scale(dense) + (1 - DENSE_WEIGHT) * _scale(lexical)
            mode = "hybrid"
        allowed = [
            i for i, entry in enumerate(self.entries)
            if topic in (None, "all") or entry.get("topic") == topic
        ]
        ranked = sorted(allowed, key=lambda i: -combined[i])
        results = []
        for i in ranked[:limit]:
            if combined[i] < MIN_SCORE:
                break
            entry = dict(self.entries[i])
            entry["score"] = round(float(combined[i]), 4)
            entry["lexical_score"] = round(float(lexical[i]), 4)
            entry["dense_score"] = round(float(dense[i]), 4) if dense is not None else None
            entry["retrieval"] = mode
            results.append(entry)
        return results


def _scale(scores):
    low, high = float(scores.min()), float(scores.max())
    return (scores - low) / (high - low) if high - low > 1e-9 else np.zeros_like(scores)


@lru_cache(maxsize=256)
def _query_vector(question, _fingerprint):
    return embed_texts([question], timeout=20)[0]


_INDEX = None


def index():
    global _INDEX
    with _LOCK:
        if _INDEX is None:
            _INDEX = Index()
        return _INDEX


def reload_index():
    global _INDEX
    with _LOCK:
        _INDEX = None
    _query_vector.cache_clear()
    return index()


def retrieve(question, *, limit=4, topic=None):
    return index().search(question, limit=limit, topic=topic)


def live_search(question, *, limit=4):
    """Query PubMed directly for papers outside the cached corpus.

    Returns (results, notice). Network failures surface as a notice rather than an
    exception so the caller can fall back to the local corpus.
    """
    import build_corpus

    question = (question or "").strip()
    if not question:
        return [], "Type a question before searching PubMed."
    known = {entry["id"] for entry in index().entries}
    try:
        pmids = build_corpus.search(question, limit + 6)
        records = build_corpus.fetch([pmid for pmid in pmids if f"PMID:{pmid}" not in known][:limit])
    except (OSError, ValueError, KeyError) as error:
        return [], f"PubMed could not be reached ({type(error).__name__}). Showing the local corpus instead."
    if not records:
        return [], "PubMed returned no new papers for that question. Showing the local corpus instead."
    for record in records:
        record["topic"] = "live PubMed"
        record["pinned"] = False
        record["retrieval"] = "live"
        record["score"] = None
    return records[:limit], ""


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="embed the corpus and cache it")
    parser.add_argument("--force", action="store_true", help="re-embed even if a cache exists")
    parser.add_argument("--query", help="run one search and print the ranking")
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    store = index()
    print(json.dumps(store.stats(), indent=2))
    if args.build:
        if embedding_settings() is None:
            raise SystemExit("Set GEMINI_API_KEY (or OPENAI_API_KEY) before building the dense index.")
        print(f"Embedding {len(store.entries)} passages…", flush=True)
        count = store.build_dense(force=args.force)
        print(f"Cached {count} vectors in {CACHE_PATH.name}.")
    if args.query:
        for hit in store.search(args.query, limit=args.limit):
            print(f"\n{hit['score']:.3f}  [{hit['retrieval']}]  {hit['id']}  ({hit.get('topic')})")
            print(f"  {hit['title']}")
            print(f"  {hit['reference']}")


if __name__ == "__main__":
    main()
