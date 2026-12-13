"""Persistent cosine policy index and keyword, hybrid, and reranked search."""

from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re

import chromadb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
COLLECTION = "support_policies"
STORE = Path("chroma_store")


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def recursive_chunks(text, limit=300, separators=("\n\n", "\n", ". ", " ")):
    """Keep short passages intact and recursively divide oversized passages."""
    if len(text) <= limit:
        return [text]
    if not separators:
        return [text[i:i + limit] for i in range(0, len(text), limit)]
    separator, *remaining = separators
    parts = re.split(f"(?<={re.escape(separator)})", text)
    chunks, current = [], ""
    for part in parts:
        if current and len(current) + len(part) > limit:
            chunks.append(current)
            current = ""
        if len(part) > limit:
            chunks.extend(recursive_chunks(part, limit, remaining))
        else:
            current += part
    return chunks + ([current] if current else [])


def policy_documents():
    rows = json.loads(Path("data/help_center.json").read_text(encoding="utf-8"))
    raw = {row["doc_id"]: row["text"] for row in rows}
    indexed = {key: f"{key}: {text}" for key, text in raw.items()}
    assert len(rows) == len(raw) == 18
    assert all(recursive_chunks(text) == [text] for text in (*raw.values(), *indexed.values()))
    return indexed, max(map(len, raw.values())), max(map(len, indexed.values()))


class Embedder:
    def __init__(self, backend, documents):
        self.backend = backend
        if backend == "tfidf":
            self.model = TfidfVectorizer(tokenizer=tokens, token_pattern=None).fit(list(documents))
            self.dimension = len(self.model.vocabulary_)
        elif backend == EMBED_MODEL:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(os.environ.get("PARTD_EMBED_MODEL", EMBED_MODEL), device="cpu",
                                             revision=EMBED_REVISION, model_kwargs={"use_safetensors": True})
            self.dimension = 384
            assert self.model.get_sentence_embedding_dimension() == self.dimension
        else:
            raise ValueError(f"Unsupported embedding backend: {backend}")

    def encode(self, texts):
        if self.backend == "tfidf":
            matrix = self.model.transform(texts).toarray()
        else:
            matrix = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        assert matrix.shape == (len(texts), self.dimension)
        norms = np.linalg.norm(matrix, axis=1)
        if self.backend == "tfidf":
            norms = norms[norms != 0]
        np.testing.assert_allclose(norms, 1, atol=1e-6, rtol=0)
        return matrix


def build_index(backend=EMBED_MODEL):
    documents, raw_max, indexed_max = policy_documents()
    embedder = Embedder(backend, documents.values())
    vectors = embedder.encode(list(documents.values()))
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6, rtol=0)
    client = chromadb.PersistentClient(path=str(STORE))
    if any(collection.name == COLLECTION for collection in client.list_collections()):
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION, embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
        metadata={"backend": backend, "dimension": embedder.dimension},
    )
    collection.add(
        ids=list(documents), documents=list(documents.values()), embeddings=vectors.tolist(),
        metadatas=[{"category": doc_id.split("-")[1]} for doc_id in documents],
    )
    assert collection.count() == len(documents)
    return collection.count(), raw_max, indexed_max, embedder.dimension


class PolicySearch:
    def __init__(self):
        client = chromadb.PersistentClient(path=str(STORE))
        self.collection = client.get_collection(COLLECTION, embedding_function=None)
        rows = self.collection.get(include=["documents", "embeddings", "metadatas"])
        self.documents = dict(zip(rows["ids"], rows["documents"]))
        expected, self.raw_max, self.indexed_max = policy_documents()
        assert self.documents == expected
        assert all(meta == {"category": key.split("-")[1]} for key, meta in zip(rows["ids"], rows["metadatas"]))
        self.embedder = Embedder(self.collection.metadata["backend"], self.documents.values())
        assert rows["embeddings"].shape == (len(expected), self.embedder.dimension)
        np.testing.assert_allclose(np.linalg.norm(rows["embeddings"], axis=1), 1, atol=1e-6, rtol=0)
        self.terms = {key: Counter(tokens(text)) for key, text in self.documents.items()}
        self.average_length = sum(sum(counts.values()) for counts in self.terms.values()) / len(self.terms)
        self.document_frequency = Counter(term for counts in self.terms.values() for term in counts)

    def dense(self, query, category=None):
        vector = self.embedder.encode([query])[0]
        if not vector.any():
            return []
        options = {"where": {"category": category}} if category is not None else {}
        result = self.collection.query(query_embeddings=[vector.tolist()], n_results=10, **options)
        return sorted(zip(result["ids"][0], (1 - value for value in result["distances"][0])),
                      key=lambda pair: (-pair[1], pair[0]))

    def bm25(self, query):
        scores = []
        for key, counts in self.terms.items():
            length_factor = 1.5 * (0.25 + 0.75 * sum(counts.values()) / self.average_length)
            score = 0.0
            for term in sorted(set(tokens(query))):
                tf = counts[term]
                df = self.document_frequency[term]
                idf = math.log1p((len(self.terms) - df + 0.5) / (df + 0.5))
                score += idf * 2.5 * tf / (tf + length_factor)
            if score > 0:
                scores.append((key, score))
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:10]

    @staticmethod
    def hybrid(dense, keyword):
        scores = defaultdict(float)
        for ranking in (dense, keyword):
            for rank, (key, _) in enumerate(ranking[:10], 1):
                scores[key] += 1 / (60 + rank)
        return sorted(scores, key=lambda key: (-scores[key], key))[:10]

    def rerank(self, query, hybrid, model):
        if model is None:
            return hybrid
        scores = model.predict([(query, self.documents[key]) for key in hybrid], show_progress_bar=False)
        return sorted(hybrid, key=dict(zip(hybrid, -scores)).__getitem__)
