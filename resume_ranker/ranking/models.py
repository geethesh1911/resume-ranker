"""The two local scoring models and keyword search."""

from __future__ import annotations

import re
import threading

import numpy as np

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
VECTOR_SIZE = 384
BATCH = 2048

_lock = threading.Lock()  # one GPU, several browser sessions
_loaded: dict = {}

_STOP_WORDS = set(
    "a an and or the of in to for with on at by from as is are be using use other etc any all such like e.g experience "
    "knowledge skills skill ability strong good working plus our your you we will this that including related".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\.?[a-z0-9][a-z0-9+#./&-]*", text.lower())
    return [w.rstrip(".-/") for w in words if w not in _STOP_WORDS]


def _model(name: str):
    with _lock:
        if name not in _loaded:
            import torch
            from sentence_transformers import CrossEncoder, SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if name == EMBED_MODEL:
                _loaded[name] = SentenceTransformer(name, device=device)
            else:
                _loaded[name] = CrossEncoder(name, device=device, max_length=384)
        return _loaded[name]


def embed(texts: list[str], query: bool = False, progress=None) -> np.ndarray:
    result = np.zeros((len(texts), VECTOR_SIZE), np.float32)
    if not texts:
        return result
    model, prefix = _model(EMBED_MODEL), QUERY_PREFIX if query else ""
    order = np.argsort([-len(t) for t in texts], kind="stable")  # similar lengths together: less padding
    for start in range(0, len(texts), BATCH):
        part = order[start : start + BATCH]
        with _lock:
            result[part] = model.encode(
                [prefix + texts[i] for i in part], batch_size=64, normalize_embeddings=True, show_progress_bar=False
            )
        if progress:
            progress(min(start + BATCH, len(texts)), len(texts))
    return result


def rerank(pairs: list[tuple[str, str]]) -> np.ndarray:
    """How well each (requirement, passage) pair matches, from 0 to 1."""
    if not pairs:
        return np.zeros(0)
    model = _model(RERANK_MODEL)
    import torch

    with _lock:
        scores = model.predict(pairs, batch_size=64, show_progress_bar=False, activation_fn=torch.nn.Sigmoid())
    return np.asarray(scores)


class BM25:
    """Standard keyword search."""

    def __init__(self, texts: list[str], k1: float = 1.4, b: float = 0.75):
        from scipy.sparse import csc_matrix
        from sklearn.feature_extraction.text import CountVectorizer

        self.words = CountVectorizer(analyzer=tokenize)
        counts = self.words.fit_transform(texts).tocoo()
        length = np.asarray([len(tokenize(t)) for t in texts], np.float32)
        found_in = np.bincount(counts.col, minlength=counts.shape[1])
        rarity = np.log(1 + (len(texts) - found_in + 0.5) / (found_in + 0.5))
        norm = k1 * (1 - b + b * length / max(length.mean(), 1))
        data = rarity[counts.col] * counts.data * (k1 + 1) / (counts.data + norm[counts.row])
        self.matrix = csc_matrix((data, (counts.row, counts.col)), shape=counts.shape)

    def scores(self, query: str) -> np.ndarray:
        columns = [self.words.vocabulary_[t] for t in set(tokenize(query)) if t in self.words.vocabulary_]
        return np.asarray(self.matrix[:, columns].sum(axis=1)).ravel() if columns else np.zeros(self.matrix.shape[0])
