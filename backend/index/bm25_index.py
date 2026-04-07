import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
try:
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover
    BM25Okapi = None


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


class BM25IndexStore:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.path = os.path.join(base_dir, "bm25.pkl")
        os.makedirs(base_dir, exist_ok=True)

    def rebuild(self, chunk_texts: List[str], chunk_ids: List[str]):
        if not chunk_texts or BM25Okapi is None:
            self.clear()
            return
        corpus = [_tokenize(t) for t in chunk_texts]
        model = BM25Okapi(corpus)
        with open(self.path, "wb") as f:
            pickle.dump({"model": model, "chunk_ids": chunk_ids}, f)

    def clear(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    def search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        if not os.path.exists(self.path) or BM25Okapi is None:
            return []
        with open(self.path, "rb") as f:
            data = pickle.load(f)
        bm25: BM25Okapi = data["model"]
        chunk_ids: List[str] = data["chunk_ids"]
        scores = bm25.get_scores(_tokenize(query))
        if len(scores) == 0:
            return []
        top_indices = np.argsort(scores)[::-1][:top_k]
        results: List[Tuple[str, float]] = []
        for idx in top_indices:
            results.append((chunk_ids[int(idx)], float(scores[int(idx)])))
        return results

