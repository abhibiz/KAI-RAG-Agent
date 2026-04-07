import os
import pickle
from typing import Any, Dict, List, Tuple

import numpy as np
try:
    import faiss
except Exception:  # pragma: no cover
    faiss = None


class FaissIndexStore:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.faiss_path = os.path.join(base_dir, "vectors.faiss")
        self.meta_path = os.path.join(base_dir, "vectors_meta.pkl")
        os.makedirs(base_dir, exist_ok=True)

    def rebuild(self, embeddings: List[List[float]], chunk_ids: List[str]):
        if not embeddings or faiss is None:
            self.clear()
            return
        mat = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(mat)
        dim = mat.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(mat)
        faiss.write_index(index, self.faiss_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump({"chunk_ids": chunk_ids, "dim": dim}, f)

    def clear(self):
        for path in (self.faiss_path, self.meta_path):
            if os.path.exists(path):
                os.remove(path)

    def search(self, query_embedding: List[float], top_k: int) -> List[Tuple[str, float]]:
        if faiss is None or not (os.path.exists(self.faiss_path) and os.path.exists(self.meta_path)):
            return []
        index = faiss.read_index(self.faiss_path)
        with open(self.meta_path, "rb") as f:
            meta = pickle.load(f)
        q = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(q)
        scores, indices = index.search(q, top_k)
        out: List[Tuple[str, float]] = []
        ids = meta["chunk_ids"]
        for pos, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(ids):
                continue
            out.append((ids[idx], float(scores[0][pos])))
        return out

