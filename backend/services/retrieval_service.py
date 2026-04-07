import time
from typing import Any, Dict, List

from backend.config import load_settings
from backend.index.bm25_index import BM25IndexStore
from backend.index.faiss_index import FaissIndexStore
from backend.services.embedding_service import EmbeddingService
from backend.storage.sqlite_repo import SQLiteRepo


def _rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


class RetrievalService:
    def __init__(self, repo: SQLiteRepo):
        self.repo = repo
        settings = load_settings()
        self.bm25 = BM25IndexStore(settings.indexes_dir)
        self.faiss = FaissIndexStore(settings.indexes_dir)
        self.embedder = EmbeddingService()
        self.settings = settings

    def rebuild_indexes(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        chunks = self.repo.fetch_all_chunks()
        texts = [c["text"] for c in chunks]
        ids = [c["chunk_id"] for c in chunks]

        self.bm25.rebuild(texts, ids)
        embeddings = self.embedder.embed_texts(texts) if texts else []
        self.faiss.rebuild(embeddings, ids)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        dim = len(embeddings[0]) if embeddings else 0
        self.repo.write_index_metadata(self.settings.embedding_model, dim, elapsed_ms, len(chunks))
        return {"doc_count": len(chunks), "dim": dim, "elapsed_ms": elapsed_ms}

    def search(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        # Avoid loading all chunks on each query; fetch only candidate ids.
        if not self.repo.has_chunks():
            return []

        query_vec = self.embedder.embed_texts([query])[0]
        dense = self.faiss.search(query_vec, top_k=60)
        sparse = self.bm25.search(query, top_k=60)

        rrf: Dict[str, float] = {}
        dense_scores: Dict[str, float] = {}
        sparse_scores: Dict[str, float] = {}

        for i, (cid, score) in enumerate(dense, start=1):
            dense_scores[cid] = score
            rrf[cid] = rrf.get(cid, 0.0) + _rrf_score(i)
        for i, (cid, score) in enumerate(sparse, start=1):
            sparse_scores[cid] = score
            rrf[cid] = rrf.get(cid, 0.0) + _rrf_score(i)

        candidates = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:30]
        # Lightweight reranker: combine RRF + dense + sparse normalized scores.
        max_dense = max([v for _, v in dense] or [1.0])
        max_sparse = max([v for _, v in sparse] or [1.0])
        rescored = []
        for cid, score in candidates:
            d = dense_scores.get(cid, 0.0) / max_dense if max_dense else 0.0
            s = sparse_scores.get(cid, 0.0) / max_sparse if max_sparse else 0.0
            final = 0.5 * score + 0.3 * d + 0.2 * s
            rescored.append((cid, final))
        rescored.sort(key=lambda x: x[1], reverse=True)

        selected_ids = [cid for cid, _ in rescored[:top_k]]
        rows = self.repo.fetch_chunks_by_ids(selected_ids)
        chunk_map = {r["chunk_id"]: r for r in rows}

        result: List[Dict[str, Any]] = []
        for cid, score in rescored[:top_k]:
            if cid not in chunk_map:
                continue
            item = dict(chunk_map[cid])
            item["score"] = score
            result.append(item)
        return result

