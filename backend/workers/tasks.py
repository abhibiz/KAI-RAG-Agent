import time
from typing import List

from dotenv import load_dotenv

from backend.config import load_settings
from backend.observability import span
from backend.services.ingest_service import dataframe_to_chunks, safe_excel_loader
from backend.services.retrieval_service import RetrievalService
from backend.storage.sqlite_repo import SQLiteRepo


def ingest_file_job(file_id: str, path: str, original_name: str):
    load_dotenv()
    settings = load_settings()
    repo = SQLiteRepo(settings.sqlite_path)
    repo.init_schema()
    try:
        from rq import get_current_job

        job = get_current_job()
    except Exception:
        job = None
    job_id = job.id if job else f"manual-{int(time.time())}"
    repo.upsert_job(job_id, file_id, status="started", progress=0.05, message="Loading file")
    repo.set_file_status(file_id, "processing")

    with span("ingest_file", {"file_id": file_id, "name": original_name}):
        all_dfs, errors = safe_excel_loader(path, original_name)
        if "Error" in all_dfs:
            err = "; ".join(errors)[:800] if errors else "Failed to parse file"
            repo.set_file_status(file_id, "failed", error_message=err)
            repo.upsert_job(job_id, file_id, status="failed", progress=1.0, message=err)
            return {"ok": False, "error": err}

        chunks: List[dict] = []
        total = len(all_dfs)
        for i, (sheet, df) in enumerate(all_dfs.items(), start=1):
            chunks.extend(dataframe_to_chunks(df, file_id=file_id, file_name=original_name, sheet_name=sheet))
            repo.upsert_job(
                job_id,
                file_id,
                status="processing",
                progress=0.1 + (0.5 * i / max(1, total)),
                message=f"Processed sheet {i}/{total}",
            )

        repo.replace_chunks_for_file(file_id, chunks)
        repo.upsert_job(job_id, file_id, status="processing", progress=0.75, message="Rebuilding indexes")
        metrics = RetrievalService(repo).rebuild_indexes()

        repo.set_file_status(file_id, "ready")
        repo.upsert_job(job_id, file_id, status="finished", progress=1.0, message=f"Indexed {metrics['doc_count']} chunks")
        return {"ok": True, "chunks": metrics["doc_count"]}
