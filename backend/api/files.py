import os

from flask import Blueprint, current_app, jsonify, request

from backend.config import load_settings
from backend.services.ingest_service import sha256_file
from backend.storage.sqlite_repo import SQLiteRepo
from backend.workers.tasks import ingest_file_job

files_bp = Blueprint("files", __name__)


def _repo() -> SQLiteRepo:
    return current_app.config["REPO"]


@files_bp.post("/files/upload")
def upload_file():
    settings = load_settings()
    repo = _repo()
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "file is required"}), 400

    filename = f.filename or "upload.bin"
    save_path = os.path.join(settings.uploads_dir, filename)
    f.save(save_path)
    digest = sha256_file(save_path)

    file_id = repo.create_file(
        original_name=filename,
        mime_type=f.mimetype or "application/octet-stream",
        size_bytes=os.path.getsize(save_path),
        sha256=digest,
    )

    from redis import Redis
    from rq import Queue

    redis_conn = Redis.from_url(settings.redis_url)
    q = Queue("ingest", connection=redis_conn)
    job = q.enqueue(ingest_file_job, file_id, save_path, filename, job_timeout=3600)
    repo.set_file_job(file_id, job.id)
    repo.upsert_job(job.id, file_id, status="queued", progress=0.0, message="Queued")

    return jsonify({"file_id": file_id, "job_id": job.id, "status": "queued"})


@files_bp.get("/files")
def list_files():
    return jsonify({"files": _repo().list_files()})


@files_bp.delete("/files/<file_id>")
def delete_file(file_id: str):
    settings = load_settings()
    repo = _repo()
    file_row = repo.get_file(file_id)
    if not file_row:
        return jsonify({"error": "not found"}), 404

    repo.delete_file_and_chunks(file_id)
    from backend.services.retrieval_service import RetrievalService

    RetrievalService(repo).rebuild_indexes()
    file_path = os.path.join(settings.uploads_dir, file_row["original_name"])
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass
    # Legacy uploads stored as {file_id}__{original_name}
    for fname in os.listdir(settings.uploads_dir):
        if fname.startswith(f"{file_id}__"):
            legacy = os.path.join(settings.uploads_dir, fname)
            if os.path.isfile(legacy):
                try:
                    os.remove(legacy)
                except OSError:
                    pass
    return jsonify({"ok": True, "file_id": file_id})


@files_bp.get("/jobs/<job_id>")
def get_job(job_id: str):
    job = _repo().get_job(job_id)
    if not job:
        return jsonify({"error": "not found"}), 404
    return jsonify(job)
