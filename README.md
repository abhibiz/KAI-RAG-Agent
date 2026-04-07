# KAI RAG Agent

A production-oriented RAG workspace: **Flask API**, a **browser UI** (HTML/CSS/JavaScript), **async ingestion** via Redis and RQ workers, and **hybrid retrieval** (BM25 + FAISS with RRF-style fusion) over Excel/CSV-style uploads. Chat supports **streaming responses**, **source citations**, **session persistence** in SQLite, and **history restore** after page reload.

## What’s in this repository

| Area | Role |
|------|------|
| `backend/` | Flask app factory, REST API (`api/`), SQLite repo, ingestion, embeddings, BM25/FAISS indexes, LLM service, RQ worker entrypoint |
| `frontend/` | Templates and static assets for the chat workspace |
| `run_flask.py` | Gunicorn WSGI entry (`run_flask:app`) for Docker; local dev runs the Flask dev server |
| `docker-compose.yml` | `web`, `worker`, and `redis` with a shared data volume |
| `scripts/` | Optional utilities (e.g. benchmark smoke script) |

Data layout (configurable via env):

- **Uploads** — raw files  
- **SQLite** — file metadata, chunk text, jobs, chat sessions/messages/summaries  
- **Indexes** — BM25 and FAISS artifacts rebuilt after ingest/delete  

## Architecture

```mermaid
flowchart LR
  subgraph browser [Browser]
    UI[HTML / CSS / JS]
  end
  subgraph web [Web container]
    Flask[Flask + Gunicorn]
  end
  subgraph worker [Worker container]
    RQ[RQ worker]
  end
  Redis[(Redis)]
  SQLite[(SQLite)]
  Vol[(Volume: uploads + indexes)]
  OAI[OpenAI API]
  UI -->|HTTP / SSE| Flask
  Flask -->|enqueue jobs| Redis
  RQ -->|dequeue| Redis
  Flask --> SQLite
  RQ --> SQLite
  RQ --> Vol
  Flask --> Vol
  RQ --> OAI
  Flask --> OAI
```

**Request path (chat):** the client sends a question (optional `session_id`). The API loads recent chat history and a rolling summary from SQLite, **retrieves** top chunks using BM25 + dense search and fusion, then calls the LLM with context and streams tokens over **Server-Sent Events** (SSE). Assistant turns and periodic memory summaries are written back to SQLite. The client can **reload history** from `GET /api/chat/history` using the stored session id.

**Ingest path:** upload registers a file and enqueues an RQ job. The worker parses spreadsheets, chunks rows, updates SQLite, and **rebuilds** BM25 + FAISS indexes so search stays consistent.

## How this differs from a Streamlit app

| Streamlit-style app | This stack |
|---------------------|------------|
| UI defined in Python; each interaction re-runs script logic | UI is a normal web page; the server exposes **JSON/SSE APIs** |
| Long uploads or indexing often **block the same process** that serves the UI | **Web** and **worker** are separate; heavy work runs in RQ **workers** |
| Session state is usually **in-memory** for that process | Chat sessions and messages live in **SQLite**; reload can **restore** the thread |
| Deployment is often a **single long-running Python process** | **Docker Compose**: API (Gunicorn), worker pool, Redis, and a **persistent volume** for DB/uploads/indexes |
| Networking is typically browser ↔ Streamlit server only | Browser talks to **REST + streaming** endpoints; workers use Redis and shared storage |

Same overall goal (upload documents, ask questions, get grounded answers), but split into **API + UI + queue** so ingest and search scale more cleanly and behave like a small production service.

## Prerequisites

- **Docker Desktop** (for Compose), or **Python 3.11+** and **Redis** for local runs  
- **OpenAI API key** (chat + embeddings)

## Configuration (`.env`)

Create a `.env` in the project root (Compose loads it for `web` and `worker`).

| Variable | Purpose | Default (if unset) |
|----------|---------|---------------------|
| `OPENAI_API_KEY` | Required for LLM and embeddings | — |
| `CHAT_MODEL` | Chat completion model | `gpt-4o-mini` |
| `EMBEDDING_MODEL` | Embedding model | `text-embedding-3-small` |
| `REDIS_URL` | RQ broker | `redis://localhost:6379/0` (Compose overrides to `redis://redis:6379/0`) |
| `DATA_DIR` | Root data directory | `data` |
| `UPLOADS_DIR` | Uploaded files | `<DATA_DIR>/uploads` |
| `INDEXES_DIR` | BM25/FAISS files | `<DATA_DIR>/indexes` |
| `SQLITE_PATH` | SQLite database file | `<DATA_DIR>/db/metadata.sqlite3` |
| `MAX_CONTEXT_CHUNKS` | Chunks passed to the LLM | `8` |
| `MAX_CONTEXT_CHARS` | Character cap on context | `16000` |
| `FLASK_DEBUG` | Dev reloader (local only) | `false` |
| `PORT` | HTTP port (local `run_flask.py`) | `5000` |

## Quick start (Docker Compose)

1. Copy and fill `.env` (at minimum `OPENAI_API_KEY`).
2. Start services:

   ```bash
   docker compose up --build
   ```

3. Open **http://localhost:5000**

Compose runs:

- **`web`** — Gunicorn + Flask + static UI  
- **`worker`** — `python -m backend.workers.rq_worker`  
- **`redis`** — job queue  

Application data (SQLite, uploads, index files) is stored in the **`rag_data`** volume.

## Quick start (local Python)

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Start **Redis** (default `redis://localhost:6379/0`).
3. Set the same variables as above in `.env` or your shell.
4. Terminal A — API/UI:

   ```bash
   python run_flask.py
   ```

5. Terminal B — worker:

   ```bash
   python -m backend.workers.rq_worker
   ```

6. Open **http://localhost:5000**

## HTTP API (summary)

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | Liveness / paths |
| `POST` | `/api/files/upload` | Multipart file upload; queues ingest |
| `GET` | `/api/files` | List files and status |
| `GET` | `/api/jobs/<job_id>` | Ingest job status |
| `DELETE` | `/api/files/<file_id>` | Remove file; rebuilds indexes |
| `POST` | `/api/chat` | Chat JSON body: `query`, `stream` (SSE), optional `session_id` |
| `POST` | `/api/chat/clear` | Clear messages + memory summary for session |
| `GET` | `/api/chat/history?session_id=...` | Messages for UI restore after reload |

## Optional scripts

```bash
python scripts/benchmark_eval.py
```

## Stop and reset

```bash
docker compose down
```

Remove containers **and** volumes (full wipe of persisted DB/uploads/indexes in Compose):

```bash
docker compose down -v
```

## What to commit

Your branch currently includes **new** layout, **updated** dependencies and docs, and **removed** legacy root files from the old single-file app. A single commit often stages everything:

```bash
git add README.md requirements.txt docker-compose.yml Dockerfile .dockerignore .gitignore run_flask.py backend frontend scripts
git add -u
git status
```

- **`-u`** stages modifications and **deletions** (e.g. old `app.py`, `Procfile`, Heroku helpers) so the repo reflects the Flask/Docker project only.
- **Verify** you are not committing secrets: keep `.env` out of git (`.gitignore` should list it).

Adjust the `git add` list if you intentionally keep any legacy files; otherwise the commands above match the current `enhance-app` tree.
