import os
from dataclasses import dataclass


@dataclass
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    data_dir: str = os.getenv("DATA_DIR", "data")
    uploads_dir: str = os.getenv("UPLOADS_DIR", os.path.join("data", "uploads"))
    indexes_dir: str = os.getenv("INDEXES_DIR", os.path.join("data", "indexes"))
    sqlite_path: str = os.getenv("SQLITE_PATH", os.path.join("data", "db", "metadata.sqlite3"))
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    max_context_chunks: int = int(os.getenv("MAX_CONTEXT_CHUNKS", "8"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "16000"))


def load_settings() -> Settings:
    return Settings()
