from typing import Any, Dict, List, Optional

from backend.storage.sqlite_repo import SQLiteRepo


class MetadataService:
    def __init__(self, repo: SQLiteRepo):
        self.repo = repo

    def list_files(self) -> List[Dict[str, Any]]:
        return self.repo.list_files()

    def get_file(self, file_id: str) -> Optional[Dict[str, Any]]:
        return self.repo.get_file(file_id)

