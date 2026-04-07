import hashlib
import os
import uuid
from typing import Any, Dict, List, Tuple

import pandas as pd


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_excel_loader(file_path: str, file_name: str) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    errors: List[str] = []
    all_dfs: Dict[str, pd.DataFrame] = {}

    if file_name.lower().endswith(".csv"):
        attempts = [
            {"low_memory": False},
            {"encoding": "utf-8-sig", "low_memory": False},
            {"encoding": "latin1", "low_memory": False},
            {"encoding": "cp1252", "low_memory": False},
            {"sep": ";", "low_memory": False},
            {"sep": "\t", "low_memory": False},
            {"sep": "|", "low_memory": False},
        ]
        for opts in attempts:
            try:
                all_dfs = {"Sheet1": pd.read_csv(file_path, **opts)}
                return all_dfs, errors
            except Exception as e:
                errors.append(str(e))

    methods = [
        {"engine": "openpyxl", "options": {"sheet_name": None}},
        {"engine": "xlrd", "options": {"sheet_name": None}},
    ]
    for m in methods:
        try:
            res = pd.read_excel(file_path, engine=m["engine"], **m["options"])
            if isinstance(res, dict):
                all_dfs = res
            else:
                all_dfs = {"Sheet1": res}
            return all_dfs, errors
        except Exception as e:
            errors.append(str(e))

    if not all_dfs:
        all_dfs = {
            "Error": pd.DataFrame({"Error": ["Failed to load file"], "Details": ["; ".join(errors)[:800]]})
        }
    return all_dfs, errors


def dataframe_to_chunks(df: pd.DataFrame, file_id: str, file_name: str, sheet_name: str) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty:
        return chunks
    df.columns = [str(c).strip() for c in df.columns]
    for idx, row in df.iterrows():
        col_map = {str(col): _safe_value(row[col]) for col in df.columns}
        text = " | ".join([f"{k}: {v}" for k, v in col_map.items()])
        chunks.append(
            {
                "chunk_id": str(uuid.uuid4()),
                "file_id": file_id,
                "file_name": file_name,
                "sheet_name": sheet_name,
                "row_index": int(idx),
                "text": text,
                "token_count": max(1, len(text) // 4),
                "column_map": col_map,
            }
        )
    return chunks


def _safe_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value)

