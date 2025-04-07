import pandas as pd
import os
import pickle
from typing import List, Dict, Any
from tqdm import tqdm
import hashlib
import time

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from db_utils import MongoDBVectorStore

class ExcelProcessor:
    def __init__(self, openai_api_key: str, cache_dir: str = ".cache"):
        self.openai_api_key = openai_api_key
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=openai_api_key
        )
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _safe_cell_value(self, value: Any) -> str:
        try:
            if isinstance(value, pd.Series):
                return "; ".join(value.dropna().astype(str))
            elif isinstance(value, list):
                return "; ".join(map(str, value))
            elif pd.isna(value):
                return ""
            else:
                return str(value)
        except Exception as e:
            print(f"⚠️ Error cleaning cell value: {value} — {e}")
            return str(value)

    def process_excel_data(self, df: pd.DataFrame, file_name: str, sheet_name: str = "Sheet1", 
                           data_type: str = "user_upload") -> List[Document]:
        chunks = []
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

        if sheet_name.lower().startswith("income statement"):
            df = df.reset_index(drop=True)
            total_col_index = df.columns.get_loc("Unnamed: 348") if "Unnamed: 348" in df.columns else df.columns[-1]
            for idx, row in df.iterrows():
                label = str(row.iloc[0])
                if label and label.strip() and not label.lower().startswith("unnamed") and idx > 4:
                    value = row.iloc[total_col_index]
                    if pd.notna(value):
                        text = f"In 2024, {label.strip()} across all locations was {self._safe_cell_value(value)}."
                        metadata = {
                            "file": file_name,
                            "sheet": sheet_name,
                            "row_index": idx,
                            "row_label": label.strip(),
                            "type": "income_statement"
                        }
                        chunks.append(Document(page_content=text, metadata=metadata))
        else:
            for index, row in df.iterrows():
                row_text = " | ".join(f"{col}: {self._safe_cell_value(row[col])}" for col in df.columns)
                metadata = {
                    "file": file_name,
                    "sheet": sheet_name,
                    "row_index": index,
                    "type": data_type
                }
                chunks.append(Document(page_content=row_text, metadata=metadata))

        return chunks
