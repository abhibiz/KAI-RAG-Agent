import pandas as pd
import os
import pickle
from typing import List, Dict, Any, Optional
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

    def generate_embeddings(self, chunks: List[Document], batch_size: int = 100) -> Dict[str, Any]:
        """
        Generate embeddings for chunks in batches.
        
        Args:
            chunks: List of Document objects to embed
            batch_size: Size of batches for processing
            
        Returns:
            Dictionary with documents and their embeddings
        """
        result = {
            "documents": [],
            "embeddings": []
        }
        
        from time import sleep

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [doc.page_content for doc in batch]
            
            try:
                embeddings = self.embeddings.embed_documents(texts)
                result["documents"].extend(batch)
                result["embeddings"].extend(embeddings)
            except Exception as e:
                print(f"❌ Error in embedding batch {i//batch_size + 1}: {str(e)}")
            
            sleep(0.5)  # Optional: rate limit safety

        return result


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
        try:
            chunks = []
            headers = pd.Series(df.columns).drop_duplicates().tolist()
            df = df.apply(lambda col: col.map(self._safe_cell_value) if col.dtype == 'object' else col)

            for index, row in df.iterrows():
                row_text = []
                row_data = {}
                is_summary_row = False

                for col in headers:
                    value = row[col]
                    clean_value = self._safe_cell_value(value)

                    col_lower = str(col).strip().lower()
                    val_lower = str(clean_value).strip().lower()

                    if col_lower == "total":
                        row_text.append(f"The total for this row is: {clean_value}")
                    elif val_lower in ["total income", "total expenses"]:
                        row_text.append(f"This row summarizes {val_lower} for the year across all months.")
                        is_summary_row = True
                    elif col_lower in ["category", "description", "type"] and "total" in val_lower:
                        row_text.append(f"This row represents a total summary: {clean_value}")
                        is_summary_row = True
                    else:
                        row_text.append(f"{col}: {clean_value}")

                    row_data[col] = clean_value

                row_doc = Document(
                    page_content="\n".join(row_text),
                    metadata={
                        "source": file_name,
                        "sheet_name": sheet_name,
                        "row_index": index,
                        "data_type": data_type,
                        "row_data": row_data,
                        "is_summary": is_summary_row
                    }
                )
                chunks.append(row_doc)

                for col in headers:
                    value = row[col]
                    if isinstance(value, str) and len(value) > 200:
                        text_splitter = RecursiveCharacterTextSplitter(
                            chunk_size=512,
                            chunk_overlap=50,
                            separators=["\n\n", "\n", ". ", ", ", " ", ""]
                        )
                        text_chunks = text_splitter.split_text(value)
                        for i, chunk in enumerate(text_chunks):
                            text_doc = Document(
                                page_content=f"From row {index}, column '{col}': {chunk}",
                                metadata={
                                    "source": file_name,
                                    "sheet_name": sheet_name,
                                    "row_index": index,
                                    "column": col,
                                    "chunk_index": i,
                                    "data_type": data_type,
                                    "is_text_chunk": True
                                }
                            )
                            chunks.append(text_doc)

            print(f"Processing {file_name}...")
            return chunks
        except Exception as e:
            if "'DataFrame' object has no attribute 'dtype'" in str(e):
                print("Error: Use df.dtypes or df[column_name].dtype.")
            raise
