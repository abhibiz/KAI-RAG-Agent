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
        headers = pd.Series(df.columns).drop_duplicates().tolist()
        df = df.apply(lambda col: col.map(self._safe_cell_value) if col.dtype == 'object' else col)

        for index, row in df.iterrows():
            row_text = []
            row_data = {}

            for col in headers:
                value = row[col]
                clean_value = self._safe_cell_value(value)

                # Highlight specific income/expense types
                lower_value = str(clean_value).strip().lower()

                if "tuition" in lower_value and "fee" in lower_value:
                    tag = "[TAG: TUITION_FEES]"
                elif "book" in lower_value and "sale" in lower_value:
                    tag = "[TAG: BOOK_SALES]"
                elif "transport" in lower_value:
                    tag = "[TAG: TRANSPORT_FEES]"
                elif "total income" in lower_value:
                    tag = "[TAG: TOTAL_INCOME_ROW]"
                elif "total expenses" in lower_value:
                    tag = "[TAG: TOTAL_EXPENSES_ROW]"
                elif "net income" in lower_value:
                    tag = "[TAG: NET_INCOME_ROW]"
                else:
                    tag = ""

                if tag:
                    row_text.append(f"{tag} {col}: {clean_value}")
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
                    "row_data": row_data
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

    def generate_embeddings(self, chunks: List[Document], batch_size: int = 100) -> Dict[str, Any]:
        result = {
            "documents": [],
            "embeddings": []
        }

        for doc in tqdm(chunks, desc="Generating embeddings"):
            try:
                text = doc.page_content
                if not text.strip():
                    continue
                embedding = self.embeddings.embed_query(text)
                result["documents"].append(doc)
                result["embeddings"].append(embedding)
                time.sleep(0.1)
            except Exception as e:
                print(f"Embedding error: {str(e)}")

        return result

    def store_embeddings_to_db(self, embeddings_data: Dict[str, Any]) -> int:
        if not embeddings_data.get("documents") or not embeddings_data.get("embeddings"):
            print("❌ No embeddings or documents to store.")
            return 0

        if len(embeddings_data["documents"]) != len(embeddings_data["embeddings"]):
            print("⚠️ Mismatch in document and embedding count. Skipping storage.")
            return 0

        for doc in embeddings_data["documents"]:
            if "file_name" not in doc.metadata and "source" in doc.metadata:
                doc.metadata["file_name"] = doc.metadata["source"]

        try:
            vector_store = MongoDBVectorStore()
            result = vector_store.store_embeddings(
                documents=embeddings_data["documents"],
                embeddings=embeddings_data["embeddings"]
            )
            vector_store.close()
            print(f"✅ Stored {result} embeddings in MongoDB.")
            return result
        except Exception as e:
            print(f"❌ Failed to store embeddings: {str(e)}")
            return 0
