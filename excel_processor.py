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

    def process_excel_data(self, df: pd.DataFrame, file_name: str, sheet_name: str = "Sheet1", data_type: str = "user_upload") -> List[Document]:
        try:
            chunks = []
            headers = pd.Series(df.columns).drop_duplicates().tolist()
            df = df.apply(lambda col: col.map(self._safe_cell_value) if col.dtype == 'object' else col)

            for index, row in df.iterrows():
                row_text = []
                row_data = {}

                for col in headers:
                    value = row[col]
                    clean_value = self._safe_cell_value(value)
                    row_data[col] = clean_value

                    if isinstance(clean_value, str) and str(col).strip().lower() == "total":
                        row_text.append(f"The total for this row is: {clean_value}")
                    elif str(col).strip().lower() in ["category", "description", "type"] and "total" in str(clean_value).lower():
                        row_text.append(f"This row represents a total summary: {clean_value}")
                    else:
                        row_text.append(f"{col}: {clean_value}")

                summary = ""
                if "Total" in row_data:
                    try:
                        total_val = row_data.get("Total")
                        first_col = row_data.get(headers[0], "This row")
                        summary = f"This row represents '{first_col}' with a total of {total_val} for 2024."
                    except:
                        pass

                full_text = summary + "\n" + "\n".join(row_text) if summary else "\n".join(row_text)

                row_doc = Document(
                    page_content=full_text,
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

        except Exception as e:
            if "'DataFrame' object has no attribute 'dtype'" in str(e):
                print("Error details: Trying to access .dtype on a DataFrame instead of a column. Use df.dtypes for the whole DataFrame or df[column_name].dtype for a specific column.")
            raise

    def generate_embeddings(self, chunks: List[Document], batch_size: int = 100) -> Dict[str, Any]:
        cache_key = self._generate_cache_key(chunks)
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.pkl")

        if os.path.exists(cache_path):
            print(f"Loading embeddings from cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                return pickle.load(f)

        result = {"documents": [], "embeddings": []}
        total_tokens = sum(len(doc.page_content.split()) for doc in chunks)
        print(f"Estimated total tokens: {total_tokens}")

        max_tokens_to_process = 900000
        if total_tokens > 1000000:
            print(f"WARNING: Dataset is extremely large ({total_tokens} tokens)")
            if total_tokens > 5000000:
                print(f"CRITICAL: Dataset exceeds 5M tokens. Processing will be severely limited.")
                tokens_processed = 0
                processed_chunks = []
                sorted_chunks = sorted(chunks, key=lambda x: len(x.page_content))
                for chunk in sorted_chunks:
                    chunk_tokens = len(chunk.page_content.split())
                    if tokens_processed + chunk_tokens <= max_tokens_to_process:
                        processed_chunks.append(chunk)
                        tokens_processed += chunk_tokens
                        if len(processed_chunks) % 10 == 0:
                            sorted_chunks = sorted_chunks[10:]
                chunks = processed_chunks
                print(f"Reduced to {len(chunks)} chunks with approximately {tokens_processed} tokens")

        if total_tokens > 500000:
            original_batch_size = batch_size
            batch_size = max(1, min(10, batch_size // 10))
            print(f"Dataset too large! Reducing batch size from {original_batch_size} to {batch_size}")

        tokens_in_minute = 0
        minute_start = time.time()
        for i in tqdm(range(0, len(chunks), batch_size), desc="Generating embeddings"):
            batch = chunks[i:i + batch_size]
            batch_tokens = sum(len(doc.page_content.split()) for doc in batch)
            elapsed = time.time() - minute_start
            if elapsed < 60 and tokens_in_minute + batch_tokens > 950000:
                wait_time = 61 - elapsed
                print(f"Rate limit approaching. Waiting {wait_time:.1f} seconds...")
                time.sleep(wait_time)
                tokens_in_minute = 0
                minute_start = time.time()
            if elapsed >= 60:
                tokens_in_minute = 0
                minute_start = time.time()
            tokens_in_minute += batch_tokens
            for j, doc in enumerate(batch):
                try:
                    text = doc.page_content
                    if not text.strip():
                        continue
                    embedding = self.embeddings.embed_query(text)
                    result["documents"].append(doc)
                    result["embeddings"].append(embedding)
                    time.sleep(0.1)
                except Exception as e:
                    print(f"Failed on document {i+j}: {str(e)}")
                    if "rate_limit" in str(e).lower():
                        print("Rate limit hit, waiting 15 seconds...")
                        time.sleep(15)
            print(f"Processed batch {i//batch_size + 1}/{(len(chunks)//batch_size) + 1}")

        with open(cache_path, 'wb') as f:
            pickle.dump(result, f)

        return result

    def _generate_cache_key(self, chunks: List[Document]) -> str:
        content = "".join([doc.page_content for doc in chunks])
        return hashlib.md5(content.encode('utf-8')).hexdigest()

    def store_embeddings_to_db(self, embeddings_data: Dict[str, Any]) -> int:
        try:
            if len(embeddings_data["documents"]) != len(embeddings_data["embeddings"]):
                print(f"⚠️ Count mismatch: {len(embeddings_data['documents'])} documents vs {len(embeddings_data['embeddings'])} embeddings")
                if len(embeddings_data["documents"]) > len(embeddings_data["embeddings"]):
                    embeddings_data["documents"] = embeddings_data["documents"][:len(embeddings_data["embeddings"])]
                elif len(embeddings_data["embeddings"]) > len(embeddings_data["documents"]):
                    embeddings_data["embeddings"] = embeddings_data["embeddings"][:len(embeddings_data["documents"])]
                print(f"✅ Fixed: Now have {len(embeddings_data['documents'])} documents and {len(embeddings_data['embeddings'])} embeddings")

            if embeddings_data["documents"]:
                sample_doc = embeddings_data["documents"][0]
                print(f"Sample document metadata before storing: {sample_doc.metadata}")
                if 'file_name' not in sample_doc.metadata and 'source' in sample_doc.metadata:
                    print("Converting 'source' field to 'file_name'")
                    for doc in embeddings_data["documents"]:
                        doc.metadata['file_name'] = doc.metadata.get('source')

            try:
                vector_store = MongoDBVectorStore()
                try:
                    result = vector_store.store_embeddings(
                        documents=embeddings_data["documents"],
                        embeddings=embeddings_data["embeddings"]
                    )
                    print(f"✅ Successfully stored {result} documents in MongoDB")
                except Exception as store_error:
                    print(f"❌ Error storing embeddings: {str(store_error)}")
                    if "403" in str(store_error) or "forbidden" in str(store_error).lower():
                        print("This appears to be a permissions error. Check MongoDB Atlas access settings.")
                    raise store_error
                vector_store.close()
                return result
            except Exception as db_error:
                print(f"❌ Error with MongoDB connection: {str(db_error)}")
                if "403" in str(db_error):
                    print("This is likely an IP access restriction issue in MongoDB Atlas.")
                    print("Make sure your current IP address is whitelisted in MongoDB Atlas.")
                raise db_error
        except Exception as e:
            print(f"❌ Error storing embeddings to MongoDB: {str(e)}")
            raise
