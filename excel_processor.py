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
        """Initialize the Excel processor with OpenAI API key and optional cache directory."""
        self.openai_api_key = openai_api_key
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=openai_api_key
        )
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _safe_cell_value(self, value: Any) -> str:
        """Safely converts any cell value to a clean string."""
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
        """
        Process Excel data into chunks with context and metadata.
        
        Args:
            df: Pandas DataFrame containing the Excel data
            file_name: Name of the source Excel file
            sheet_name: Name of the sheet (default "Sheet1")
            data_type: Type of data for metadata (e.g., "financial", "customer_feedback")
            
        Returns:
            List of Document objects with text and metadata
        """
        try:
            chunks = []
            
            # Get column headers as a list
            headers = df.columns.tolist()
            headers = pd.Series(df.columns).drop_duplicates().tolist()
            
            df = df.apply(lambda col: col.map(self._safe_cell_value) if col.dtype == 'object' else col)

            # Process each row as a potential chunk with context
            for index, row in df.iterrows():
                # Create a row document with headers for context
                row_text = []
                row_data = {}
                
                for col in headers:
                    value = row[col]
                    clean_value = self._safe_cell_value(value)

                    row_text.append(f"{col}: {clean_value}")
                    row_data[col] = clean_value
                    
                # Create a Document for the entire row
                row_doc = Document(
                    page_content="\n".join(row_text),
                    metadata={
                        "source": file_name,
                        "sheet_name": sheet_name,
                        "row_index": index,
                        "data_type": data_type,
                        "row_data": row_data  # Store structured data for potential direct access
                    }
                )
                chunks.append(row_doc)
                
                # Handle text-heavy cells with additional splitting if needed
                for col in headers:
                    value = row[col]
                    if isinstance(value, str) and len(value) > 200:  # Only process long text cells
                        text_splitter = RecursiveCharacterTextSplitter(
                            chunk_size=512,
                            chunk_overlap=50,
                            separators=["\n\n", "\n", ". ", ", ", " ", ""]
                        )
                        
                        # Split the text and add context
                        text_chunks = text_splitter.split_text(value)
                        for i, chunk in enumerate(text_chunks):
                            # Create a Document for each text chunk with relevant context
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
            
            # Add a log message for clarity
            print(f"Processing {file_name}...")
            
            return chunks
        except Exception as e:
            # Add helpful information to the error message
            if "'DataFrame' object has no attribute 'dtype'" in str(e):
                print("Error details: Trying to access .dtype on a DataFrame instead of a column. "
                      "Use df.dtypes for the whole DataFrame or df[column_name].dtype for a specific column.")
            
            # Re-raise the exception for the higher-level code to catch
            raise
    
    def generate_embeddings(self, chunks: List[Document], batch_size: int = 100) -> Dict[str, Any]:
        """
        Generate embeddings for chunks in batches with caching.
        
        Args:
            chunks: List of Document objects to embed
            batch_size: Size of batches for processing
            
        Returns:
            Dictionary with documents and their embeddings
        """
        # Generate a cache key based on the content of chunks
        cache_key = self._generate_cache_key(chunks)
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        
        # Check if embeddings are already cached
        if os.path.exists(cache_path):
            print(f"Loading embeddings from cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        
        # Initialize results with empty lists
        result = {
            "documents": [],  # Start with empty list, will add as we process
            "embeddings": []
        }
        
        # Reduce batch size for very large datasets - new code
        total_tokens = sum(len(doc.page_content.split()) for doc in chunks)
        print(f"Estimated total tokens: {total_tokens}")
        
        # Extra precautions for extremely large datasets
        max_tokens_to_process = 900000  # Slightly below the 1M limit
        
        if total_tokens > 1000000:
            print(f"WARNING: Dataset is extremely large ({total_tokens} tokens)")
            print("Consider adding filtering to reduce the dataset size")
            
            if total_tokens > 5000000:
                # For massive datasets, only process a fraction
                print(f"CRITICAL: Dataset exceeds 5M tokens. Processing will be severely limited.")
                print("We will process only a sample of the data.")
                
                # Keep track of how many tokens we've processed so far
                tokens_processed = 0
                processed_chunks = []
                
                # Sort chunks by length (shortest first) to maximize diversity
                sorted_chunks = sorted(chunks, key=lambda x: len(x.page_content))
                
                # Take a diverse sample that stays within token limits
                for chunk in sorted_chunks:
                    chunk_tokens = len(chunk.page_content.split())
                    if tokens_processed + chunk_tokens <= max_tokens_to_process:
                        processed_chunks.append(chunk)
                        tokens_processed += chunk_tokens
                        # Skip some chunks to get more diversity
                        if len(processed_chunks) % 10 == 0:
                            # Skip next 9 chunks after taking 1
                            sorted_chunks = sorted_chunks[10:]
                
                # Replace the original chunks with our sample
                chunks = processed_chunks
                print(f"Reduced to {len(chunks)} chunks with approximately {tokens_processed} tokens")
            
        # Dynamic batch sizing based on dataset size
        if total_tokens > 500000:
            # For very large datasets, use a smaller batch size
            original_batch_size = batch_size
            batch_size = max(1, min(10, batch_size // 10))
            print(f"Dataset too large! Reducing batch size from {original_batch_size} to {batch_size}")
        
        # Process in batches with token tracking
        tokens_in_minute = 0
        minute_start = time.time()
        
        for i in tqdm(range(0, len(chunks), batch_size), desc="Generating embeddings"):
            batch = chunks[i:i + batch_size]
            
            # Calculate approximate tokens in this batch
            batch_tokens = sum(len(doc.page_content.split()) for doc in batch)
            
            # Check if we need to wait before processing this batch
            elapsed = time.time() - minute_start
            if elapsed < 60 and tokens_in_minute + batch_tokens > 950000:
                wait_time = 61 - elapsed
                print(f"Rate limit approaching. Waiting {wait_time:.1f} seconds...")
                time.sleep(wait_time)
                # Reset token counter and timer
                tokens_in_minute = 0
                minute_start = time.time()
            
            # If a minute has passed, reset the counter
            if elapsed >= 60:
                tokens_in_minute = 0
                minute_start = time.time()
            
            # Add this batch's tokens to our counter
            tokens_in_minute += batch_tokens
            
            # Process documents individually for safer processing
            for j, doc in enumerate(batch):
                try:
                    text = doc.page_content
                    # Skip empty documents
                    if not text.strip():
                        # Skip this document entirely instead of adding a zero vector
                        continue
                        
                    # Get embedding for single document
                    embedding = self.embeddings.embed_query(text)
                    # Only add successfully processed documents and their embeddings
                    result["documents"].append(doc)
                    result["embeddings"].append(embedding)
                    
                    # Add a small delay
                    time.sleep(0.1)
                    
                except Exception as e:
                    print(f"Failed on document {i+j}: {str(e)}")
                    # Don't add the document if embedding fails
                    # This keeps documents and embeddings aligned
                    
                    # If rate limited, wait longer
                    if "rate_limit" in str(e).lower():
                        print("Rate limit hit, waiting 15 seconds...")
                        time.sleep(15)
            
            # Update progress
            print(f"Processed batch {i//batch_size + 1}/{(len(chunks)//batch_size) + 1}")
        
        # Cache the results
        with open(cache_path, 'wb') as f:
            pickle.dump(result, f)
        
        return result
    
    def _generate_cache_key(self, chunks: List[Document]) -> str:
        """Generate a deterministic cache key based on chunk contents."""
        # Create a string representation of the chunks
        content = "".join([doc.page_content for doc in chunks])
        # Generate hash
        return hashlib.md5(content.encode('utf-8')).hexdigest()
    
    def store_embeddings_to_db(self, embeddings_data: Dict[str, Any]) -> int:
        """Store embeddings to MongoDB."""
        try:
            # IMPORTANT: Make absolutely sure document and embedding counts match
            if len(embeddings_data["documents"]) != len(embeddings_data["embeddings"]):
                print(f"⚠️ Count mismatch: {len(embeddings_data['documents'])} documents vs {len(embeddings_data['embeddings'])} embeddings")
                print("Fixing the mismatch before storing...")
                
                # Keep only documents that have corresponding embeddings
                if len(embeddings_data["documents"]) > len(embeddings_data["embeddings"]):
                    embeddings_data["documents"] = embeddings_data["documents"][:len(embeddings_data["embeddings"])]
                # Or keep only embeddings that have corresponding documents
                elif len(embeddings_data["embeddings"]) > len(embeddings_data["documents"]):
                    embeddings_data["embeddings"] = embeddings_data["embeddings"][:len(embeddings_data["documents"])]
                
                print(f"✅ Fixed: Now have {len(embeddings_data['documents'])} documents and {len(embeddings_data['embeddings'])} embeddings")
            
            # Check file_name in documents
            if embeddings_data["documents"] and len(embeddings_data["documents"]) > 0:
                sample_doc = embeddings_data["documents"][0]
                print(f"Sample document metadata before storing: {sample_doc.metadata}")
                
                # Make sure file_name is present
                if 'file_name' not in sample_doc.metadata and 'source' in sample_doc.metadata:
                    print("Converting 'source' field to 'file_name'")
                    for doc in embeddings_data["documents"]:
                        doc.metadata['file_name'] = doc.metadata.get('source')
            
            # Initialize MongoDB vector store with more detailed error handling
            try:
                vector_store = MongoDBVectorStore()
                
                # Store embeddings with more detailed error reporting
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
                    
                # Close connection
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