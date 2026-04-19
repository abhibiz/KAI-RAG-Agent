import os
import pymongo
from pymongo import MongoClient
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class MongoDBVectorStore:
    def __init__(self, 
                 connection_string: Optional[str] = None, 
                 db_name: str = "excel_chatbot_1",
                 collection_name: str = "document_embeddings_1"):
        """
        Initialize MongoDB connection for vector storage.
        
        Args:
            connection_string: MongoDB connection string (defaults to env var MONGODB_URI)
            db_name: Database name
            collection_name: Collection name for vector storage
        """
        # Get connection string from env var if not provided
        self.connection_string = connection_string or os.getenv("MONGODB_URI")
        if not self.connection_string:
            raise ValueError("MongoDB connection string not found. Set MONGODB_URI environment variable.")
            
        self.db_name = db_name
        self.collection_name = collection_name
        
        # Connect to MongoDB
        try:
            self.client = MongoClient(self.connection_string, serverSelectionTimeoutMS=60000)
            self.db = self.client[db_name]
            self.collection = self.db[collection_name]
            
            # Create indexes for efficient querying
            self.collection.create_index("source")
            self.collection.create_index("file_name")
            
            # Log successful connection
            logger.info(f"Connected to MongoDB Atlas: {db_name}.{collection_name}")
            
            # Create vector search index if it doesn't exist
            self._ensure_vector_search_index()
            
            # Test connection explicitly
            self.client.admin.command('ping')
            logger.info("✅ MongoDB connection is valid")
            
        except Exception as e:
            logger.error(f"❌ MongoDB connection error: {str(e)}")
            raise ValueError(f"MongoDB connection failed: {str(e)}")
    
    def _ensure_vector_search_index(self):
        """Check if vector search is available without trying to create the index."""
        try:
            index_name = "vector_index"
            
            # Check if the collection exists
            if self.collection_name in self.db.list_collection_names():
                # Perform a lightweight dummy query to truly verify if the vector index exists and is active
                try:
                    dummy_pipeline = [
                        {
                            "$vectorSearch": {
                                "index": index_name,
                                "path": "embedding",
                                "queryVector": [0.1] * 1536, # Dummy 1536-dimensional non-zero vector
                                "numCandidates": 1,
                                "limit": 1
                            }
                        }
                    ]
                    # We expect either empty results or 1 item, but no exception if index exists
                    list(self.collection.aggregate(dummy_pipeline))
                    logger.info(f"Vector search index '{index_name}' verified and active.")
                    self.vector_search_available = True
                except Exception as vector_err:
                    logger.warning(f"Vector index '{index_name}' missing or not ready. Vector search unavailable. Error: {str(vector_err)}")
                    self.vector_search_available = False
            else:
                logger.warning(f"Collection {self.collection_name} not found. Vector search unavailable.")
                self.vector_search_available = False
            
        except Exception as e:
            logger.warning(f"Could not verify search capabilities: {str(e)}")
            logger.warning("Falling back to basic search (no vector capabilities)")
            self.vector_search_available = False
    
    def store_embeddings(self, documents: List[Document], embeddings: List[List[float]]) -> int:
        """
        Store document chunks and their embeddings in MongoDB.
        
        Args:
            documents: List of Document objects with text and metadata
            embeddings: List of embedding vectors corresponding to documents
            
        Returns:
            Number of documents stored
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents and embeddings must match")
        
        # Prepare documents for insertion
        mongo_docs = []
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            # Create MongoDB document
            mongo_doc = {
                "text": doc.page_content,
                "embedding": embedding,
                # Include all metadata fields
                **doc.metadata
            }
            mongo_docs.append(mongo_doc)
        
        # Insert documents in batch
        try:
            result = self.collection.insert_many(mongo_docs)
            inserted_count = len(result.inserted_ids)
            logger.info(f"Stored {inserted_count} document embeddings in MongoDB")
            return inserted_count
        except Exception as e:
            logger.error(f"Failed to store embeddings: {str(e)}")
            raise
    
    def similarity_search(self, query_embedding: List[float], top_k: int = 5, 
                         filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Perform search, with fallback if vector search isn't available."""
        try:
            # Try to get at least twice as many results to ensure diversity across files
            initial_results_count = top_k * 3
            
            if hasattr(self, 'vector_search_available') and self.vector_search_available:
                # Use vector search if available
                results = self._vector_similarity_search(query_embedding, initial_results_count, filters)
                
                # Process results to ensure diversity across files
                if len(results) > top_k:
                    # Group by file
                    by_file = {}
                    for r in results:
                        file_name = r.get('file_name') or r.get('source', 'unknown')
                        if file_name not in by_file:
                            by_file[file_name] = []
                        by_file[file_name].append(r)
                    
                    # Get top results from each file
                    diverse_results = []
                    files = list(by_file.keys())
                    
                    # First pass: get at least one from each file
                    for file in files:
                        if by_file[file]:
                            diverse_results.append(by_file[file].pop(0))
                            if len(diverse_results) >= top_k:
                                break
                    
                    # Second pass: fill in with best remaining results
                    while len(diverse_results) < top_k and any(by_file.values()):
                        for file in files:
                            if by_file[file]:
                                diverse_results.append(by_file[file].pop(0))
                                if len(diverse_results) >= top_k:
                                    break
                    
                    logger.info(f"Returned {len(diverse_results)} diverse results from {len(by_file)} files")
                    return diverse_results[:top_k]  # Ensure we don't exceed the requested count
                
                return results[:top_k]  # Return just what was requested
            else:
                # Fall back to keyword search
                logger.info("Using fallback search (no vector capabilities)")
                return self._fallback_search(top_k, filters)
        except Exception as e:
            logger.error(f"Search error: {str(e)}")
            # Return empty results rather than crashing
            return []
    
    def _vector_similarity_search(self, query_embedding, top_k, filters):
        """Perform vector similarity search using the proper query format."""
        try:
            # Use vectorSearch operator which is compatible with the UI-created index
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": "vector_index",
                        "path": "embedding",
                        "queryVector": query_embedding,
                        "numCandidates": top_k * 20,  # Search through more candidates for better results
                        "limit": top_k * 3  # Return more results, then filter later for diversity
                    }
                }
            ]
            
            # Add filter stage if filters are provided
            if filters:
                match_stage = {"$match": filters}
                pipeline.insert(1, match_stage)
            
            # Add projection stage
            pipeline.append({
                "$project": {
                    "text": 1,
                    "source": 1,
                    "file_name": 1,
                    "data_type": 1,
                    "row_index": 1,
                    "row_data": 1,
                    "score": {"$meta": "vectorSearchScore"},
                    "_id": 0
                }
            })
            
            # Execute search
            results = list(self.collection.aggregate(pipeline))
            logger.info(f"Vector search found {len(results)} matching documents")
            
            # If we got more results than requested, ensure diversity across files
            if len(results) > top_k:
                diverse_results = []
                files_used = set()
                
                # First pass: include at least one result from each file
                for result in results:
                    file_name = result.get('file_name') or result.get('source', 'unknown')
                    if file_name not in files_used:
                        diverse_results.append(result)
                        files_used.add(file_name)
                        
                        # Stop if we've reached our target
                        if len(diverse_results) >= top_k:
                            break
                
                # Second pass: fill remaining slots with best results
                remaining_slots = top_k - len(diverse_results)
                if remaining_slots > 0:
                    for result in results:
                        if result not in diverse_results:
                            diverse_results.append(result)
                            remaining_slots -= 1
                            if remaining_slots <= 0:
                                break
                
                results = diverse_results
                
            return results
        except Exception as e:
            logger.error(f"Vector search failed: {str(e)}")
            # Try an alternative query format if the first one fails
            try:
                # This is the alternative format using $search with vectorSearch
                pipeline = [
                    {
                        "$search": {
                            "index": "vector_index",
                            "vectorSearch": {
                                "vector": query_embedding,
                                "path": "embedding",
                                "numCandidates": top_k * 10,
                                "limit": top_k
                            }
                        }
                    },
                    {
                        "$project": {
                            "text": 1,
                            "source": 1,
                            "file_name": 1,
                            "data_type": 1,
                            "row_index": 1,
                            "row_data": 1,
                            "score": {"$meta": "searchScore"},
                            "_id": 0
                        }
                    }
                ]
                
                # Add filter stage if filters are provided
                if filters:
                    match_stage = {"$match": filters}
                    pipeline.insert(1, match_stage)
                
                # Execute search
                results = list(self.collection.aggregate(pipeline))
                logger.info(f"Alternative vector search found {len(results)} matching documents")
                return results
            except Exception as alt_e:
                logger.error(f"Alternative vector search also failed: {str(alt_e)}")
                # Fall back to basic search only if both vector search methods fail
                logger.warning("Falling back to basic search as last resort")
                return self._fallback_search(top_k, filters)
    
    def _fallback_search(self, top_k, filters):
        # Simple fallback search
        query = {}
        if filters:
            query.update(filters)
        
        return list(self.collection.find(query, {"_id": 0}).limit(top_k))
    
    def get_by_source(self, file_name: str) -> List[Dict[str, Any]]:
        """Get all documents for a specific file."""
        # Check for both file_name and source fields
        query = {"$or": [{"file_name": file_name}, {"source": file_name}]}
        return list(self.collection.find(query, {"_id": 0}))
    
    def delete_by_source(self, source_name):
        """
        Delete all documents associated with a specific source file name.
        Checks both 'file_name' and 'source' fields to ensure complete deletion.
        
        Args:
            source_name: The name of the source file to delete
            
        Returns:
            Number of documents deleted
        """
        try:
            # Create a query that checks both possible fields
            query = {
                "$or": [
                    {"file_name": source_name},
                    {"source": source_name}
                ]
            }
            
            # Delete the documents
            result = self.collection.delete_many(query)
            
            # Return the count of deleted documents
            return result.deleted_count
        except Exception as e:
            print(f"Error deleting documents: {str(e)}")
            return 0
    
    def rename_by_source(self, old_name: str, new_name: str) -> int:
        """
        Rename all documents associated with a specific source file name.
        Updates both 'file_name' and 'source' fields to ensure consistency.
        
        Args:
            old_name: The current name of the source file
            new_name: The new name for the source file
            
        Returns:
            Number of documents updated
        """
        try:
            # Create a query that checks both possible fields
            query = {
                "$or": [
                    {"file_name": old_name},
                    {"source": old_name}
                ]
            }
            
            # Update both file_name and source fields
            update = {
                "$set": {
                    "file_name": new_name,
                    "source": new_name
                }
            }
            
            # Update all matching documents
            result = self.collection.update_many(query, update)
            
            logger.info(f"Renamed {result.modified_count} documents from '{old_name}' to '{new_name}'")
            return result.modified_count
        except Exception as e:
            logger.error(f"Error renaming documents: {str(e)}")
            return 0
    
    def close(self):
        """Close the MongoDB connection."""
        if hasattr(self, 'client'):
            self.client.close()
            logger.info("MongoDB connection closed")
    
    def get_file_metadata(self, file_name: str) -> Dict[str, Any]:
        """Get metadata for a specific file."""
        # Try to get a sample document with row_data
        sample = self.collection.find_one(
            {"file_name": file_name, "row_data": {"$exists": True}},
            {"_id": 0, "row_data": 1}
        )
        
        if not sample or 'row_data' not in sample:
            return {}
        
        # Get all unique column names from the collection
        pipeline = [
            {"$match": {"file_name": file_name}},
            {"$project": {"columns": {"$objectToArray": "$row_data"}}},
            {"$unwind": "$columns"},
            {"$group": {"_id": None, "unique_columns": {"$addToSet": "$columns.k"}}}
        ]
        
        columns_result = list(self.collection.aggregate(pipeline))
        columns = columns_result[0]['unique_columns'] if columns_result else []
        
        return {
            "file_name": file_name,
            "columns": columns,
        } 