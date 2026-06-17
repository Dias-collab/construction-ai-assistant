

#!/usr/bin/env python3
"""
Populates ChromaDB vector database with construction documents
"""

import json
import os
import logging
from pathlib import Path
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
from pathlib import Path
import sys
parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
from config import DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL
from sklearn.preprocessing import normalize

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DATA_FILE = Path("data/sample_construction_data.json")
CHUNK_SIZE = 500  # Characters per chunk
CHUNK_OVERLAP = 50

def load_documents():
    """Load documents from JSON file"""
    logger.info(f"Loading documents from {DATA_FILE}")
    
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
    
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        documents = json.load(f)
    
    logger.info(f"Loaded {len(documents)} documents")
    return documents

def chunk_document(content: str) -> list:
    """Split document into chunks for better retrieval"""
    chunks = []
    start = 0
    
    while start < len(content):
        end = start + CHUNK_SIZE
        # Find nearest sentence boundary
        if end < len(content):
            period_pos = content.rfind(".", start, end)
            newline_pos = content.rfind("\n", start, end)
            boundary_pos = max(period_pos, newline_pos)
            if boundary_pos > start:
                end = boundary_pos + 1
        
        chunk = content[start:end].strip()
        if chunk and len(chunk) > 50:  # Skip very small chunks
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP  # Overlap chunks for context
    
    return chunks

def create_embeddings(texts, model):
    """Generate and normalize embeddings"""
    logger.info("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    logger.info(f"Generated embeddings with dimension: {embeddings.shape[1]}")
    
    # Normalize for cosine similarity
    embeddings = normalize(embeddings, norm='l2')
    return embeddings

def populate_database():
    """Main function to populate the database"""
    logger.info("🚀 Starting database population...")
    
    # Load documents
    documents = load_documents()
    if not documents:
        logger.warning("No documents to insert")
        return
    
    # Initialize model
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # Prepare chunks and metadata
    chunks = []
    metadatas = []
    ids = []
    chunk_index = 0
    
    for doc in documents:
        doc_chunks = chunk_document(doc["content"])
        logger.info(f"Document '{doc['title']}' split into {len(doc_chunks)} chunks")
        
        for chunk in doc_chunks:
            chunks.append(f"Title: {doc['title']}\nContent: {chunk}")
            metadatas.append({
                "title": doc["title"],
                "source": doc["metadata"].get("source", "Unknown"),
                "category": doc["metadata"].get("category", "unknown"),
                "keywords": ", ".join(doc["metadata"].get("keywords", [])),
                "original_id": doc["id"],
                "chunk_index": chunk_index
            })
            ids.append(f"{doc['id']}_chunk_{chunk_index}")
            chunk_index += 1
    
    # Generate embeddings
    embeddings = create_embeddings(chunks, model)
    
    # Connect to database and create collection
    logger.info("Connecting to ChromaDB...")
    client = PersistentClient(path=DB_PATH)
    
    # Delete collection if exists
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info(f"Deleted existing collection: {COLLECTION_NAME}")
    except Exception as e:
        logger.info(f"Collection doesn't exist, will create new: {e}")
    
    # Create collection with cosine similarity
    logger.info("Creating collection with cosine similarity...")
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    
    # Insert documents
    logger.info("Inserting documents into collection...")
    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
        documents=chunks
    )
    
    logger.info(f"✅ Successfully inserted {len(chunks)} chunks from {len(documents)} documents")
    logger.info(f"Database stored at: {os.path.abspath(DB_PATH)}")

if __name__ == "__main__":
    populate_database()