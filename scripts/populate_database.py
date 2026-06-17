#!/usr/bin/env python3
"""
populate_database.py
Populates the ChromaDB vector database with construction documents from a JSON file.
"""
import os
import json
import logging
from pathlib import Path
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DATA_FILE = Path("data/sample_construction_data.json")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "construction_docs"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"  # ← Запомните эту модель!

def load_documents():
    """Load documents from the JSON data file."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
    
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        raise ValueError("Data file must contain a JSON array of documents.")
    
    logger.info(f"Loaded {len(data)} documents from {DATA_FILE}")
    return data

def create_embeddings(documents, model):
    """Generate embeddings for all document texts."""
    # ✅ ИСПРАВЛЕНО: Используем "content" и добавляем "title"
    texts = [f"{doc.get('title', '')}\n\n{doc.get('content', '')}" for doc in documents]
    
    logger.info("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True)
    logger.info(f"Generated embeddings with dimension: {embeddings.shape[1]}")
    
    # Normalize embeddings
    embeddings = normalize(embeddings, norm='l2')
    return embeddings

def populate_chromadb(documents, embeddings):
    """Insert documents and embeddings into ChromaDB."""
    client = PersistentClient(path=DB_PATH)
    
    # Delete collection if it exists
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info(f"Deleted existing collection: {COLLECTION_NAME}")
    except Exception:
        logger.info(f"Collection '{COLLECTION_NAME}' does not exist yet (creating new).")
    
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"} 
    )
    
    ids = [doc["id"] for doc in documents]
    
    # Process metadata
    metadatas = []
    texts = []
    for doc in documents:
        meta = {
            "title": doc.get("title", "N/A"),
            "category": doc.get("category", "N/A"),
        }
        
        # Add original metadata if exists
        if "metadata" in doc:
            for k, v in doc["metadata"].items():
                if isinstance(v, list):
                    v = ", ".join(str(x) for x in v)
                meta[k] = v
        
        metadatas.append(meta)
        
        # ✅ ИСПРАВЛЕНО: Используем "content"
        full_text = f"{doc.get('title', '')}\n\n{doc.get('content', '')}"
        texts.append(full_text)
    
    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
        documents=texts
    )
    
    logger.info(f"Inserted {len(documents)} documents into collection '{COLLECTION_NAME}'")
    logger.info(f"Database stored at: {os.path.abspath(DB_PATH)}")

def main():
    logger.info("🚀 Starting database population...")
    
    try:
        documents = load_documents()
        if not documents:
            logger.warning("No documents to insert.")
            return
        
        model = SentenceTransformer(EMBEDDING_MODEL)
        embeddings = create_embeddings(documents, model)
        populate_chromadb(documents, embeddings)
        
        logger.info("✅ Database population completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Failed to populate database: {e}")
        raise

if __name__ == "__main__":
    main()