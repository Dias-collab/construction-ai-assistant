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

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DATA_FILE = Path("data/sample_construction_data.json")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "construction_docs"
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"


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
    texts = [doc.get("text", "") for doc in documents]
    logger.info("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True)
    logger.info(f"Generated embeddings with dimension: {embeddings.shape[1]}")
    return embeddings


def populate_chromadb(documents, embeddings):
    """Insert documents and embeddings into ChromaDB."""
    client = PersistentClient(path=DB_PATH)

    # Delete collection if it exists
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info(f"Deleted existing collection: {COLLECTION_NAME}")
    except ValueError:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)

    ids = [str(i) for i in range(len(documents))]
    
    # Process metadata to ensure compatibility with ChromaDB
    metadatas = []
    texts = []
    for doc in documents:
        # Combine top-level f ields with metadata
        meta = {
            "title": doc.get("title", "N/A"),
            "category": doc.get("category", "N/A"),
        }
        # Add original metadata if exists
        if "metadata" in doc:
            for k, v in doc["metadata"].items():
                if isinstance(v, list):
                    v = ", ".join(str(x) for x in v)  # Fix list issue
                meta[k] = v
        metadatas.append(meta)
        texts.append(doc.get("content", ""))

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