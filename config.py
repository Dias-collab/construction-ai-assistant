# -*- coding: utf-8 -*-
"""
Created on Sat Jan  3 22:01:15 2026

@author: diaso
"""

# Database settings
DB_PATH = "./chroma_db"
COLLECTION_NAME = "construction_docs"

# Model settings
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

# Evaluation settings
TEST_QUERIES_FILE = "tests/test_queries_gold.json"
EVALUATION_RESULTS_DIR = "results"

# Graph RAG settings
GRAPH_RELATIONSHIP_THRESHOLD = 0.35  # Cosine similarity threshold for relationships
MAX_GRAPH_HOPS = 2  # How many hops to traverse in the knowledge graph

# Visualization settings
VISUALIZATION_OUTPUT_DIR = "visualizations"

# UI settings
STREAMLIT_PORT = 8501