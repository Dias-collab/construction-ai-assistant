# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 16:42:15 2025

@author: diaso
"""

# Быстрый скрипт для демо:
import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient("./chroma_db")
collection = client.get_collection("construction_docs")
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

query = "What is min wall thickness?"
emb = model.encode([query]).tolist()
results = collection.query(query_embeddings=emb, n_results=2)

print("Query: ", query)
print("Base embeddings : ", emb[0][:5], "...\n")

print("Results:\n")

for doc in results['documents'][0]:
    print("✅", doc[:100] + "...")