#!/usr/bin/env python3
"""
Hybrid Search: Combine Vector Search + BM25 Keyword Search
This often gives the best results for RAG systems
"""

import json
from pathlib import Path
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
TEST_FILE = "tests/test_queries_gold.json"
DB_PATH = "./chroma_db"


class HybridRAG:
    """RAG with hybrid search (vector + BM25)."""
    
    def __init__(self, use_hybrid=False, alpha=0.7):
        """
        Args:
            use_hybrid: Whether to use hybrid search
            alpha: Weight for vector search (1-alpha for BM25)
        """
        self.client = PersistentClient(path=DB_PATH)
        self.collection = self.client.get_collection("construction_docs")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.use_hybrid = use_hybrid
        self.alpha = alpha
        
        if use_hybrid:
            # Get all documents for BM25
            logger.info("Preparing BM25 index...")
            all_docs = self.collection.get()
            self.doc_ids = all_docs['ids']
            self.doc_texts = all_docs['documents']
            
            # Tokenize for BM25
            tokenized_docs = [doc.lower().split() for doc in self.doc_texts]
            self.bm25 = BM25Okapi(tokenized_docs)
            
            logger.info(f"✅ Hybrid search ENABLED (α={alpha} vector + {1-alpha} BM25)")
        else:
            self.bm25 = None
            logger.info("⚪ Hybrid search DISABLED (baseline)")
    
    def retrieve(self, query: str, k: int = 3) -> list:
        """Retrieve documents with optional hybrid search."""
        
        if self.use_hybrid and self.bm25:
            # === HYBRID SEARCH ===
            
            # 1. Vector search scores
            query_embedding = self.model.encode([query])[0]
            vector_results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=20  # Get more candidates
            )
            
            # Convert distances to similarities
            vector_ids = vector_results['ids'][0]
            vector_distances = vector_results['distances'][0]
            vector_similarities = [1 - d for d in vector_distances]
            
            # Create score dict
            vector_scores = {doc_id: sim for doc_id, sim in zip(vector_ids, vector_similarities)}
            
            # 2. BM25 search scores
            tokenized_query = query.lower().split()
            bm25_scores = self.bm25.get_scores(tokenized_query)
            
            # Normalize BM25 scores to [0, 1]
            max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1
            normalized_bm25 = bm25_scores / max_bm25
            
            bm25_score_dict = {doc_id: score for doc_id, score in zip(self.doc_ids, normalized_bm25)}
            
            # 3. Combine scores
            all_doc_ids = set(vector_scores.keys()) | set(bm25_score_dict.keys())
            
            combined_scores = {}
            for doc_id in all_doc_ids:
                vec_score = vector_scores.get(doc_id, 0)
                bm25_score = bm25_score_dict.get(doc_id, 0)
                
                # Weighted combination
                combined_scores[doc_id] = self.alpha * vec_score + (1 - self.alpha) * bm25_score
            
            # 4. Sort and return top-k
            sorted_docs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
            final_ids = [doc_id for doc_id, score in sorted_docs[:k]]
            
            return final_ids
            
        else:
            # === BASELINE: Vector only ===
            query_embedding = self.model.encode([query])[0]
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=k
            )
            
            return results['ids'][0]
    
    def evaluate(self, test_queries: list, k: int = 3) -> dict:
        """Evaluate all queries."""
        
        precision_scores = []
        mrr_scores = []
        
        for i, test_q in enumerate(test_queries, 1):
            query = test_q['query']
            relevant_ids = test_q['relevant_docs']
            
            # Retrieve
            retrieved_ids = self.retrieve(query, k=k)
            
            # Precision@k
            relevant_in_top_k = len(set(retrieved_ids[:k]) & set(relevant_ids))
            precision = relevant_in_top_k / k
            precision_scores.append(precision)
            
            # MRR
            mrr = 0.0
            for rank, doc_id in enumerate(retrieved_ids, 1):
                if doc_id in relevant_ids:
                    mrr = 1.0 / rank
                    break
            mrr_scores.append(mrr)
            
            if i <= 3:
                logger.info(f"[{i}] {query[:60]}...")
                logger.info(f"    Retrieved: {retrieved_ids[:3]}")
                logger.info(f"    P@{k}={precision:.2f}, MRR={mrr:.2f}")
        
        return {
            'precision_at_3': np.mean(precision_scores),
            'mrr': np.mean(mrr_scores),
            'num_queries': len(test_queries)
        }


def main():
    """Run comparison with hybrid search."""
    
    print("\n" + "="*70)
    print("🔬 BASELINE vs HYBRID SEARCH COMPARISON")
    print("="*70)
    
    # Load test queries
    with open(TEST_FILE, 'r', encoding='utf-8') as f:
        test_queries = json.load(f)
    
    print(f"\n📝 Loaded {len(test_queries)} test queries")
    
    # === BASELINE ===
    print("\n" + "="*70)
    print("1️⃣  BASELINE (Vector Search Only)")
    print("="*70)
    
    baseline = HybridRAG(use_hybrid=False)
    baseline_results = baseline.evaluate(test_queries, k=3)
    
    print("\n📊 BASELINE RESULTS:")
    print(f"  Precision@3:  {baseline_results['precision_at_3']:.4f}")
    print(f"  MRR:          {baseline_results['mrr']:.4f}")
    
    # === HYBRID SEARCH ===
    print("\n" + "="*70)
    print("2️⃣  HYBRID SEARCH (70% Vector + 30% BM25)")
    print("="*70)
    print("Strategy: Combine semantic + keyword matching")
    print()
    
    hybrid = HybridRAG(use_hybrid=True, alpha=0.7)
    hybrid_results = hybrid.evaluate(test_queries, k=3)
    
    print("\n📊 HYBRID RESULTS:")
    print(f"  Precision@3:  {hybrid_results['precision_at_3']:.4f}")
    print(f"  MRR:          {hybrid_results['mrr']:.4f}")
    
    # === COMPARISON ===
    print("\n" + "="*70)
    print("📈 IMPROVEMENT ANALYSIS")
    print("="*70)
    
    p3_diff = hybrid_results['precision_at_3'] - baseline_results['precision_at_3']
    p3_pct = (p3_diff / baseline_results['precision_at_3']) * 100 if baseline_results['precision_at_3'] > 0 else 0
    
    print(f"\n🎯 Precision@3:")
    print(f"  Baseline:     {baseline_results['precision_at_3']:.4f}")
    print(f"  Hybrid:       {hybrid_results['precision_at_3']:.4f}")
    print(f"  Difference:   {p3_diff:+.4f}")
    print(f"  Change:       {p3_pct:+.2f}%")
    
    if abs(p3_pct) >= 30:
        print(f"  ✅ TARGET ACHIEVED! ({abs(p3_pct):.1f}% >= 30%)")
    else:
        print(f"  ⚠️  Below 30% target")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
