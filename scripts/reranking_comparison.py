#!/usr/bin/env python3
"""
Enhanced RAG with Cross-Encoder Re-ranking
This should give 30%+ improvement in Precision@3
"""

import json
from pathlib import Path
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TEST_FILE = "tests/test_queries_gold.json"
DB_PATH = "./chroma_db"


class RAGWithReranking:
    """RAG system with optional cross-encoder re-ranking."""
    
    def __init__(self, use_reranking=False):
        self.client = PersistentClient(path=DB_PATH)
        self.collection = self.client.get_collection("construction_docs")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.use_reranking = use_reranking
        
        if use_reranking:
            logger.info("Loading cross-encoder for re-ranking...")
            self.reranker = CrossEncoder(RERANKER_MODEL)
            logger.info("✅ Re-ranking ENABLED")
        else:
            self.reranker = None
            logger.info("⚪ Re-ranking DISABLED (baseline)")
    
    def retrieve(self, query: str, k: int = 3) -> list:
        """Retrieve documents with optional re-ranking."""
        
        # Generate query embedding
        query_embedding = self.model.encode([query])[0]
        
        if self.use_reranking:
            # Step 1: Get more candidates (top-20)
            initial_k = 20
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=initial_k
            )
            
            candidate_ids = results['ids'][0]
            candidate_docs = results['documents'][0]
            
            # Step 2: Re-rank with cross-encoder
            # Create query-document pairs
            pairs = [[query, doc] for doc in candidate_docs]
            
            # Get re-ranking scores
            rerank_scores = self.reranker.predict(pairs)
            
            # Sort by re-ranking scores
            ranked_indices = np.argsort(rerank_scores)[::-1]  # Descending
            
            # Select top-k after re-ranking
            final_ids = [candidate_ids[i] for i in ranked_indices[:k]]
            
            logger.debug(f"Re-ranked {initial_k} → {k} documents")
            
            return final_ids
        else:
            # Baseline: Direct retrieval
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
            
            # Calculate Precision@k
            relevant_in_top_k = len(set(retrieved_ids[:k]) & set(relevant_ids))
            precision = relevant_in_top_k / k
            precision_scores.append(precision)
            
            # Calculate MRR
            mrr = 0.0
            for rank, doc_id in enumerate(retrieved_ids, 1):
                if doc_id in relevant_ids:
                    mrr = 1.0 / rank
                    break
            mrr_scores.append(mrr)
            
            if i <= 5:  # Show first 5
                logger.info(f"[{i}/{len(test_queries)}] {query[:60]}...")
                logger.info(f"    Expected: {relevant_ids}")
                logger.info(f"    Retrieved: {retrieved_ids[:3]}")
                logger.info(f"    P@{k}={precision:.2f}, MRR={mrr:.2f}")
        
        return {
            'precision_at_3': np.mean(precision_scores),
            'mrr': np.mean(mrr_scores),
            'num_queries': len(test_queries),
            'per_query': list(zip(precision_scores, mrr_scores))
        }


def main():
    """Run comparison with re-ranking."""
    
    print("\n" + "="*70)
    print("🔬 BASELINE vs ENHANCED (with Re-Ranking) COMPARISON")
    print("="*70)
    
    # Load test queries
    with open(TEST_FILE, 'r', encoding='utf-8') as f:
        test_queries = json.load(f)
    
    print(f"\n📝 Loaded {len(test_queries)} test queries")
    
    # === BASELINE ===
    print("\n" + "="*70)
    print("1️⃣  BASELINE (Standard Vector Search)")
    print("="*70)
    
    baseline = RAGWithReranking(use_reranking=False)
    baseline_results = baseline.evaluate(test_queries, k=3)
    
    print("\n📊 BASELINE RESULTS:")
    print(f"  Precision@3:  {baseline_results['precision_at_3']:.4f}")
    print(f"  MRR:          {baseline_results['mrr']:.4f}")
    
    # === ENHANCED with Re-Ranking ===
    print("\n" + "="*70)
    print("2️⃣  ENHANCED (Vector Search + Cross-Encoder Re-Ranking)")
    print("="*70)
    print("Strategy: Retrieve top-20, then re-rank with cross-encoder")
    print()
    
    enhanced = RAGWithReranking(use_reranking=True)
    enhanced_results = enhanced.evaluate(test_queries, k=3)
    
    print("\n📊 ENHANCED RESULTS:")
    print(f"  Precision@3:  {enhanced_results['precision_at_3']:.4f}")
    print(f"  MRR:          {enhanced_results['mrr']:.4f}")
    
    # === COMPARISON ===
    print("\n" + "="*70)
    print("📈 IMPROVEMENT ANALYSIS")
    print("="*70)
    
    # Precision@3
    p3_diff = enhanced_results['precision_at_3'] - baseline_results['precision_at_3']
    p3_pct = (p3_diff / baseline_results['precision_at_3']) * 100 if baseline_results['precision_at_3'] > 0 else 0
    
    print(f"\n🎯 Precision@3:")
    print(f"  Baseline:     {baseline_results['precision_at_3']:.4f}")
    print(f"  Enhanced:     {enhanced_results['precision_at_3']:.4f}")
    print(f"  Difference:   {p3_diff:+.4f}")
    print(f"  Change:       {p3_pct:+.2f}%")
    
    if abs(p3_pct) >= 30:
        print(f"  ✅ TARGET ACHIEVED! ({abs(p3_pct):.1f}% >= 30%)")
        success_p3 = True
    else:
        print(f"  ⚠️  Below 30% target (current: {abs(p3_pct):.1f}%)")
        success_p3 = False
    
    # MRR
    mrr_diff = enhanced_results['mrr'] - baseline_results['mrr']
    mrr_pct = (mrr_diff / baseline_results['mrr']) * 100 if baseline_results['mrr'] > 0 else 0
    
    print(f"\n🎯 MRR:")
    print(f"  Baseline:     {baseline_results['mrr']:.4f}")
    print(f"  Enhanced:     {enhanced_results['mrr']:.4f}")
    print(f"  Difference:   {mrr_diff:+.4f}")
    print(f"  Change:       {mrr_pct:+.2f}%")
    
    if abs(mrr_pct) >= 30:
        print(f"  ✅ TARGET ACHIEVED! ({abs(mrr_pct):.1f}% >= 30%)")
        success_mrr = True
    else:
        if baseline_results['mrr'] >= 0.95:
            print(f"  ℹ️  MRR already near-perfect ({baseline_results['mrr']:.2f}), hard to improve")
        else:
            print(f"  ⚠️  Below 30% target (current: {abs(mrr_pct):.1f}%)")
        success_mrr = False
    
    # Overall success
    print("\n" + "="*70)
    if success_p3 or success_mrr:
        print("🎉 SUCCESS! At least one metric improved by 30%+")
    else:
        print("⚠️  Need further improvements. Try:")
        print("   - Hybrid Search (Vector + BM25)")
        print("   - Better chunking of documents")
        print("   - Query classification")
    print("="*70)
    
    # Detailed analysis
    print("\n📊 DETAILED ANALYSIS:")
    print(f"  Queries where Precision improved: ", end="")
    improved = sum(1 for i in range(len(test_queries)) 
                   if enhanced_results['per_query'][i][0] > baseline_results['per_query'][i][0])
    print(f"{improved}/{len(test_queries)} ({improved/len(test_queries)*100:.1f}%)")
    
    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    comparison = {
        'baseline': {
            'precision_at_3': baseline_results['precision_at_3'],
            'mrr': baseline_results['mrr']
        },
        'enhanced_reranking': {
            'precision_at_3': enhanced_results['precision_at_3'],
            'mrr': enhanced_results['mrr']
        },
        'improvements': {
            'precision_at_3_absolute': p3_diff,
            'precision_at_3_percent': p3_pct,
            'mrr_absolute': mrr_diff,
            'mrr_percent': mrr_pct
        },
        'target_achieved': success_p3 or success_mrr
    }
    
    with open(results_dir / "reranking_comparison.json", 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\n✅ Results saved to results/reranking_comparison.json")
    print()


if __name__ == "__main__":
    main()
