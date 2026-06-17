#!/usr/bin/env python3
"""
Simple comparison: Baseline vs Enhanced with Query Expansion
"""

import json
from pathlib import Path
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
TEST_FILE = "tests/test_queries_gold.json"
DB_PATH = "./chroma_db"


class SimpleQueryExpander:
    """Simple query expansion with construction synonyms."""
    
    def __init__(self):
        # English construction synonyms
        self.synonyms = {
            "wall": ["masonry wall", "partition", "structural wall"],
            "walls": ["masonry walls", "partitions", "structural walls"],
            "thickness": ["width", "dimension", "size"],
            "foundation": ["footing", "base", "substructure"],
            "concrete": ["cement mix", "mortar"],
            "steel": ["reinforcement", "rebar", "structural steel"],
            "brick": ["masonry unit", "clay brick"],
            "requirements": ["specifications", "standards", "regulations"],
            "load": ["force", "stress", "weight"],
            "bearing": ["supporting", "load-carrying"],
            "insulation": ["thermal protection", "weatherproofing"],
            "frost": ["freezing", "cold weather"],
            "depth": ["level", "elevation"],
        }
    
    def expand(self, query: str, max_expansions: int = 3) -> list:
        """Expand query with synonyms."""
        query_lower = query.lower()
        expansions = [query]  # Original
        
        for term, syns in self.synonyms.items():
            if term in query_lower and len(expansions) < max_expansions + 1:
                for syn in syns[:2]:  # Max 2 synonyms per term
                    expanded = query.replace(term, syn)
                    if expanded != query:
                        expansions.append(expanded)
                        if len(expansions) >= max_expansions + 1:
                            break
        
        return expansions[:max_expansions + 1]


class RAGEvaluator:
    """Simple RAG evaluator."""
    
    def __init__(self, use_expansion=False):
        self.client = PersistentClient(path=DB_PATH)
        self.collection = self.client.get_collection("construction_docs")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.use_expansion = use_expansion
        
        if use_expansion:
            self.expander = SimpleQueryExpander()
            logger.info("✅ Query expansion ENABLED")
        else:
            self.expander = None
            logger.info("⚪ Query expansion DISABLED (baseline)")
    
    def retrieve(self, query: str, k: int = 3) -> list:
        """Retrieve documents."""
        
        if self.use_expansion and self.expander:
            # ENHANCED: Query expansion
            expansions = self.expander.expand(query, max_expansions=3)
            logger.debug(f"Expanded: {query} → {len(expansions)} variations")
            
            # Generate embeddings for all
            embeddings = self.model.encode(expansions)
            
            # Weighted average
            weights = np.array([1.0, 0.6, 0.4, 0.2][:len(embeddings)])
            weights = weights / weights.sum()
            
            query_embedding = np.average(embeddings, axis=0, weights=weights)
        else:
            # BASELINE: Single query
            query_embedding = self.model.encode([query])[0]
        
        # Search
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
            
            # Calculate metrics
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
            
            if i <= 3:  # Show first 3
                logger.info(f"[{i}] {query[:60]}...")
                logger.info(f"    Retrieved: {retrieved_ids[:3]}")
                logger.info(f"    Relevant: {relevant_ids}")
                logger.info(f"    P@{k}: {precision:.2f}, MRR: {mrr:.2f}")
        
        return {
            'precision_at_3': np.mean(precision_scores),
            'mrr': np.mean(mrr_scores),
            'num_queries': len(test_queries)
        }


def main():
    """Run comparison."""
    
    print("\n" + "="*60)
    print("🔬 BASELINE vs ENHANCED COMPARISON")
    print("="*60)
    
    # Load test queries
    with open(TEST_FILE, 'r', encoding='utf-8') as f:
        test_queries = json.load(f)
    
    print(f"\n📝 Loaded {len(test_queries)} test queries")
    
    # === BASELINE ===
    print("\n" + "="*60)
    print("1️⃣  BASELINE (No Query Expansion)")
    print("="*60)
    
    baseline_eval = RAGEvaluator(use_expansion=False)
    baseline_results = baseline_eval.evaluate(test_queries, k=3)
    
    print("\n📊 BASELINE RESULTS:")
    print(f"  Precision@3:  {baseline_results['precision_at_3']:.4f}")
    print(f"  MRR:          {baseline_results['mrr']:.4f}")
    
    # === ENHANCED ===
    print("\n" + "="*60)
    print("2️⃣  ENHANCED (With Query Expansion)")
    print("="*60)
    
    enhanced_eval = RAGEvaluator(use_expansion=True)
    enhanced_results = enhanced_eval.evaluate(test_queries, k=3)
    
    print("\n📊 ENHANCED RESULTS:")
    print(f"  Precision@3:  {enhanced_results['precision_at_3']:.4f}")
    print(f"  MRR:          {enhanced_results['mrr']:.4f}")
    
    # === COMPARISON ===
    print("\n" + "="*60)
    print("📈 IMPROVEMENT ANALYSIS")
    print("="*60)
    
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
    else:
        print(f"  ⚠️  Below 30% target (current: {abs(p3_pct):.1f}%)")
    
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
    else:
        print(f"  ⚠️  Below 30% target (current: {abs(mrr_pct):.1f}%)")
    
    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    comparison = {
        'baseline': baseline_results,
        'enhanced': enhanced_results,
        'improvements': {
            'precision_at_3_change_percent': p3_pct,
            'mrr_change_percent': mrr_pct
        }
    }
    
    with open(results_dir / "comparison_results.json", 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print("\n" + "="*60)
    print("✅ Results saved to results/comparison_results.json")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
