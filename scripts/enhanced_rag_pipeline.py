#!/usr/bin/env python3
"""
Enhanced RAG Pipeline with Query Expansion
For evaluation iteration 1
"""

import json
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np
from typing import List, Dict, Tuple
import logging
from pathlib import Path

# Import query expander
import sys
sys.path.append(str(Path(__file__).parent))
from query_expansion import ConstructionQueryExpander

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnhancedRAGRetriever:
    """Advanced RAG retriever with multiple enhancement strategies."""
    
    def __init__(self, db_path: str = "./chroma_db",
                 collection_name: str = "construction_docs",
                 use_expansion: bool = True,
                 use_bge_prefix: bool = True): 
        """
        Initialize with BGE model and optimized query expansion.
        """
        logger.info("🔄 Initializing Enhanced RAG Retriever...")
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        # Connect to DB
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name=collection_name)
        
        # Load BGE model (одна и та же для всех режимов)
        self.model = SentenceTransformer('BAAI/bge-large-en-v1.5')
        
        # Настройки
        self.use_expansion = use_expansion
        self.use_bge_prefix = use_bge_prefix  
        
        if use_expansion:
            self.expander = ConstructionQueryExpander()
            logger.info("✅ Query expansion ENABLED (construction-optimized)")
        else:
            self.expander = None
            logger.info("⚪ Query expansion DISABLED")
        
        prefix_status = "✅" if use_bge_prefix else "❌"
        logger.info(f"{prefix_status} BGE prefix: {'ENABLED' if use_bge_prefix else 'DISABLED'}")
    
    def _rerank_with_rrf(self, all_results: List[Tuple[str, float]], k: int = 3) -> List[str]:
        """
        Re-rank using Reciprocal Rank Fusion (RRF).
        """
        rrf_scores = {}
        for query_results in all_results:
            for rank, (doc_id, _) in enumerate(query_results, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (1.0 / (60 + rank))
        
        # Sort by RRF score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, _ in sorted_docs[:k]]
    
    def _rerank_with_cross_encoder(self, original_query: str, expanded_queries: List[str], doc_ids: List[str], k: int = 3) -> List[str]:
        """Реранжирование с учётом расширенных запросов"""
        
        # 1. Получаем тексты документов
        results = self.collection.get(ids=doc_ids, include=['documents'])
        doc_texts = results['documents']
        
        # 2. Генерируем скоры для КАЖДОГО расширенного запроса
        all_scores = np.zeros(len(doc_texts))
        
        for expanded_query in expanded_queries:
            pairs = [[expanded_query, text] for text in doc_texts]
            scores = self.reranker.predict(pairs)
            all_scores += scores  # Суммируем скоры
        
        # 3. Берём среднее и сортируем
        avg_scores = all_scores / len(expanded_queries)
        scored_ids = sorted(zip(doc_ids, avg_scores), key=lambda x: x[1], reverse=True)
        
        return [doc_id for doc_id, _ in scored_ids[:k]]

    def retrieve_documents(self, query: str, k: int = 3) -> List[Dict]:
        search_queries = [query]
        if self.use_expansion and self.expander:
            search_queries = self.expander.expand_query(query, max_expansions=3)

        # Для RRF нам нужно хранить результаты каждого запроса отдельно
        all_query_results = []
        
        for q in search_queries:
            if self.use_bge_prefix:
                prefixed_q = f"Represent this sentence for searching relevant passages: {q}"
                emb = self.model.encode([prefixed_q], convert_to_numpy=True)
            else:
                emb = self.model.encode([q], convert_to_numpy=True)
            
            # Ищем кандидатов
            res = self.collection.query(query_embeddings=emb.tolist(), n_results=40)
            
            # Формируем список кортежей (id, distance) для этого конкретного запроса
            current_query_res = [
                (res['ids'][0][i], res['distances'][0][i]) 
                for i in range(len(res['ids'][0]))
            ]
            all_query_results.append(current_query_res)

        if self.use_expansion and self.expander:
            # Исправленный вызов: передаем только список списков результатов
            final_doc_ids = self._rerank_with_rrf(all_query_results, k=k)
        else:
            # В Baseline берем результаты только первого (оригинального) запроса
            # и достаем только ID
            final_doc_ids = [doc_id for doc_id, _ in all_query_results[0][:k]]

        # Формирование финального ответа
        final_results = []
        for doc_id in final_doc_ids:
            doc_info = self.collection.get(ids=[doc_id])
            final_results.append({
                'id': doc_id,
                'metadata': doc_info['metadatas'][0] if doc_info['metadatas'] else {}
            })
        return final_results

class EnhancedRAGEvaluator:
    """Evaluator for enhanced RAG system."""
    
    def __init__(self, use_expansion: bool = True, use_bge_prefix: bool = True):
        self.retriever = EnhancedRAGRetriever(
            use_expansion=use_expansion,
            use_bge_prefix=use_bge_prefix
        )
        self.use_expansion = use_expansion
        self.use_bge_prefix = use_bge_prefix
    
    def load_test_queries(self, test_file: str) -> List[Dict]:
        """Load test queries."""
        with open(test_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def evaluate_query(self, test_query: Dict, k: int = 3) -> Dict:
        """Evaluate a single query."""
        query_text = test_query['query']
        relevant_doc_ids = test_query['relevant_docs']
        
        # Retrieve documents
        retrieved_docs = self.retriever.retrieve_documents(query_text, k=k)
        retrieved_ids = [doc['id'] for doc in retrieved_docs]
        
        # Calculate metrics
        precision_at_k = len(set(retrieved_ids[:k]) & set(relevant_doc_ids)) / k
        
        # Reciprocal rank
        rr = 0.0
        for i, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_doc_ids:
                rr = 1.0 / i
                break
        logger.debug(f"Query: {query_text}, BGE prefix used: {self.retriever.use_bge_prefix}")
        logger.info(f"Retrieved IDs: {retrieved_ids[:3]}")
        logger.info(f"Relevant IDs: {relevant_doc_ids}")
        
        return {
            'query_id': test_query['id'],
            'query': query_text,
            'category': test_query.get('category', 'unknown'),
            'retrieved_docs': retrieved_ids,
            'relevant_docs': relevant_doc_ids,
            'precision_at_3': precision_at_k,
            'reciprocal_rank': rr
        }
    
    def evaluate_all(self, test_queries: List[Dict], k: int = 3) -> Dict:
        """Evaluate all queries."""
        results = []
        
        logger.info(f"\nEvaluating {len(test_queries)} queries...")
        logger.info(f"Mode: {'ENHANCED (with expansion)' if self.use_expansion else 'BASELINE (no expansion)'}")
        
        for i, test_query in enumerate(test_queries, 1):
            logger.info(f"[{i}/{len(test_queries)}] {test_query['query'][:50]}...")
            result = self.evaluate_query(test_query, k=k)
            results.append(result)
            logger.info(f"  → P@3: {result['precision_at_3']:.2f}, MRR: {result['reciprocal_rank']:.3f}")
        
        # Aggregate
        avg_precision = sum(r['precision_at_3'] for r in results) / len(results)
        avg_mrr = sum(r['reciprocal_rank'] for r in results) / len(results)
        
        return {
            'mode': 'enhanced' if self.use_expansion else 'baseline',
            'num_queries': len(test_queries),
            'avg_precision_at_3': avg_precision,
            'avg_mrr': avg_mrr,
            'per_query_results': results
        }
    
    def print_summary(self, results: Dict):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print(f"📊 EVALUATION RESULTS - {results['mode'].upper()}")
        print("="*60)
        print(f"\nTotal Queries: {results['num_queries']}")
        print(f"\n🎯 PRIMARY METRICS:")
        print(f"  Precision@3:  {results['avg_precision_at_3']:.4f}")
        print(f"  MRR:          {results['avg_mrr']:.4f}")
        print("="*60)


def compare_baseline_vs_enhanced():
    """Compare baseline vs enhanced system."""
    
    TEST_FILE = "tests/test_queries_gold.json"
    
    # Load test queries
    with open(TEST_FILE, 'r', encoding='utf-8') as f:
        test_queries = json.load(f)
    
    print("\n" + "🔬" * 30)
    print("BASELINE vs ENHANCED COMPARISON")
    print("🔬" * 30)
    
    # Baseline
    print("\n" + "="*60)
    print("1️⃣  BASELINE (No Query Expansion)")
    print("="*60)
    baseline_eval = EnhancedRAGEvaluator(use_expansion=False, use_bge_prefix=False)
    baseline_results = baseline_eval.evaluate_all(test_queries, k=3)
    baseline_eval.print_summary(baseline_results)
    
    # Enhanced
    print("\n" + "="*60)
    print("2️⃣  ENHANCED (With Query Expansion)")
    print("="*60)
    enhanced_eval = EnhancedRAGEvaluator(use_expansion=True, use_bge_prefix=True)
    enhanced_results = enhanced_eval.evaluate_all(test_queries, k=3)
    enhanced_eval.print_summary(enhanced_results)
    
    # Comparison
    print("\n" + "="*60)
    print("📈 IMPROVEMENT ANALYSIS")
    print("="*60)
    
    p3_improvement = (enhanced_results['avg_precision_at_3'] - baseline_results['avg_precision_at_3']) / baseline_results['avg_precision_at_3'] * 100
    mrr_improvement = (enhanced_results['avg_mrr'] - baseline_results['avg_mrr']) / baseline_results['avg_mrr'] * 100
    
    print(f"\nPrecision@3:")
    print(f"  Baseline:  {baseline_results['avg_precision_at_3']:.4f}")
    print(f"  Enhanced:  {enhanced_results['avg_precision_at_3']:.4f}")
    print(f"  Δ:         {enhanced_results['avg_precision_at_3'] - baseline_results['avg_precision_at_3']:+.4f}")
    print(f"  Change:    {p3_improvement:+.2f}%")
    
    if abs(p3_improvement) >= 30:
        print(f"  ✅ TARGET ACHIEVED! (>30% improvement)")
    else:
        print(f"  ⚠️  Below 30% target")
    
    print(f"\nMRR:")
    print(f"  Baseline:  {baseline_results['avg_mrr']:.4f}")
    print(f"  Enhanced:  {enhanced_results['avg_mrr']:.4f}")
    print(f"  Δ:         {enhanced_results['avg_mrr'] - baseline_results['avg_mrr']:+.4f}")
    print(f"  Change:    {mrr_improvement:+.2f}%")
    
    if abs(mrr_improvement) >= 30:
        print(f"  ✅ TARGET ACHIEVED! (>30% improvement)")
    else:
        print(f"  ⚠️  Below 30% target")
    
    print("\n" + "="*60)
    
    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    with open(results_dir / "baseline_results.json", 'w', encoding='utf-8') as f:
        json.dump(baseline_results, f, indent=2, ensure_ascii=False)
    
    with open(results_dir / "enhanced_iteration1_results.json", 'w', encoding='utf-8') as f:
        json.dump(enhanced_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Results saved to results/ directory")


if __name__ == "__main__":
    compare_baseline_vs_enhanced()

