#!/usr/bin/env python3
"""
Automated RAG Evaluation Script
Measures Precision@K, MRR, and other metrics for the Construction AI Assistant
"""

import json
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
from typing import List, Dict
import time
import logging
from datetime import datetime
from collections import defaultdict
from sklearn.preprocessing import normalize

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGEvaluator:
    """Evaluates RAG system performance using gold standard test queries."""
    
    def __init__(self, db_path: str = "./chroma_db", 
                 collection_name: str = "construction_docs"):
        """Initialize evaluator with database connection."""
        
        logger.info("Initializing RAG Evaluator...")
        
        # Connect to database
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name=collection_name)
        
        # Load embedding model
        self.embedding_model = SentenceTransformer('BAAI/bge-large-en-v1.5')
        
        logger.info("✅ RAG Evaluator ready")
    
    def load_test_queries(self, test_file: str) -> List[Dict]:
        """Load gold standard test queries with labels."""
        logger.info(f"Loading test queries from {test_file}...")
        
        with open(test_file, 'r', encoding='utf-8') as f:
            queries = json.load(f)
        
        logger.info(f"✅ Loaded {len(queries)} test queries")
        return queries
    
    def retrieve_documents(self, query: str, k: int = 3) -> List[Dict]:
        """Retrieve top-K documents for a query."""
        query_for_embedding = "Represent this sentence for searching relevant passages: " + query
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query_for_embedding],convert_to_numpy=True)
        query_embedding = normalize(query_embedding, norm='l2')
        # Search in database
        start_time = time.time()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=k
        )
        retrieval_time = (time.time() - start_time) * 1000  # ms
        
        # Format results
        documents = []
        for i in range(len(results['ids'][0])):
            documents.append({
                'id': results['ids'][0][i],
                'distance': results['distances'][0][i],
                'similarity': 1 - results['distances'][0][i],
                'metadata': results['metadatas'][0][i] if results['metadatas'] else {}
            })
        
        return documents, retrieval_time
    
    def calculate_precision_at_k(self, retrieved_ids: List[str], 
                                  relevant_ids: List[str], k: int) -> float:
        """Calculate Precision@K metric."""
        retrieved_k = retrieved_ids[:k]
        relevant_retrieved = len(set(retrieved_k) & set(relevant_ids))
        return relevant_retrieved / k if k > 0 else 0.0
    
    def calculate_recall_at_k(self, retrieved_ids: List[str], 
                              relevant_ids: List[str], k: int) -> float:
        """Calculate Recall@K metric."""
        retrieved_k = retrieved_ids[:k]
        relevant_retrieved = len(set(retrieved_k) & set(relevant_ids))
        return relevant_retrieved / len(relevant_ids) if relevant_ids else 0.0
    
    def calculate_reciprocal_rank(self, retrieved_ids: List[str], 
                                   relevant_ids: List[str]) -> float:
        """Calculate Reciprocal Rank for a single query."""
        for i, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_ids:
                return 1.0 / i
        return 0.0
    
    def calculate_ndcg_at_k(self, retrieved_ids: List[str], 
                            relevant_ids: List[str], k: int) -> float:
        """Calculate NDCG@K (Normalized Discounted Cumulative Gain)."""
        import math
        
        # DCG (actual)
        dcg = 0.0
        for i, doc_id in enumerate(retrieved_ids[:k], 1):
            rel = 1.0 if doc_id in relevant_ids else 0.0
            dcg += rel / math.log2(i + 1)
        
        # IDCG (ideal)
        ideal_retrieved = relevant_ids[:k] + [''] * (k - len(relevant_ids))
        idcg = 0.0
        for i in range(min(k, len(relevant_ids))):
            idcg += 1.0 / math.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def evaluate_single_query(self, test_query: Dict, k: int = 3) -> Dict:
        """Evaluate a single test query."""
        
        query_text = test_query['query']
        relevant_doc_ids = test_query['relevant_docs']
        
        # Retrieve documents
        retrieved_docs, retrieval_time = self.retrieve_documents(query_text, k=20)
        retrieved_ids = [doc['id'] for doc in retrieved_docs]
        
        # Calculate metrics
        results = {
            'query_id': test_query['id'],
            'query': query_text,
            'category': test_query.get('category', 'unknown'),
            'relevant_docs': relevant_doc_ids,
            'retrieved_docs': retrieved_ids[:k],
            'retrieval_time_ms': retrieval_time,
            'metrics': {
                'precision_at_1': self.calculate_precision_at_k(retrieved_ids, relevant_doc_ids, 1),
                'precision_at_3': self.calculate_precision_at_k(retrieved_ids, relevant_doc_ids, 3),
                'precision_at_5': self.calculate_precision_at_k(retrieved_ids, relevant_doc_ids, 5),
                'recall_at_3': self.calculate_recall_at_k(retrieved_ids, relevant_doc_ids, 3),
                'recall_at_5': self.calculate_recall_at_k(retrieved_ids, relevant_doc_ids, 5),
                'reciprocal_rank': self.calculate_reciprocal_rank(retrieved_ids, relevant_doc_ids),
                'ndcg_at_3': self.calculate_ndcg_at_k(retrieved_ids, relevant_doc_ids, 3),
                'ndcg_at_5': self.calculate_ndcg_at_k(retrieved_ids, relevant_doc_ids, 5),
            }
        }
        print(f"\n🔍 Query: {query_text}")
        print(f"✅ Relevant ID: {relevant_doc_ids}")
        print(f"📤 Retrieved IDs: {retrieved_ids[:5]}")
        return results
    
    def evaluate_all_queries(self, test_queries: List[Dict], k: int = 3) -> Dict:
        """Evaluate all test queries and aggregate metrics."""
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Starting evaluation of {len(test_queries)} queries...")
        logger.info(f"{'='*60}\n")
        
        all_results = []
        category_metrics = defaultdict(lambda: defaultdict(list))
        
        for i, test_query in enumerate(test_queries, 1):
            logger.info(f"[{i}/{len(test_queries)}] Evaluating: {test_query['query'][:50]}...")
            
            result = self.evaluate_single_query(test_query, k=k)
            all_results.append(result)
            
            # Group by category
            category = result['category']
            for metric_name, metric_value in result['metrics'].items():
                category_metrics[category][metric_name].append(metric_value)
            
            # Log result
            logger.info(f"  → P@3: {result['metrics']['precision_at_3']:.2f}, "
                       f"MRR: {result['metrics']['reciprocal_rank']:.3f}")
        
        # Aggregate metrics
        aggregated = self._aggregate_metrics(all_results, category_metrics)
        
        return {
            'timestamp': datetime.now().isoformat(),
            'num_queries': len(test_queries),
            'aggregated_metrics': aggregated,
            'per_query_results': all_results
        }
    
    def _aggregate_metrics(self, all_results: List[Dict], 
                          category_metrics: Dict) -> Dict:
        """Aggregate metrics across all queries."""
        
        # Overall averages
        overall = defaultdict(list)
        for result in all_results:
            for metric_name, metric_value in result['metrics'].items():
                overall[metric_name].append(metric_value)
        
        aggregated = {
            'overall': {
                metric: {
                    'mean': sum(values) / len(values),
                    'min': min(values),
                    'max': max(values),
                    'count': len(values)
                }
                for metric, values in overall.items()
            },
            'by_category': {}
        }
        
        # Per-category averages
        for category, metrics in category_metrics.items():
            aggregated['by_category'][category] = {
                metric: {
                    'mean': sum(values) / len(values),
                    'count': len(values)
                }
                for metric, values in metrics.items()
            }
        
        # Add average retrieval time
        retrieval_times = [r['retrieval_time_ms'] for r in all_results]
        aggregated['overall']['avg_retrieval_time_ms'] = {
            'mean': sum(retrieval_times) / len(retrieval_times),
            'min': min(retrieval_times),
            'max': max(retrieval_times)
        }
        
        return aggregated
    
    def print_summary(self, results: Dict):
        """Print formatted summary of evaluation results."""
        
        agg = results['aggregated_metrics']['overall']
        
        print("\n" + "="*60)
        print("📊 EVALUATION SUMMARY")
        print("="*60)
        print(f"\nTotal Queries: {results['num_queries']}")
        print(f"Timestamp: {results['timestamp']}")
        
        print("\n🎯 PRIMARY METRICS:")
        print(f"  Precision@3:  {agg['precision_at_3']['mean']:.4f} "
              f"(min: {agg['precision_at_3']['min']:.2f}, "
              f"max: {agg['precision_at_3']['max']:.2f})")
        print(f"  MRR:          {agg['reciprocal_rank']['mean']:.4f} "
              f"(min: {agg['reciprocal_rank']['min']:.2f}, "
              f"max: {agg['reciprocal_rank']['max']:.2f})")
        
        print("\n📈 ADDITIONAL METRICS:")
        print(f"  Precision@1:  {agg['precision_at_1']['mean']:.4f}")
        print(f"  Precision@5:  {agg['precision_at_5']['mean']:.4f}")
        print(f"  Recall@3:     {agg['recall_at_3']['mean']:.4f}")
        print(f"  NDCG@3:       {agg['ndcg_at_3']['mean']:.4f}")
        
        print("\n⚡ PERFORMANCE:")
        rt = agg['avg_retrieval_time_ms']
        print(f"  Avg Retrieval Time: {rt['mean']:.2f} ms "
              f"(min: {rt['min']:.2f}, max: {rt['max']:.2f})")
        
        # Per-category breakdown
        print("\n📂 BY CATEGORY:")
        for category, metrics in results['aggregated_metrics']['by_category'].items():
            print(f"\n  {category.upper()}:")
            print(f"    P@3: {metrics['precision_at_3']['mean']:.4f} "
                  f"({metrics['precision_at_3']['count']} queries)")
            print(f"    MRR: {metrics['reciprocal_rank']['mean']:.4f}")
        
        print("\n" + "="*60)
    
    def save_results(self, results: Dict, output_file: str):
        """Save evaluation results to JSON file."""
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ Results saved to {output_path}")


def main():
    """Main evaluation function."""
    
    # Configuration
    TEST_QUERIES_FILE = "tests/test_queries.json"
    RESULTS_DIR = "results"
    BASELINE_RESULTS_FILE = f"{RESULTS_DIR}/baseline_metrics.json"
    
    # Initialize evaluator
    evaluator = RAGEvaluator()
    
    # Load test queries
    test_queries = evaluator.load_test_queries(TEST_QUERIES_FILE)
    
    # Run evaluation
    results = evaluator.evaluate_all_queries(test_queries, k=3)
    
    # Print summary
    evaluator.print_summary(results)
    
    # Save results
    evaluator.save_results(results, BASELINE_RESULTS_FILE)
    
    print(f"\n✅ Evaluation complete!")
    print(f"📄 Full results: {BASELINE_RESULTS_FILE}")


if __name__ == "__main__":
    main()
