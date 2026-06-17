# -*- coding: utf-8 -*-
"""
Created on Sat Jan  3 22:04:26 2026

@author: diaso
"""

"""
RAG Evaluation Script - Measures Precision@3 and MRR
"""

import json
import sys
import numpy as np
import logging
import os
from pathlib import Path
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from config import (
    DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL, BGE_PREFIX,
    TEST_QUERIES_FILE, EVALUATION_RESULTS_DIR
)
from sklearn.preprocessing import normalize

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

class BaseRAGRetriever:
    """Baseline RAG retriever without enhancements"""
    
    def __init__(self, use_bge_prefix=False):
        self.client = PersistentClient(path=DB_PATH)
        self.collection = self.client.get_collection(COLLECTION_NAME)
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.use_bge_prefix = use_bge_prefix
        self.mode = "baseline"
    
    def retrieve(self, query, k=3):
        """Retrieve documents for a query"""
        if self.use_bge_prefix:
            query = BGE_PREFIX + query
        
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        query_embedding = normalize(query_embedding, norm='l2')
        
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=k,
            include=["metadatas", "documents"]
        )
        
        return {
            "ids": results["ids"][0],
            "documents": results["documents"][0],
            "metadatas": results["metadatas"][0]
        }

class GraphRAGRetriever:
    """Enhanced RAG with knowledge graph relationships"""
    
    def __init__(self):
        self.client = PersistentClient(path=DB_PATH)
        self.collection = self.client.get_collection(COLLECTION_NAME)
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.mode = "graph_rag"
        
        # Precompute document relationships
        self._build_document_graph()
    
    def _build_document_graph(self):
        """Build knowledge graph of document relationships"""
        logger.info("Building document relationship graph...")
        
        # Get all documents and their embeddings
        all_docs = self.collection.get(include=["embeddings", "metadatas", "documents"])
        doc_ids = all_docs["ids"]
        embeddings = np.array(all_docs["embeddings"])
        categories = [meta["category"] for meta in all_docs["metadatas"]]
        
        # Calculate cosine similarity matrix
        similarity_matrix = np.dot(embeddings, embeddings.T)
        
        # Build adjacency list for the graph
        self.graph = {}
        for i, doc_id in enumerate(doc_ids):
            self.graph[doc_id] = []
            for j, other_id in enumerate(doc_ids):
                if i == j:
                    continue
                
                # Connect if similar enough or same category
                if (similarity_matrix[i][j] > 0.35 or 
                    categories[i] == categories[j]):
                    self.graph[doc_id].append((other_id, similarity_matrix[i][j]))
            
            # Sort by similarity score
            self.graph[doc_id].sort(key=lambda x: x[1], reverse=True)
        
        logger.info(f"Built graph with {len(self.graph)} nodes")
    
    def _get_related_documents(self, seed_docs, max_hops=2, max_results=5):
        """Traverse graph to find related documents"""
        visited = set(seed_docs)
        candidates = []
        
        # BFS traversal
        current_level = seed_docs.copy()
        for hop in range(max_hops):
            next_level = []
            for doc_id in current_level:
                if doc_id not in self.graph:
                    continue
                
                for related_id, score in self.graph[doc_id]:
                    if related_id not in visited:
                        visited.add(related_id)
                        candidates.append((related_id, score))
                        next_level.append(related_id)
            
            current_level = next_level
        
        # Sort by score and return top results
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, _ in candidates[:max_results]]
    
    def retrieve(self, query, k=3):
        """Retrieve documents with graph expansion"""
        # Step 1: Initial retrieval with BGE prefix
        prefixed_query = BGE_PREFIX + query
        query_embedding = self.model.encode([prefixed_query], convert_to_numpy=True)
        query_embedding = normalize(query_embedding, norm='l2')
        
        initial_results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=2,  # Get fewer initial results to expand
            include=["metadatas", "documents"]
        )
        
        seed_ids = initial_results["ids"][0]
        
        # Step 2: Graph expansion
        related_ids = self._get_related_documents(seed_ids, max_hops=2, max_results=k)
        
        # Step 3: Combine and deduplicate
        final_ids = list(dict.fromkeys(seed_ids + related_ids))[:k]
        
        # Step 4: Get full document details
        final_results = self.collection.get(
            ids=final_ids,
            include=["metadatas", "documents"]
        )
        
        return {
            "ids": final_results["ids"],
            "documents": final_results["documents"],
            "metadatas": final_results["metadatas"]
        }

class RAGEvaluator:
    """Evaluator for RAG systems"""
    
    def __init__(self, retriever):
        self.retriever = retriever
        self.results = []
    
    def load_test_queries(self):
        """Load test queries from file"""
        with open(TEST_QUERIES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def evaluate(self):
        """Run evaluation on all test queries"""
        test_queries = self.load_test_queries()
        logger.info(f"Evaluating {len(test_queries)} queries with {self.retriever.mode} retriever")
        
        precision_scores = []
        mrr_scores = []
        
        for i, test_query in enumerate(test_queries, 1):
            logger.info(f"[{i}/{len(test_queries)}] Query: {test_query['query'][:50]}...")
            
            # Retrieve documents
            results = self.retriever.retrieve(test_query["query"], k=3)
            retrieved_ids = results["ids"]
            relevant_ids = test_query["relevant_docs"]
            
            # Calculate Precision@3
            relevant_retrieved = len(set(retrieved_ids) & set(relevant_ids))
            precision = relevant_retrieved / 3
            
            # Calculate MRR
            mrr = 0.0
            for rank, doc_id in enumerate(retrieved_ids, 1):
                if doc_id in relevant_ids:
                    mrr = 1.0 / rank
                    break
            
            # Store results
            self.results.append({
                "query_id": test_query["id"],
                "query": test_query["query"],
                "category": test_query["category"],
                "retrieved_ids": retrieved_ids,
                "relevant_ids": relevant_ids,
                "precision": precision,
                "mrr": mrr
            })
            
            precision_scores.append(precision)
            mrr_scores.append(mrr)
        
        # Calculate averages
        avg_precision = np.mean(precision_scores)
        avg_mrr = np.mean(mrr_scores)
        
        return {
            "mode": self.retriever.mode,
            "avg_precision": avg_precision,
            "avg_mrr": avg_mrr,
            "total_queries": len(test_queries),
            "results": self.results
        }
    
    def save_results(self, results):
        """Save evaluation results to file"""
        Path(EVALUATION_RESULTS_DIR).mkdir(exist_ok=True)
        output_file = Path(EVALUATION_RESULTS_DIR) / f"{results['mode']}_results.json"
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_file}")

def run_evaluation():
    """Run complete evaluation for both baseline and enhanced systems"""
    
    logger.info("🔍 Starting RAG evaluation...")
    
    # Baseline evaluation (without BGE prefix)
    logger.info("\n" + "="*60)
    logger.info("BASELINE EVALUATION (No BGE prefix)")
    logger.info("="*60)
    
    baseline_retriever = BaseRAGRetriever(use_bge_prefix=False)
    baseline_evaluator = RAGEvaluator(baseline_retriever)
    baseline_results = baseline_evaluator.evaluate()
    baseline_evaluator.save_results(baseline_results)
    
    logger.info(f"Baseline Precision@3: {baseline_results['avg_precision']:.4f}")
    logger.info(f"Baseline MRR: {baseline_results['avg_mrr']:.4f}")
    
    # Graph RAG evaluation
    logger.info("\n" + "="*60)
    logger.info("GRAPH RAG EVALUATION")
    logger.info("="*60)
    
    graph_retriever = GraphRAGRetriever()
    graph_evaluator = RAGEvaluator(graph_retriever)
    graph_results = graph_evaluator.evaluate()
    graph_evaluator.save_results(graph_results)
    
    logger.info(f"Graph RAG Precision@3: {graph_results['avg_precision']:.4f}")
    logger.info(f"Graph RAG MRR: {graph_results['avg_mrr']:.4f}")
    
    # Calculate improvements
    precision_improvement = ((graph_results['avg_precision'] - baseline_results['avg_precision']) / 
                           baseline_results['avg_precision']) * 100
    mrr_improvement = ((graph_results['avg_mrr'] - baseline_results['avg_mrr']) / 
                      baseline_results['avg_mrr']) * 100
    
    logger.info("\n" + "="*60)
    logger.info("IMPROVEMENT ANALYSIS")
    logger.info("="*60)
    logger.info(f"Precision@3 improvement: {precision_improvement:+.2f}%")
    logger.info(f"MRR improvement: {mrr_improvement:+.2f}%")
    
    if precision_improvement >= 30 or mrr_improvement >= 30:
        logger.info("✅ TARGET ACHIEVED: >30% improvement!")
    else:
        logger.warning("⚠️ Target not achieved. Consider further enhancements.")
    
    return {
        "baseline": baseline_results,
        "graph_rag": graph_results,
        "improvements": {
            "precision": precision_improvement,
            "mrr": mrr_improvement
        }
    }

if __name__ == "__main__":
    run_evaluation()