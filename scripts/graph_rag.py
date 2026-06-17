#!/usr/bin/env python3
"""
Knowledge Graph Visualization for Construction Documents
"""

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from pathlib import Path
import sys
parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
from chromadb import PersistentClient
from config import DB_PATH, COLLECTION_NAME, VISUALIZATION_OUTPUT_DIR
import logging
from sklearn.preprocessing import normalize

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def build_and_visualize_knowledge_graph():
    """Build and visualize knowledge graph of document relationships"""
    
    logger.info("Connecting to ChromaDB...")
    client = PersistentClient(path=DB_PATH)
    collection = client.get_collection(COLLECTION_NAME)
    
    logger.info("Fetching documents for graph construction...")
    all_docs = collection.get(include=["embeddings", "metadatas", "documents"])
    doc_ids = all_docs["ids"]
    embeddings = np.array(all_docs["embeddings"])
    categories = [meta["category"] for meta in all_docs["metadatas"]]
    titles = [meta["title"] for meta in all_docs["metadatas"]]
    
    if len(doc_ids) < 10:
        logger.error("Not enough documents for meaningful graph. Please add more documents.")
        return
    
    logger.info("Normalizing embeddings for cosine similarity...")
    embeddings = normalize(embeddings, norm='l2')
    
    logger.info("Calculating document similarity matrix...")
    similarity_matrix = np.dot(embeddings, embeddings.T)
    
    # Create knowledge graph
    G = nx.Graph()
    
    # Add nodes
    for i, doc_id in enumerate(doc_ids):
        G.add_node(
            doc_id,
            title=titles[i],
            category=categories[i],
            size=similarity_matrix[i].sum()  # Node size based on connectivity
        )
    
    # Add edges (relationships)
    logger.info("Creating document relationships...")
    edge_count = 0
    for i in range(len(doc_ids)):
        for j in range(i + 1, len(doc_ids)):
            similarity = similarity_matrix[i][j]
            
            # Create edge if similar enough or same category
            if similarity > 0.35 or categories[i] == categories[j]:
                G.add_edge(
                    doc_ids[i],
                    doc_ids[j],
                    weight=similarity,
                    type="semantic" if similarity > 0.35 else "category"
                )
                edge_count += 1
    
    logger.info(f"Created knowledge graph with {len(G.nodes)} nodes and {edge_count} edges")
    
    # Create visualization
    Path(VISUALIZATION_OUTPUT_DIR).mkdir(exist_ok=True)
    
    logger.info("Generating graph layout...")
    # Use spring layout for better visualization
    pos = nx.spring_layout(G, k=1/np.sqrt(len(G.nodes())), iterations=50, seed=42)
    
    plt.figure(figsize=(20, 15))
    
    # Define node colors by category
    category_colors = {
        "standards": "#FF6B6B",
        "materials": "#4ECDC4",
        "guides": "#45B7D1",
        "problems": "#96CEB4",
        "safety": "#FECA57",
        "calculations": "#D4A5A5",
        "unknown": "#999999"
    }
    
    # Draw nodes with size based on connectivity
    node_sizes = [G.nodes[node]["size"] * 100 + 100 for node in G.nodes()]
    node_colors = [category_colors.get(G.nodes[node]["category"], "#999999") for node in G.nodes()]
    
    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_sizes,
        node_color=node_colors,
        alpha=0.8,
        edgecolors='white'
    )
    
    # Draw edges with thickness based on similarity
    edge_weights = [G[u][v]['weight'] * 2 for u, v in G.edges()]
    nx.draw_networkx_edges(
        G,
        pos,
        width=edge_weights,
        alpha=0.4,
        edge_color='gray'
    )
    
    # Draw labels for important nodes (largest 20)
    sorted_nodes = sorted(G.nodes(), key=lambda x: G.nodes[x]["size"], reverse=True)
    top_nodes = sorted_nodes[:20]
    
    labels = {node: G.nodes[node]["title"][:20] + "..." for node in top_nodes}
    nx.draw_networkx_labels(
        G,
        pos,
        labels,
        font_size=8,
        font_weight='bold'
    )
    
    # Create legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, 
                  markersize=10, label=category)
        for category, color in category_colors.items()
    ]
    
    plt.legend(
        handles=legend_elements,
        title='Document Categories',
        bbox_to_anchor=(1.05, 1),
        loc='upper left'
    )
    
    plt.title('Construction Knowledge Graph', fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    
    # Save the visualization
    output_file = Path(VISUALIZATION_OUTPUT_DIR) / "knowledge_graph.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Knowledge graph visualization saved to {output_file}")
    
    # Create a simplified version for reports
    plt.figure(figsize=(12, 12))
    nx.draw(
        G,
        pos,
        node_color=node_colors,
        node_size=50,
        alpha=0.6,
        edge_color='gray',
        width=0.5
    )
    plt.title('Simplified Knowledge Graph', fontsize=14)
    plt.axis('off')
    
    simplified_file = Path(VISUALIZATION_OUTPUT_DIR) / "knowledge_graph_simplified.png"
    plt.savefig(simplified_file, dpi=300, bbox_inches='tight')
    logger.info(f"Simplified graph saved to {simplified_file}")
    
    logger.info("✅ Knowledge graph visualization completed successfully!")

if __name__ == "__main__":
    build_and_visualize_knowledge_graph()