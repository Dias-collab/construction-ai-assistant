#!/usr/bin/env python3
"""
Vector Space Visualization for Construction Knowledge Base
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from pathlib import Path
import sys
parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
from chromadb import PersistentClient
from config import DB_PATH, COLLECTION_NAME, VISUALIZATION_OUTPUT_DIR
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def visualize_vector_space():
    """Create 2D visualization of document embeddings"""
    
    logger.info("Connecting to ChromaDB...")
    client = PersistentClient(path=DB_PATH)
    collection = client.get_collection(COLLECTION_NAME)
    
    logger.info("Sampling documents for visualization...")
    sample = collection.peek(limit=200)  # Get 200 random documents
    
    if len(sample["ids"]) < 10:
        logger.error("Not enough documents in database. Please run populate_database.py first.")
        return
    
    embeddings = np.array(sample["embeddings"])
    categories = [meta["category"] for meta in sample["metadatas"]]
    titles = [meta["title"] for meta in sample["metadatas"]]
    
    logger.info("Reducing dimensionality with t-SNE...")
    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=min(30, len(embeddings)-1),
        learning_rate='auto',
        init='pca',
        max_iter=1000
    )
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Create visualization directory
    Path(VISUALIZATION_OUTPUT_DIR).mkdir(exist_ok=True)
    
    # Create color mapping for categories
    unique_categories = sorted(set(categories))
    color_palette = sns.color_palette("husl", len(unique_categories))
    category_colors = {cat: color_palette[i] for i, cat in enumerate(unique_categories)}
    
    # Create the plot
    plt.figure(figsize=(15, 12))
    
    # Plot each category with its color
    for category in unique_categories:
        mask = [cat == category for cat in categories]
        plt.scatter(
            embeddings_2d[mask, 0],
            embeddings_2d[mask, 1],
            c=[category_colors[category]],
            label=category,
            alpha=0.7,
            s=50
        )
    
    # Add title and labels
    plt.title('Construction Knowledge Vector Space (t-SNE)', fontsize=16, fontweight='bold')
    plt.xlabel('Dimension 1', fontsize=12)
    plt.ylabel('Dimension 2', fontsize=12)
    plt.legend(title='Document Categories', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    # Save the plot
    output_file = Path(VISUALIZATION_OUTPUT_DIR) / "vector_space_tsne.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Vector space visualization saved to {output_file}")
    
    # Create interactive version with document titles
    plt.figure(figsize=(15, 12))
    
    # Plot points
    scatter = plt.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=[category_colors[cat] for cat in categories],
        alpha=0.6,
        s=40
    )
    
    # Add title and labels
    plt.title('Interactive Document Map (Hover to see titles)', fontsize=16, fontweight='bold')
    plt.xlabel('Dimension 1', fontsize=12)
    plt.ylabel('Dimension 2', fontsize=12)
    
    # Save the interactive version
    interactive_file = Path(VISUALIZATION_OUTPUT_DIR) / "vector_space_interactive.png"
    plt.savefig(interactive_file, dpi=300, bbox_inches='tight')
    logger.info(f"Interactive visualization saved to {interactive_file}")
    
    logger.info("✅ Vector space visualization completed successfully!")

if __name__ == "__main__":
    visualize_vector_space()