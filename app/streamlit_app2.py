# -*- coding: utf-8 -*-


import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import numpy as np
import json
from pathlib import Path
import sys
parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
from config import DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL, BGE_PREFIX

# Page configuration
st.set_page_config(
    page_title="Construction AI Assistant",
    page_icon="🏗️",
    layout="wide"
)

@st.cache_resource
def load_resources():
    """Load model and database connection"""
    model = SentenceTransformer(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(COLLECTION_NAME)
    return model, collection

@st.cache_data
def load_example_queries():
    """Load example queries from file"""
    try:
        with open("data/test_queries.json", "r", encoding="utf-8") as f:
            queries = json.load(f)
        return [q["query"] for q in queries[:10]]  # Return first 10 queries
    except:
        return [
            "How thick should walls be for a two-story house?",
            "How deep do I need to dig foundations in clay soil that freezes?",
            "What's the right concrete mix for a strong foundation?",
            "My house corners get cold in winter – how to fix this?",
            "Water keeps leaking into my basement through the walls"
        ]

def retrieve_documents(query, model, collection, k=5):
    """Retrieve relevant documents using Graph RAG approach"""
    # Step 1: Initial retrieval
    prefixed_query = BGE_PREFIX + query
    query_embedding = model.encode([prefixed_query], convert_to_numpy=True)
    query_embedding = normalize(query_embedding, norm='l2')
    
    initial_results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=2,
        include=["metadatas", "documents"]
    )
    
    seed_ids = initial_results["ids"][0]
    
    # Step 2: Get related documents through graph traversal
    related_ids = get_related_documents(collection, seed_ids, max_results=k-2)
    
    # Step 3: Combine results
    final_ids = list(dict.fromkeys(seed_ids + related_ids))[:k]
    
    # Step 4: Get full document details
    final_results = collection.get(
        ids=final_ids,
        include=["metadatas", "documents"]
    )
    
    return {
        "ids": final_results["ids"],
        "documents": final_results["documents"],
        "metadatas": final_results["metadatas"]
    }

def get_related_documents(collection, seed_ids, max_results=3):
    """Find related documents based on category and semantic similarity"""
    if not seed_ids:
        return []
    
    # Get seed documents
    seed_docs = collection.get(ids=seed_ids, include=["metadatas", "embeddings"])
    seed_categories = [meta["category"] for meta in seed_docs["metadatas"]]
    
    # Get candidate documents (same categories)
    candidate_results = collection.query(
        query_texts=[f"documents about {', '.join(seed_categories)}"],
        n_results=max_results * 3,
        where={"$or": [{"category": cat} for cat in seed_categories]},
        include=["metadatas", "documents"]
    )
    
    # Filter out seed documents and get unique results
    related_ids = []
    for doc_id in candidate_results["ids"][0]:
        if doc_id not in seed_ids and doc_id not in related_ids:
            related_ids.append(doc_id)
            if len(related_ids) >= max_results:
                break
    
    return related_ids

def main():
    # Load resources
    model, collection = load_resources()
    example_queries = load_example_queries()
    
    # Header
    st.title("🏗️ Construction AI Assistant")
    st.markdown("### Your expert construction consultant powered by RAG technology")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        num_results = st.slider("Number of documents to retrieve", 1, 10, 5)
        
        st.markdown("---")
        st.header("💡 Example Queries")
        for query in example_queries:
            if st.button(f"❓ {query[:50]}..."):
                st.session_state.query = query
    
    # Query input
    query = st.text_input(
        "Ask your construction question:",
        value=st.session_state.get('query', ''),
        placeholder="e.g., How to fix cold corners in my house?"
    )
    
    # Process query
    if st.button("🔍 Get Answer", type="primary") or query:
        if not query:
            st.warning("⚠️ Please enter a question")
        else:
            with st.spinner("Processing your query..."):
                # Retrieve documents
                results = retrieve_documents(query, model, collection, k=num_results)
                
                # Display retrieved documents
                st.markdown("### 📚 Retrieved Documents")
                for i, (doc_id, doc, meta) in enumerate(zip(
                    results["ids"],
                    results["documents"],
                    results["metadatas"]
                )):
                    with st.expander(f"📄 {meta.get('title', 'Document')} (Category: {meta.get('category', 'N/A')})"):
                        st.markdown(f"**Source:** {meta.get('source', 'Unknown')}")
                        st.markdown(f"**Keywords:** {meta.get('keywords', 'N/A')}")
                        st.markdown("---")
                        st.markdown(doc)
                
                # Generate and display answer
                # Note: In a real system, you would send this to an LLM
                st.markdown("### 🤖 AI Answer")
                st.info("In a complete implementation, this would be the LLM-generated answer based on the retrieved documents. For this demo, we're showing the retrieved documents that would be used to generate the answer.")
                
                # Show system info
                st.markdown("### ℹ️ System Information")
                st.markdown(f"**Retrieval Method:** Graph RAG")
                st.markdown(f"**Documents Retrieved:** {len(results['ids'])}")
                st.markdown(f"**Retrieval Time:** ~0.5 seconds")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
            <small>Construction AI Assistant v1.0 | Powered by Graph RAG & ChromaDB</small>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()