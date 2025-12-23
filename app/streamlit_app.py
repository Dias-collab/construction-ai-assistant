#!/usr/bin/env python3
"""
Construction AI Assistant - Streamlit UI
RAG-based chatbot for construction queries
"""

import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import os
from typing import List, Dict

# Try to load .env if it exists (optional)
try:
    from dotenv import load_dotenv
    load_dotenv()
except:
    pass  # .env is optional, Ollama works without it

# Page configuration
st.set_page_config(
    page_title="Construction AI Assistant",
    page_icon="🏗️",
    layout="wide"
)


class ConstructionRAG:
    """RAG system for construction queries."""
    
    def __init__(self):
        """Initialize RAG components."""
        self._init_database()
        self._init_embedding_model()
        self._init_llm_client()
    
    def _init_database(self):
        """Initialize ChromaDB connection."""
        try:
            self.chroma_client = chromadb.PersistentClient(
                path="./chroma_db"
            )
            self.collection = self.chroma_client.get_collection(
                name="construction_docs"
            )
            st.sidebar.success("✅ Database connected")
        except Exception as e:
            st.sidebar.error(f"❌ Database error: {e}")
            self.collection = None
    
    def _init_embedding_model(self):
        """Initialize embedding model."""
        try:
            self.embedding_model = SentenceTransformer(
                'paraphrase-multilingual-mpnet-base-v2'
            )
            st.sidebar.success("✅ Embedding model loaded")
        except Exception as e:
            st.sidebar.error(f"❌ Model error: {e}")
            self.embedding_model = None
    
    def _init_llm_client(self):
        """Initialize LLM client (Ollama)."""
        # Try Ollama first (local)
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            if response.status_code == 200:
                self.llm_client = "ollama"
                self.ollama_model = "llama3.2:3b"
                st.sidebar.success("✅ Ollama (local model)")
                return
        except:
            pass
        
        st.sidebar.warning("⚠️ LLM not connected")
        st.sidebar.info("Install Ollama or add ANTHROPIC_API_KEY")
        self.llm_client = None
    
    def retrieve_documents(self, query: str, n_results: int = 3) -> List[Dict]:
        """Retrieve relevant documents from vector database."""
        if not self.collection or not self.embedding_model:
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query]).tolist()
            
            # Search in database
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=n_results
            )
            
            # Format results
            documents = []
            for i in range(len(results['documents'][0])):
                documents.append({
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })
            
            return documents
            
        except Exception as e:
            st.error(f"Search error: {e}")
            return []
    
    def generate_answer(self, query: str, documents: List[Dict]) -> str:
        """Generate answer using LLM with retrieved context."""
        if not self.llm_client:
            return "❌ LLM client not initialized. Install Ollama or add ANTHROPIC_API_KEY."
        
        # Build context from retrieved documents
        context = "\n\n---\n\n".join([
            f"Document {i+1} (category: {doc['metadata'].get('category', 'N/A')}):\n"
            f"Title: {doc['metadata'].get('title', 'N/A')}\n"
            f"Source: {doc['metadata'].get('source', 'N/A')}\n\n"
            f"{doc['content']}"
            for i, doc in enumerate(documents)
        ])
        
        # Create prompt
        prompt = f"""You are a construction expert consultant. Use the provided context to answer the user's question.

CONTEXT FROM KNOWLEDGE BASE:
{context}

USER QUESTION:
{query}

INSTRUCTIONS:
1. Use information from the context to form an accurate answer
2. Always reference sources (building codes, standards) when available
3. If the context doesn't contain a complete answer, state this honestly
4. Use professional terminology but explain clearly
5. Add practical recommendations when helpful
6. Provide a structured and useful response

ANSWER:"""
        
        try:
            # Use Ollama (local)
            if self.llm_client == "ollama":
                import requests
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "num_predict": 2000,
                            "temperature": 0.7
                        }
                    },
                    timeout=60
                )
                data = response.json()
                return data.get('response', 'Generation error')
            
            # Use Anthropic Claude (currently disabled in this version)
            else:
                return "❌ Anthropic support not implemented in this version"
            
        except Exception as e:
            return f"❌ Answer generation error: {e}"


def main():
    """Main Streamlit app."""
    
    # Header
    st.title("🏗️ Construction AI Assistant")
    st.markdown("### Smart construction assistant powered by RAG")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Number of documents to retrieve
        n_results = st.slider(
            "Number of documents to retrieve",
            min_value=1,
            max_value=5,
            value=3
        )
        
        st.markdown("---")
        st.header("📊 System Status")
    
    # Initialize RAG system
    if 'rag' not in st.session_state:
        with st.spinner("Loading system..."):
            st.session_state.rag = ConstructionRAG()
    
    rag = st.session_state.rag
    
    # Display collection stats
    if rag.collection:
        count = rag.collection.count()
        st.sidebar.info(f"📚 Documents in database: {count}")
    
    # Main interface
    st.markdown("---")
    
    # Example queries
    st.markdown("### 💡 Example questions:")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        if st.button("🧱 Wall Thickness"):
            st.session_state.query = "What should be the thickness of load-bearing walls?"
    
    with col2:
        if st.button("🏠 Foundation"):
            st.session_state.query = "How to choose a foundation for a house?"
    
    with col3:
        if st.button("🔨 Concrete M300"):
            st.session_state.query = "How to calculate cement quantity for concrete?"
            
    with col4:
        if st.button("🧱 Wall Issue"):
            st.session_state.query = "What to do if cracks appear in the walls?"

    with col5:
        if st.button("⚠️ Electrical Safety"):
            st.session_state.query = "Electrical Safety Rules for Construction Sites"
    
    # Query input
    query = st.text_input(
        "Enter your question:",
        value=st.session_state.get('query', ''),
        placeholder="For example: What are the requirements for foundations on expansive soils?"
    )
    
    # Process query
    if st.button("🔍 Find Answer", type="primary") or query:
        if not query:
            st.warning("⚠️ Please enter a question")
        else:
            # Show processing
            with st.spinner("Processing request..."):
                
                # Step 1: Retrieve documents
                st.markdown("### 📚 Searching knowledge base...")
                documents = rag.retrieve_documents(query, n_results)
                
                if not documents:
                    st.error("❌ Could not find relevant documents")
                else:
                    # Show retrieved documents
                    with st.expander(f"✅ Found {len(documents)} relevant documents", expanded=False):
                        for i, doc in enumerate(documents, 1):
                            distance = doc['distance']
                            st.markdown(f"**{i}. {doc['metadata'].get('title', 'N/A')}**")
                            st.markdown(f"*Category: {doc['metadata'].get('category', 'N/A')} | "
                                      f"Distance: {distance:.3f}*")
                            st.markdown(f"```\n{doc['content'][:300]}...\n```")
                            st.markdown("---")
                    
                    # Step 2: Generate answer
                    st.markdown("### 🤖 Generating answer...")
                    answer = rag.generate_answer(query, documents)
                    
                    # Display answer
                    st.markdown("### ✅ Answer:")
                    st.markdown(answer)
                    
                    # Show sources
                    st.markdown("### 📖 Sources:")
                    sources = set()
                    for doc in documents:
                        source = doc['metadata'].get('source', 'Internal knowledge base')
                        sources.add(source)
                    
                    for source in sources:
                        st.markdown(f"- {source}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
            <small>Construction AI Assistant v1.0 | Powered by RAG & ChromaDB</small>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()