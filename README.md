# Construction AI Assistant



###Main Idea
#Creating an AI assistant that helps builders, engineers, and private developers quickly find information about:

Building codes and regulations (SNiP, GOST, British Standart , EAC)
Construction technologies
Material characteristics
Calculations and formulas
Occupational safety
Typical errors and solutions

@Problem Statement
Based on practice, the construction documentation is fragmented, voluminous, and difficult to quickly find. Professionals spend a lot of time searching for the necessary information in various sources.

#Core Concepts
Key Features:
Semantic Search - search by the meaning of the query, not just keywords
Context-Aware Responses - responses taking into account the construction context
Source Citation - links to information sources (SNiP, GOST)
Multi-Domain Coverage - coverage of different areas of construction

#Use Cases

"What is the minimum wall thickness for a residential building?"
"Foundation Requirements for Heaving Soils"
"How to Calculate the Amount of Cement for M300 Concrete?"
"Electrical Safety Rules for Construction Sites"



##Dataset Concept
#Data Sources
1. Building Codes & Standards

SNiP 2.08.01-89 (Residential Buildings)
SNiP 3.03.01-87 (Load-Bearing and Enclosing Structures)
GOST for Building Materials
Safety Regulations
Britsh standard 2019

2. Construction Materials Database

Characteristics: concrete, brick, wood, metal
Technical parameters (strength, thermal conductivity, weight)
Application Areas
$Cost and Consumption & not yet

3. Technical Guides

Foundation Technologies
Roofing
Finishing Materials
Heating and Ventilation Systems

4. Common Issues & Solutions

Wall Cracks
Freezing Corners
Roof Leaks
Incorrect Calculations

#Data Structure Example
json{
"id": "doc_001",
"category": "standards",
"title": "SNiP 2.08.01-89 - Thickness of Load-Bearing Walls",
"content": "Minimum Thickness of Load-Bearing Walls...",
"metadata": {
"source": "SNiP 2.08.01-89",
"section": "3.2",
"keywords": ["walls", "thickness", "load-bearing structures"],
"relevance_score": 0.95
}
}
Dataset Size

Minimum: 50-100 documents (fragments)
Categories: 4-6 main sections



###System Architecture
Component Diagram
┌────────────────────────────────┐
│   User UI (Streamlit Web App)  │ 
└──────┬─────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  RAG Orchestrator (ConstructionRAG)  │
└──────┬──────┬────────────────────────┘
       │      │
       │      ▼
       │  ┌──────────────┐                         
       │  │     LLM      │ (Local Ollama 3b)         │
       │  └──────┬───────┘                           │
       │          ───────────────────────────────────
       ▼
┌──────────────┐      ┌─────────────────┐
│  Embeddings  │◄────►│  Vector Store   │
│   Service    │      │   (ChromaDB)    │
└──────────────┘      └─────────────────┘
Data Flow (RAG Pipeline)

User Query → "Minimum Thickness of Load-Bearing Walls..."
Query Embedding → Convert to vector
Vector Search → Find top-K similar documents (K=3-5)
Context Building → Combine query + retrieved docs
LLM Generation → Generate answer with context
Response → Formatted answer with sources





Technical Details
Technology Stack
#Core Components

Programming Language: Python 3.12+
Vector Database: ChromaDB (локальная, персистентная)
Embedding Model: sentence-transformers/paraphrase-multilingual-mpnet-base-v2 (для русского языка)
LLM : Claude API (Anthropic) или OpenAI GPT-4
UI Framework: Streamlit

#Libraries
pythonchromadb==0.4.22           # Vector database
sentence-transformers==2.3.1  # Embeddings
LLM          # Ollama client
streamlit==1.31.0          # UI
python-dotenv==1.0.0       # Environment variables

# Configuration
Model: paraphrase-multilingual-mpnet-base-v2
Vector Dimension: 768
Distance Metric: Distance
Chunk Size: 500-800 tokens
Overlap: 100 tokens



##Implementation Requirements
#Functional Requirements

User can input construction-related questions 
System retrieves relevant documents from knowledge base
LLM generates answers based on retrieved context
Responses include source citations (СНиП/ГОСТ references)
Support for follow-up questions in conversation

Non-Functional Requirements

Response Time: < 5 seconds per query
Accuracy: Retrieved docs must be relevant (>0.7 similarity)
Language: Primary Russian, fallback English
Scalability: Handle 100-500 documents initially
Persistence: Database state saved between sessions

Data Requirements

Minimum 50 annotated documents
Each document must have:

Clear title
Category/section
Source reference
Quality content (no duplicates)


Balanced coverage across categories


##Limitations & Constraints
Technical Limitations

Local Deployment Only 
Static Knowledge Base 
Context Window -  (~8K-100K)


Performance Constraints
Embedding generation: ~0.1-0.5 сек на документ
LLM calls: low