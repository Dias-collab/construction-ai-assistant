#!/usr/bin/env python3
"""
Test script to verify all RAG components are working correctly.
Run this before creating the video demonstration.
"""

import sys
import os
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_imports():
    """Test 1: Check all required packages are installed."""
    logger.info("=" * 60)
    logger.info("TEST 1: Checking package imports...")
    logger.info("=" * 60)
    
    required_packages = [
        ('chromadb', 'ChromaDB'),
        ('sentence_transformers', 'Sentence Transformers'),
        ('anthropic', 'Anthropic Claude'),
        ('streamlit', 'Streamlit'),
        ('dotenv', 'Python Dotenv'),
    ]
    
    all_passed = True
    for package, name in required_packages:
        try:
            __import__(package)
            logger.info(f"✅ {name} - OK")
        except ImportError:
            logger.error(f"❌ {name} - NOT INSTALLED")
            logger.error(f"   Install with: pip install {package}")
            all_passed = False
    
    return all_passed


def test_database():
    logger.info("\n" + "=" * 60)
    logger.info("TEST 2: Testing ChromaDB connection...")
    logger.info("=" * 60)

    try:
        import chromadb

        client = chromadb.PersistentClient(
            path="./chroma_db"
        )

        collection = client.get_collection("construction_docs")
        count = collection.count()

        logger.info(f"✅ ChromaDB connection - OK")
        logger.info(f"✅ Collection 'construction_docs' found")
        logger.info(f"✅ Documents in database: {count}")

        if count == 0:
            logger.warning("⚠️  Database is empty! Run populate_database.py first")
            return False

        return True

    except Exception as e:
        logger.error(f"❌ ChromaDB error: {e}")
        return False


def test_embeddings():
    """Test 3: Check embedding model."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 3: Testing embedding model...")
    logger.info("=" * 60)
    
    try:
        from sentence_transformers import SentenceTransformer
        
        logger.info("Loading model (this may take a moment)...")
        model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
        
        # Test encoding
        test_text = "Какая толщина стены нужна для дома?"
        embedding = model.encode([test_text])
        
        logger.info(f"✅ Embedding model loaded - OK")
        logger.info(f"✅ Vector dimension: {embedding.shape[1]}")
        logger.info(f"✅ Test embedding created successfully")
        
        if embedding.shape[1] != 768:
            logger.warning(f"⚠️  Expected 768 dimensions, got {embedding.shape[1]}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Embedding error: {e}")
        return False


def test_llm_client():
    """Test 4: Check LLM API connection."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 4: Testing LLM client...")
    logger.info("=" * 60)
    
    # First check if Ollama is available (local)
    logger.info("Checking for Ollama (local LLM)...")
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            data = response.json()
            models = [m['name'] for m in data.get('models', [])]
            logger.info("✅ Ollama is running!")
            logger.info(f"✅ Available models: {', '.join(models) if models else 'none'}")
            
            if not models:
                logger.warning("⚠️  No models installed. Run: ollama pull llama3.2:3b")
                return False
            
            # Test generation
            logger.info("Testing generation with Ollama...")
            test_response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": models[0],
                    "prompt": "Say 'Hello' in one word.",
                    "stream": False
                },
                timeout=30
            )
            
            if test_response.status_code == 200:
                result = test_response.json()
                logger.info(f"✅ Ollama generation works!")
                logger.info(f"✅ Test response: {result.get('response', '')[:50]}")
                return True
    except Exception as e:
        logger.info(f"⚠️  Ollama not available: {e}")
    
    # Check for Anthropic API key
    logger.info("\nChecking for Anthropic API (Claude)...")
    try:
        import anthropic
        
        # Try to load from .env if it exists
        api_key = os.getenv("ANTHROPIC_API_KEY")
        
        if not api_key:
            logger.warning("⚠️  ANTHROPIC_API_KEY not found")
            logger.info("\n💡 To use cloud API:")
            logger.info("   1. Get key: https://console.anthropic.com/settings/keys")
            logger.info("   2. Create .env file with: ANTHROPIC_API_KEY=your_key")
            logger.info("\n💡 To use local LLM:")
            logger.info("   1. Install Ollama: https://ollama.com/download")
            logger.info("   2. Run: ollama pull llama3.2:3b")
            return False
        
        logger.info("✅ API key found")
        
        # Test API call
        client = anthropic.Anthropic(api_key=api_key)
        
        logger.info("Making test API call...")
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=50,
            messages=[
                {"role": "user", "content": "Say 'Hello' in one word."}
            ]
        )
        
        response = message.content[0].text
        logger.info(f"✅ Anthropic API connection - OK")
        logger.info(f"✅ Test response: {response}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Anthropic API error: {e}")
        logger.info("\n💡 Use Ollama instead (free and local):")

        return False


def test_rag_pipeline():
    """Test 5: Check complete RAG pipeline."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 5: Testing complete RAG pipeline...")
    logger.info("=" * 60)
    
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
        
        # Initialize components
        logger.info("1. Initializing components...")
        
        client = chromadb.PersistentClient(
            path="./chroma_db"
            )
        collection = client.get_collection("construction_docs")
        
        model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
        
        logger.info("✅ Database and embeddings initialized")
        
        # Test query
        query = "Какая минимальная толщина несущих стен?"
        logger.info(f"\n2. Test query: '{query}'")
        
        # Retrieve documents
        logger.info("3. Retrieving documents...")
        query_embedding = model.encode([query]).tolist()
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=3
        )
        
        logger.info(f"✅ Retrieved {len(results['documents'][0])} documents")
        
        for i, doc in enumerate(results['documents'][0], 1):
            logger.info(f"   - Document {i}: {doc[:100]}...")
        
        # Check for LLM
        logger.info("\n4. Checking LLM availability...")
        
        llm_available = False
        llm_type = None
        
        # Try Ollama first
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            if response.status_code == 200:
                data = response.json()
                models = [m['name'] for m in data.get('models', [])]
                if models:
                    llm_available = True
                    llm_type = "ollama"
                    logger.info(f"✅ Using Ollama with model: {models[0]}")
        except:
            pass
        
        # Try Anthropic if Ollama not available
        if not llm_available:
            try:
                import anthropic
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if api_key:
                    llm_available = True
                    llm_type = "anthropic"
                    logger.info("✅ Using Anthropic Claude API")
            except:
                pass
        
        if not llm_available:
            logger.warning("⚠️  No LLM available. Install Ollama or add ANTHROPIC_API_KEY")
            logger.info("✅ RAG retrieval works, but skipping generation test")
            return True  # Still pass if retrieval works
        
        # Generate response
        logger.info("\n5. Generating answer with LLM...")
        
        context = "\n\n".join([
            f"Документ {i+1}:\n{doc}"
            for i, doc in enumerate(results['documents'][0])
        ])
        
        prompt = f"""Используй контекст для ответа на вопрос.

КОНТЕКСТ:
{context}

ВОПРОС: {query}

Ответь кратко и точно:"""
        
        answer = None
        
        if llm_type == "ollama":
            import requests
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": models[0],
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": 300}
                },
                timeout=60
            )
            data = response.json()
            answer = data.get('response', '')
        
        elif llm_type == "anthropic":
            import anthropic
            client_llm = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            message = client_llm.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}]
            )
            answer = message.content[0].text
        
        if answer:
            logger.info(f"✅ Answer generated successfully")
            logger.info(f"\nОТВЕТ:\n{answer}\n")
            logger.info("✅ RAG pipeline test PASSED")
            return True
        else:
            logger.warning("⚠️  No answer generated")
            return False
        
    except Exception as e:
        logger.error(f"❌ RAG pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_file():
    """Test 6: Check data file exists."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 6: Checking data file...")
    logger.info("=" * 60)
    
    data_file = Path("data/sample_construction_data.json")
    
    if data_file.exists():
        logger.info(f"✅ Data file found: {data_file}")
        
        import json
        try:
            with open(data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.info(f"✅ Valid JSON with {len(data)} entries")
            
            if len(data) < 10:
                logger.warning(f"⚠️  Only {len(data)} entries. Consider adding more")
            
            return True
            
        except json.JSONDecodeError as e:
            logger.error(f"❌ Invalid JSON: {e}")
            return False
    else:
        logger.error(f"❌ Data file not found: {data_file}")
        logger.error("   Create the file from the sample dataset")
        return False


def main():
    """Run all tests."""
    logger.info("\n" + "🔍" * 30)
    logger.info("CONSTRUCTION AI ASSISTANT - COMPONENT TESTING")
    logger.info("🔍" * 30 + "\n")
    
    tests = [
        ("Package Imports", test_imports),
        ("Data File", test_data_file),
        ("ChromaDB", test_database),
        ("Embeddings", test_embeddings),
        ("LLM Client", test_llm_client),
        ("RAG Pipeline", test_rag_pipeline),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            passed = test_func()
            results[test_name] = passed
        except Exception as e:
            logger.error(f"\n❌ Test '{test_name}' crashed: {e}")
            results[test_name] = False
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        logger.info(f"{test_name:.<30} {status}")
    
    logger.info("=" * 60)
    logger.info(f"Total: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        logger.info("\n🎉 ALL TESTS PASSED! System is ready for demo.")
        logger.info("You can now run: streamlit run app/streamlit_app.py")
        return 0
    else:
        logger.warning(f"\n⚠️  {total_tests - passed_tests} test(s) failed.")
        logger.warning("Please fix the issues before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())