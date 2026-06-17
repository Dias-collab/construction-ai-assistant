# RAG System Evaluation and Enhancement Report

**Project:** Construction AI Assistant  
**Author:** [Your Name]  
**Date:** December 22, 2025  
**Version:** 1.0

---

## 📊 Executive Summary

This report documents the evaluation and enhancement of the RAG (Retrieval-Augmented Generation) subsystem for the Construction AI Assistant. The focus is on improving retrieval accuracy and answer quality through systematic measurement and iterative improvements.

**Key Results:**
- Baseline Retrieval Precision: [To be measured]
- Enhanced Retrieval Precision: [To be measured]
- Improvement: [To be calculated] %

---

## 1. Metrics Selection and Rationale

### 1.1 Why Metrics Matter

For the Construction AI Assistant, the quality of RAG directly impacts:
- **User Trust**: Construction professionals need accurate, verifiable information
- **Safety**: Incorrect building codes or calculations could have serious consequences
- **Efficiency**: Users need relevant answers quickly without wading through irrelevant results
- **Business Value**: Better answers = higher user satisfaction = more adoption

### 1.2 Candidate Metrics

We evaluated multiple metrics for RAG system assessment:

| Metric | Description | Pros | Cons | Business Value |
|--------|-------------|------|------|----------------|
| **Retrieval Precision@K** | % of retrieved docs that are relevant | Direct measure of quality | Requires manual labeling | ⭐⭐⭐⭐⭐ |
| **Retrieval Recall@K** | % of relevant docs that were retrieved | Shows coverage | Less critical for top-K | ⭐⭐⭐ |
| **MRR (Mean Reciprocal Rank)** | Position of first relevant doc | Important for UX | Doesn't consider all results | ⭐⭐⭐⭐ |
| **NDCG (Normalized DCG)** | Ranking quality with positions | Sophisticated | Complex to interpret | ⭐⭐⭐⭐ |
| **Answer Accuracy** | Correctness of final LLM answer | Ultimate goal | Hard to automate | ⭐⭐⭐⭐⭐ |
| **Context Relevance** | Relevance of retrieved context | Measures RAG directly | Subjective | ⭐⭐⭐⭐ |
| **Response Latency** | Time to generate answer | UX critical | Varies by hardware | ⭐⭐⭐ |

### 1.3 Selected Primary Metrics

After analysis, we selected **two primary metrics**:

#### **Primary Metric 1: Retrieval Precision@3**

**Definition:** Percentage of top-3 retrieved documents that are actually relevant to the query.

**Formula:** 
```
Precision@3 = (Number of Relevant Docs in Top-3) / 3
```

**Why This Metric:**
- ✅ Directly measures retrieval quality
- ✅ Top-3 results go into LLM context (most important)
- ✅ Easy to measure and understand
- ✅ Actionable: improvements directly visible
- ✅ Business critical: higher precision = better answers

**Target:** Increase from baseline by **30%+**

#### **Primary Metric 2: Mean Reciprocal Rank (MRR)**

**Definition:** Average of reciprocal ranks of the first relevant document.

**Formula:**
```
MRR = (1/N) × Σ(1/rank_i)
where rank_i is position of first relevant doc for query i
```

**Why This Metric:**
- ✅ Measures if THE BEST document is ranked high
- ✅ User experience: first result matters most
- ✅ Single number, easy to track
- ✅ Industry standard for search quality

**Target:** Increase from baseline by **30%+**

### 1.4 Secondary Metrics (for monitoring)

- **Answer Correctness**: Manual evaluation on 10 test queries
- **Average Retrieval Time**: Performance monitoring
- **Context Utilization**: How much retrieved context is used in answer

---

## 2. Baseline Measurement Setup

### 2.1 Test Query Set

We created a **gold standard test set** of 20 construction queries with manually labeled relevant documents:

**Categories:**
1. Building Codes & Standards (5 queries)
2. Material Properties (5 queries)
3. Calculations & Formulas (5 queries)
4. Common Problems & Solutions (5 queries)

**Example Test Queries:**

| ID | Query | Category | Relevant Doc IDs |
|----|-------|----------|------------------|
| Q1 | Какая минимальная толщина несущих стен? | Standards | snip_001 |
| Q2 | Требования к фундаменту на пучинистых грунтах | Standards | snip_002 |
| Q3 | Характеристики бетона М300 | Materials | material_001 |
| Q4 | Как рассчитать цемент для бетона? | Calculations | calc_001 |
| Q5 | Что делать если появились трещины в стенах? | Problems | problem_001 |
| ... | ... | ... | ... |

*Full test set in `tests/test_queries.json`*

### 2.2 Evaluation Methodology

**Process:**
1. Run each test query through RAG retrieval
2. Get top-3 documents
3. Compare with gold standard labels
4. Calculate Precision@3 and MRR
5. Aggregate across all queries

**Tools:**
- Automated evaluation script: `scripts/evaluate_rag.py`
- Results stored in: `results/baseline_metrics.json`

---

## 3. Baseline Results

### 3.1 System Configuration (Baseline)

**Embedding Model:** `paraphrase-multilingual-mpnet-base-v2`
- Dimension: 768
- Language: Multilingual (Russian support)

**Vector Database:** ChromaDB
- Distance metric: Cosine similarity
- No re-ranking
- No query preprocessing

**Retrieval Settings:**
- Top-K: 3 documents
- No filtering
- Direct similarity search

### 3.2 Baseline Metrics (Before Enhancement)

**Date Measured:** [To be filled after running evaluation]

| Metric | Value | Details |
|--------|-------|---------|
| **Precision@3** | [TBD] % | Average across 20 queries |
| **MRR** | [TBD] | Mean Reciprocal Rank |
| **Avg. Retrieval Time** | [TBD] ms | Performance baseline |

**Per-Category Breakdown:**

| Category | Precision@3 | MRR | Notes |
|----------|-------------|-----|-------|
| Standards | [TBD] % | [TBD] | Building codes queries |
| Materials | [TBD] % | [TBD] | Material properties |
| Calculations | [TBD] % | [TBD] | Formula queries |
| Problems | [TBD] % | [TBD] | Troubleshooting |

### 3.3 Baseline Analysis

**Observations:**
- [To be filled after evaluation]
- [Common failure patterns]
- [Strengths and weaknesses]

**Example Failed Queries:**
- [Query that performed poorly]
- [Why it failed]

---

## 4. Enhancement Strategy

### 4.1 Root Cause Analysis

Based on baseline results, we identified key improvement opportunities:

**Problem 1: Query-Document Vocabulary Mismatch**
- User queries use colloquial terms: "стены", "толщина"
- Documents use formal terms: "несущие конструкции", "минимальная толщина"
- **Impact:** Relevant docs get low similarity scores

**Problem 2: No Semantic Query Expansion**
- Single query vector limits search space
- Synonyms and related terms not captured
- **Impact:** Missing relevant documents with different wording

**Problem 3: No Re-ranking**
- Pure vector similarity doesn't consider:
  - Keyword matches
  - Document structure (titles, sources)
  - Document category relevance
- **Impact:** Suboptimal ranking of retrieved docs

### 4.2 Selected Enhancements

We will implement **3 improvements** in sequence:

#### **Enhancement 1: Query Preprocessing & Expansion**

**Technique:** Expand user query with synonyms and related terms

**Implementation:**
```python
def expand_query(query):
    # Add construction-specific synonyms
    synonyms = {
        "стена": ["несущая конструкция", "кладка", "ограждение"],
        "фундамент": ["основание", "базис", "подошва"],
        "бетон": ["бетонная смесь", "раствор"],
        # ... more synonyms
    }
    # Generate multiple query variations
    expanded = [query]
    for term, syns in synonyms.items():
        if term in query.lower():
            for syn in syns:
                expanded.append(query.replace(term, syn))
    return expanded
```

**Expected Impact:** +15-20% precision by capturing vocabulary variations

#### **Enhancement 2: Hybrid Search (Vector + Keyword)**

**Technique:** Combine semantic search with BM25 keyword search

**Implementation:**
- Vector search: Get top-10 candidates
- BM25 search: Get top-10 by keywords
- Combine with weights: 0.7 × vector + 0.3 × BM25
- Re-rank combined results

**Expected Impact:** +10-15% precision by leveraging exact matches

#### **Enhancement 3: Cross-Encoder Re-ranking**

**Technique:** Use a more powerful model to re-rank top candidates

**Implementation:**
```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank_documents(query, documents):
    # Score each query-document pair
    pairs = [(query, doc) for doc in documents]
    scores = reranker.predict(pairs)
    # Sort by scores
    ranked = sorted(zip(documents, scores), 
                   key=lambda x: x[1], reverse=True)
    return [doc for doc, score in ranked]
```

**Expected Impact:** +5-10% precision by better understanding query-document relevance

### 4.3 Implementation Plan

**Phase 1:** Query Expansion (Week 1)
- Implement synonym dictionary
- Test on baseline queries
- Measure improvement

**Phase 2:** Hybrid Search (Week 1)
- Add BM25 component
- Tune combination weights
- Measure improvement

**Phase 3:** Re-ranking (Week 2)
- Integrate cross-encoder
- Optimize for latency
- Final measurement

---

## 5. Enhancement Implementation

### 5.1 Iteration 1: Query Expansion

**Date:** [To be filled]

**Implementation Details:**
- Created domain-specific synonym dictionary (50+ terms)
- Generate 3-5 query variations per input
- Average all query embeddings
- Retrieve based on averaged embedding

**Code Changes:**
- Added: `src/rag/query_expansion.py`
- Modified: `src/rag/rag_pipeline.py`

**Results:**

| Metric | Baseline | After Enhancement | Δ | % Change |
|--------|----------|-------------------|---|----------|
| Precision@3 | [TBD] % | [TBD] % | [TBD] | [TBD] % |
| MRR | [TBD] | [TBD] | [TBD] | [TBD] % |

**Analysis:**
- [What worked well]
- [What didn't work]
- [Unexpected findings]

---

### 5.2 Iteration 2: Hybrid Search

**Date:** [To be filled]

**Implementation Details:**
- Integrated Rank-BM25 for keyword search
- Tested weight combinations: [0.5/0.5, 0.6/0.4, 0.7/0.3, 0.8/0.2]
- Selected optimal: 0.7 vector + 0.3 BM25

**Code Changes:**
- Added: `src/rag/hybrid_search.py`
- Added dependency: `rank-bm25`

**Results:**

| Metric | Iteration 1 | After Enhancement | Δ | % Change from Iteration 1 |
|--------|-------------|-------------------|---|---------------------------|
| Precision@3 | [TBD] % | [TBD] % | [TBD] | [TBD] % |
| MRR | [TBD] | [TBD] | [TBD] | [TBD] % |

**Cumulative Improvement from Baseline:**

| Metric | Improvement | Achieved 30% Goal? |
|--------|-------------|--------------------|
| Precision@3 | [TBD] % | [✅/❌] |
| MRR | [TBD] % | [✅/❌] |

**Analysis:**
- [Impact of hybrid approach]
- [Optimal weight rationale]
- [Edge cases]

---

### 5.3 Iteration 3: Cross-Encoder Re-ranking

**Date:** [To be filled]

**Implementation Details:**
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Re-rank top-10 candidates → select best 3
- Added caching to minimize latency impact

**Code Changes:**
- Added: `src/rag/reranker.py`
- Added dependency: `cross-encoder`

**Results:**

| Metric | Iteration 2 | After Enhancement | Δ | % Change from Iteration 2 |
|--------|-------------|-------------------|---|---------------------------|
| Precision@3 | [TBD] % | [TBD] % | [TBD] | [TBD] % |
| MRR | [TBD] | [TBD] | [TBD] | [TBD] % |

**Final Improvement from Baseline:**

| Metric | Baseline | Final | Total Δ | % Improvement | Goal Met? |
|--------|----------|-------|---------|---------------|-----------|
| Precision@3 | [TBD] % | [TBD] % | [TBD] | **[TBD] %** | [✅/❌] |
| MRR | [TBD] | [TBD] | [TBD] | **[TBD] %** | [✅/❌] |

**Analysis:**
- [Impact of re-ranking]
- [Latency trade-off]
- [When re-ranking helps most]

---

## 6. Final Results & Conclusions

### 6.1 Summary of Improvements

**Enhancement Journey:**

```
Baseline → Query Expansion → Hybrid Search → Re-ranking
[TBD]%  →   +[TBD]%       →   +[TBD]%     →   +[TBD]%
```

**Best Configuration:**
- ✅ Query expansion with domain synonyms
- ✅ Hybrid search (70% vector + 30% BM25)
- ✅ Cross-encoder re-ranking
- ✅ Top-3 retrieval

### 6.2 Key Findings

**What Worked Well:**
1. [Most effective enhancement]
2. [Unexpected positive result]
3. [Synergies between techniques]

**What Didn't Work:**
1. [Failed approaches and why]
2. [Trade-offs encountered]

**Lessons Learned:**
- [Important insights]
- [Recommendations for future work]

### 6.3 Business Impact

**User Experience:**
- More relevant documents in results
- Better answer accuracy
- Improved trust in system

**Performance:**
- Retrieval time: [baseline] → [final] ms
- Acceptable for production use

**Scalability:**
- Current solution handles [X] documents
- Estimated capacity: [Y] documents before optimization needed

---

## 7. Future Enhancements

### 7.1 Next Steps (Not Implemented)

**High Priority:**
1. **Graph RAG**: Build knowledge graph of construction concepts
   - Connect СНиПы with related materials and calculations
   - Retrieve by graph traversal, not just similarity

2. **Better Chunking**: 
   - Current: Simple document-level chunks
   - Future: Semantic chunking by sections, preserving context

3. **Query Classification**:
   - Classify query type (standard, calculation, problem)
   - Route to specialized retrievers

**Medium Priority:**
4. Metadata filtering (by document category, source type)
5. User feedback loop for relevance
6. A/B testing framework

### 7.2 Technical Debt

- Add more comprehensive test coverage
- Implement proper caching layer
- Optimize embedding generation pipeline
- Add monitoring and alerting

---

## 8. Appendix

### 8.1 Test Queries (Full List)

```json
[
  {
    "id": "Q1",
    "query": "Какая минимальная толщина несущих стен для дома?",
    "category": "standards",
    "relevant_docs": ["snip_001"],
    "difficulty": "easy"
  },
  {
    "id": "Q2",
    "query": "Требования к фундаменту на пучинистых грунтах",
    "category": "standards",
    "relevant_docs": ["snip_002"],
    "difficulty": "medium"
  },
  // ... all 20 queries
]
```

### 8.2 Code Repositories

- Main repo: [GitHub link]
- Evaluation scripts: `scripts/evaluate_rag.py`
- Test data: `tests/test_queries.json`
- Results: `results/`

### 8.3 References

1. Lewis et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020)
2. Nogueira et al. "Document Ranking with a Pretrained Sequence-to-Sequence Model" (2020)
3. Gao et al. "Precise Zero-Shot Dense Retrieval without Relevance Labels" (2023)
4. ChromaDB Documentation: https://docs.trychroma.com/

---

**Report Status:** 
- [x] Initial metrics defined
- [ ] Baseline measured
- [ ] Enhancement 1 implemented
- [ ] Enhancement 2 implemented  
- [ ] Enhancement 3 implemented
- [ ] Final results compiled

**Last Updated:** December 22, 2025
