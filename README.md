# Advanced RAG Pipeline (Experimental)

A hands-on collection of Retrieval-Augmented Generation (RAG) techniques built with LangChain, ChromaDB, and OpenAI — ranging from basic pipelines to advanced strategies like multimodal RAG, hybrid search, reranking, and agentic chunking.

---

## What's Inside

### Core Pipeline

| File | What it does |
|------|-------------|
| [ingestion_pipeline.py](ingestion_pipeline.py) | Loads documents, splits text, generates embeddings, and stores them in ChromaDB |
| [retrieval_pipeline.py](retrieval_pipeline.py) | Queries the vector store and retrieves relevant chunks |
| [answer_generation.py](answer_generation.py) | End-to-end RAG: retrieves context and generates answers via an LLM |
| [history_aware_generation.py](history_aware_generation.py) | Conversational RAG that maintains multi-turn chat history |

### Chunking Strategies

| File | What it does |
|------|-------------|
| [recursive_char_text_splitter.py](recursive_char_text_splitter.py) | Baseline recursive character splitting |
| [semantic_chunking.py](semantic_chunking.py) | Embedding-based semantic chunking (splits on meaning, not character count) |
| [agentic_chunking.py](agentic_chunking.py) | LLM-driven chunking — the model decides where to split |

### Advanced Retrieval

| File | What it does |
|------|-------------|
| [retrieval_methods.py](retrieval_methods.py) | Comparison of retrieval strategies (similarity, MMR, threshold-based) |
| [multi_query_retrieval_RFF.py](multi_query_retrieval_RFF.py) | Generates multiple query variants and fuses results with Reciprocal Rank Fusion |
| [hybrid_search.ipynb](hybrid_search.ipynb) | Combines dense (embedding) and sparse (BM25) retrieval via `EnsembleRetriever` |
| [cohere_reranker.ipynb](cohere_reranker.ipynb) | Re-ranks retrieved chunks with Cohere's reranking model |

### Multimodal RAG

| File | What it does |
|------|-------------|
| [multi_modal_rag.ipynb](multi_modal_rag.ipynb) | Full multimodal pipeline — parses PDFs (text + tables + images), summarizes each modality separately, and retrieves across all of them |

---

## Sample Documents

The [docs/](docs/) folder contains sample data used across experiments:
- Company earnings summaries: Google, Microsoft, Nvidia, SpaceX, Tesla
- Research paper: *Attention Is All You Need* (PDF) — used in the multimodal pipeline

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/advanced-rag-pipeline.git
cd advanced-rag-pipeline

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your API keys
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY (and COHERE_API_KEY for reranking)
```

### `.env` format
```
OPENAI_API_KEY=sk-...
COHERE_API_KEY=...       # only needed for cohere_reranker.ipynb
```

---

## Run Order (Scripts)

If you're running the `.py` scripts end-to-end:

```bash
python ingestion_pipeline.py      # build the vector store first
python retrieval_pipeline.py      # test retrieval
python answer_generation.py       # full RAG Q&A
python history_aware_generation.py  # conversational RAG
```

The notebooks are self-contained — just run them top to bottom.

---

## Tech Stack

- **LangChain** — orchestration
- **ChromaDB** — vector store
- **OpenAI** — embeddings (`text-embedding-ada-002`) and LLM (`gpt-4o`)
- **Cohere** — reranking
- **Unstructured** — PDF parsing for multimodal RAG
- **BM25** — sparse retrieval for hybrid search
