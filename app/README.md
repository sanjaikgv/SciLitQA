# SciLitQA Web App

Streamlit interface for RAG-powered Q&A on scientific papers.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment (create ../.env in project root)
PINECONE_API_KEY=your_key
VLLM_URL=http://localhost:8000/v1  # Optional

# 3. Start vLLM server (separate terminal)
vllm serve mistralai/Mistral-7B-Instruct-v0.2 --port 8000

# 4. Run
streamlit run app.py
```

## Features

- 📄 **Upload PDFs** - Ingest scientific papers with section-aware chunking
- 🔍 **Ask Questions** - Query your documents with natural language
- 📊 **View Contexts** - See retrieved chunks used for answer generation
- 🎯 **Source Filtering** - Filter queries to specific papers

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit UI                            │
├─────────────────────────────────────────────────────────────┤
│                      RAGEngine                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ DocumentProc │  │  Retrieval   │  │   Generation     │  │
│  │   + Chunk    │→ │  + Rerank    │→ │ (Mistral/GPT-4)  │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│  Pinecone (Vectors)  │  BGE-Base (Embed)  │  BGE-Reranker  │
└─────────────────────────────────────────────────────────────┘
```

## Requirements

- **Pinecone**: Vector database ([pinecone.io](https://pinecone.io))
- **LLM**:
  - Local vLLM server with Mistral-7B-Instruct
  - OpenAI API key for GPT-4o-mini

## Files

- `app.py` - Streamlit web interface
- `core.py` - DocumentProcessor & RAGEngine classes
- `requirements.txt` - Python dependencies

