# SciLitQA 📚

**RAG-based Question Answering for Scientific Papers**

A Retrieval-Augmented Generation (RAG) system that enables intelligent Q&A over scientific research papers using state-of-the-art NLP techniques.

![Architecture](visualizations/SciLitQA_System_Architecture.jpg)

## Features

- **Parent-Child Chunking**: Small-to-large retrieval strategy (384/1536 chars) for precise retrieval with rich context
- **Section-Aware Processing**: Automatic detection and metadata enrichment for paper sections
- **Two-Stage Retrieval**: Dense retrieval (BGE-Base) + Cross-encoder reranking (BGE-Reranker)
- **Noise Filtering**: Heuristic-based OCR artifact removal
- **Evaluation Pipeline**: DeepEval metrics on QASPER dataset

## Tech Stack

| Component | Technology |
|-----------|------------|
| Embeddings | `BAAI/bge-base-en-v1.5` |
| Reranker | `BAAI/bge-reranker-base` |
| LLM | Mistral-7B-Instruct (vLLM) |
| Vector Store | Pinecone |
| PDF Parser | UnstructuredPDFLoader |
| Evaluation | DeepEval + QASPER |

## Project Structure

```
SciLitQA/
├── notebooks/
│   └── SciLitQA.ipynb      # Full pipeline with evaluation
├── app/
│   ├── app.py              # Streamlit web interface
│   ├── core.py             # DocumentProcessor & RAGEngine
│   └── requirements.txt
└── visualizations/         # Architecture diagrams
```

## Quick Start

### Option 1: Jupyter Notebook

```bash
# Clone and setup
git clone https://github.com/yourusername/SciLitQA.git
cd SciLitQA

# Install dependencies
pip install -e .

# Run notebook
jupyter notebook notebooks/SciLitQA.ipynb
```

### Option 2: Web Interface

```bash
cd app
pip install -r requirements.txt

# Create .env file
echo "PINECONE_API_KEY=your_key" > ../.env
echo "OPENAI_API_KEY=your_key" >> ../.env  # Optional, for evaluation

# Start vLLM server (separate terminal)
vllm serve mistralai/Mistral-7B-Instruct-v0.2 --port 8000

# Run app
streamlit run app.py
```

## Configuration

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
OPENAI_API_KEY=your_openai_key        # For DeepEval metrics
VLLM_URL=http://localhost:8000/v1     # Local vLLM endpoint
PINECONE_INDEX=scilitqa
```

## How It Works

### Document Ingestion
1. **PDF Parsing** → UnstructuredPDFLoader extracts text with element categories
2. **Noise Detection** → Heuristics filter OCR artifacts (alpha ratio, word length)
3. **Section Detection** → Pattern matching identifies paper sections
4. **Parent-Child Chunking** → Creates 1536-char parents with 384-char children
5. **Embedding** → BGE-Base with L2 normalization → Pinecone

### Query Processing
1. **Embed Query** → BGE-Base
2. **Vector Search** → Top-30 from Pinecone
3. **Rerank** → Cross-encoder scores → Top-5
4. **Context Assembly** → Return parent chunks for richer context
5. **Generate** → Mistral-7B synthesizes answer

## Evaluation

Evaluated on QASPER dataset with DeepEval metrics:

| Metric | Score |
|--------|-------|
| Answer Relevancy | 0.85 |
| Faithfulness | 0.82 |
| Contextual Precision | 0.71 |
| Contextual Recall | 0.68 |

## Requirements

- Python ≥ 3.10
- CUDA (recommended for embeddings/reranking)
- Pinecone account
- 16GB+ RAM for local LLM

## License

MIT

## Acknowledgments

- [paper-qa](https://github.com/whitead/paper-qa)
- BAAI for BGE models
- Mistral AI for Mistral-7B

