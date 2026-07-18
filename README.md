# Research Paper Intelligence System

An end-to-end NLP pipeline that lets you **search, summarize, extract keywords from, and compare** research papers using natural language queries — powered by semantic search, transformer summarization, and an LLM agent that picks the right tool for the job.

## Overview

Digging through hundreds of research papers to find the relevant ones — and then actually reading them — doesn't scale. This project builds a full retrieval-augmented pipeline over a corpus of 15,000 ML papers from arXiv, then wraps it in a conversational LLM agent so you can just ask questions in plain English.

## Pipeline

1. **Data loading & cleaning** — `CShorten/ML-ArXiv-Papers` dataset (title + abstract), deduplicated and cleaned
2. **Semantic embeddings** — `all-MiniLM-L6-v2` (Sentence-Transformers) turns each paper into a 384-dim vector
3. **Vector search** — FAISS inner-product index over L2-normalized embeddings for fast cosine-similarity retrieval
4. **Summarization** — `facebook/bart-large-cnn` condenses retrieved abstracts, with summary length scaled to input length
5. **Keyword extraction** — KeyBERT pulls representative keyphrases from any paper
6. **Named entity recognition** — general-purpose NER pipeline extracts models, datasets, and institutions
7. **LLM agent layer** — LangChain + Groq (Llama 3.1 8B) exposes search, summarization, and keyword tools as callable functions, so the agent decides which tool to use based on the query

## Tech Stack

`sentence-transformers` · `faiss-cpu` · `transformers` · `keybert` · `langchain` · `langchain-groq` · `pandas` · `numpy`

## Example Queries

- *"Find the top 3 research papers on Vision Transformers and summarize them."*
- *"Extract the top 5 keywords from: Deep Learning for Medical Image Reconstruction."*
- *"Compare a paper about Vision Transformers with a paper about Convolutional Neural Networks."*

## Setup

```bash
pip install datasets sentence-transformers faiss-cpu keybert \
    transformers==4.46.3 huggingface_hub==0.26.2 tokenizers==0.20.3 sentence-transformers==3.3.1 \
    langchain langchain-community langchain-core langchain-huggingface langchain-groq
```

Set a `GROQ_API_KEY` environment variable (or Colab secret) to run the agent layer.

```bash
export GROQ_API_KEY=your_key_here
```

Then run the notebook top to bottom — embeddings and the FAISS index are cached locally after the first run.

## Possible Extensions

- Swap in a domain-specific embedding model (e.g. SPECTER2) for better retrieval on scientific text
- Move to an approximate FAISS index (IVF/HNSW) for larger corpora
- Add metadata filtering (publication year, category)
- Wrap the pipeline in a lightweight FastAPI service with a chat frontend

## Author

Built by Tavishi Jain as a final project during her Data Science internship.
