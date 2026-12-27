# Research Paper Intelligence System

A Python project for searching and understanding a title-and-abstract corpus of machine-learning research papers. It uses Sentence Transformers for semantic embeddings, FAISS for similarity search, BART for summarisation, KeyBERT for keyphrase extraction, NER, and optional Groq-based grounded answers.

The notebook remains the original exploratory demonstration. Reusable implementation lives under `src/`, tests under `tests/`, and a lightweight CLI provides preparation, retrieval, and optional answer commands.

## Problem and scope

The project retrieves relevant arXiv paper abstracts and provides traceable metadata for the retrieved papers. It operates on title-and-abstract text from `CShorten/ML-ArXiv-Papers`; it does not ingest PDFs or full paper bodies.

## Implemented features

- Deterministic cleaning and duplicate removal
- Stable paper IDs derived from cleaned title and abstract
- 384-dimensional `all-MiniLM-L6-v2` embeddings
- Normalised `IndexFlatIP` cosine-similarity retrieval
- Persistent embeddings, FAISS index, and compatibility manifest
- Paper ID, title, abstract, and similarity score in retrieval results
- BART summarisation and KeyBERT extraction in the original notebook
- NER in the original notebook
- LangChain tool definitions in the original notebook
- Optional Groq answer generation with source context and citation instructions
- Retrieval metrics and a documented metric-fixture file

## Verification status

- **Implemented and tested:** dataset loading, cleaning, stable IDs, FAISS persistence, real-corpus retrieval, grounded prompt construction, and mock error handling.
- **Implemented and integration-tested locally:** KeyBERT and BART imports/execution, explicit NER execution, persisted-index reload, and 12 automated tests.
- **Implemented but live-API unverified:** Groq answer generation; no `GROQ_API_KEY` was available during this audit.
- **Present in the notebook:** LangChain tools and tool-calling agent setup; the notebook now uses `create_tool_calling_agent`, compatible with the declared LangChain 0.3.x environment.

## Technology choices

| Technology | Role |
|---|---|
| Sentence Transformers | Generates 384-dimensional semantic embeddings |
| FAISS | Exact inner-product search over normalised vectors |
| Hugging Face datasets | Loads the source corpus |
| BART | Generates local abstractive summaries in the notebook |
| KeyBERT | Extracts keyphrases |
| Transformers | Loads BART and the NER pipeline |
| LangChain/Groq | Exposes tools and provides optional LLM answers |

## Architecture

```mermaid
flowchart LR
    A[Hugging Face dataset] --> B[Document validation]
    B --> C[Stable paper IDs and cleaned text]
    C --> D[SentenceTransformer embeddings]
    D --> E[Normalised FAISS index]
    C --> F[Manifest and corpus fingerprint]
    G[User query] --> H[Query embedding]
    H --> E
    E --> I[Ranked paper metadata]
    I --> J[Context construction]
    J --> K[Optional Groq answer]
    K --> L[Cited answer or insufficient-context response]
```

## Repository structure

```text
Research_Paper_Intelligence_System_1.ipynb  Original notebook
src/
  config.py          Environment and model settings
  data.py            Dataset loading and corpus fingerprint
  documents.py       Cleaning, validation, and stable IDs
  embeddings.py      SentenceTransformer wrapper
  index.py           FAISS build, persistence, and cache validation
  retrieval.py       Top-K semantic retrieval
  llm.py             Grounded prompt and Groq retry handling
  cli.py             Command-line entry point
  evaluation.py      Precision, recall, MRR, and nDCG
tests/               Deterministic unit tests
data/                Evaluation fixture
scripts/             Reproducible utilities
```

## Supported environment

Use Python 3.10, 3.11, or 3.12. Python 3.14 is not within the declared supported range.
Python 3.12.10 was used for the verified setup below.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Copy the environment template:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` only to use the optional LLM answer command. It is not needed for local preparation, retrieval, or tests.

## Dataset and index

The default source is `CShorten/ML-ArXiv-Papers`, using the first 15,000 training records. Cleaning removes missing titles or abstracts and duplicates with the same cleaned title and abstract-derived ID.

The CLI writes:

- `artifacts/paper_embeddings.npy`
- `artifacts/paper_faiss.index`
- `artifacts/index_manifest.json`

The manifest validates embedding model, dimension, record count, index type, and corpus fingerprint. An incompatible cache is rebuilt rather than trusted.

## CLI usage

Prepare or rebuild the index:

```bash
research-papers prepare --sample-size 15000 --artifact-dir artifacts
```

Search locally:

```bash
research-papers search "vision transformers for image classification" --k 5
```

Generate an answer after configuring Groq:

```bash
research-papers answer "What do the retrieved papers establish?" --k 5
```

The same commands can be run with:

```bash
python -m src.cli <command> ...
```

The answer prompt requires retrieved context and instructs the model not to invent findings. If no API key is configured or no context is returned, the command does not claim a successful answer.

## Tests

Run all tests:

```bash
python -m pytest
```

Normal tests use local deterministic fixtures and mocks. They do not require a Hugging Face download or Groq credentials.

## Retrieval evaluation

The implemented metrics are:

- Precision@K
- Recall@K
- Mean Reciprocal Rank
- nDCG@K

Run the metric fixture:

```bash
python scripts/evaluate_retrieval.py
```

The fixture in `data/evaluation_queries.json` tests the metric implementation. It is not presented as a real benchmark of retrieval quality.

The separately documented `data/real_retrieval_benchmark.json` contains manual relevance judgments for 3 queries over the actual 14,982-record corpus. Relevance was established by topical fit to the returned title and abstract. Run:

```bash
python scripts/evaluate_real_retrieval.py
```

This is a small demonstration benchmark, not a large-scale retrieval accuracy claim.

## Known limitations

- Results are limited to paper titles and abstracts.
- FAISS uses `IndexFlatIP`; it is exact but the retrieval service rebuilds the index in memory.
- The general-purpose NER pipeline in the notebook is not a scientific-entity model.
- Groq answer quality depends on API availability and is only grounded by returned abstracts.
- The notebook contains repeated setup code and is less modular than `src/`.
- No UI or PDF ingestion is included.
- Actual retrieval benchmark numbers are not claimed until the corpus and real relevance judgments are executed.

## Future improvements

- Create a manually judged retrieval benchmark from real corpus results
- Add source metadata filtering
- Add answer faithfulness and citation-correctness tests
- Consolidate notebook imports and calls through `src/`
- Add retrieval latency measurements

## Author

Built by Tavishi Jain.
