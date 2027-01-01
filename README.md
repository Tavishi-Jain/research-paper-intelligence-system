# Research Paper Intelligence System

## Problem and scope

Finding relevant machine-learning research papers across a large corpus can be difficult. This project searches paper titles and abstracts in the public `CShorten/ML-ArXiv-Papers` dataset using a semantic FAISS index, with a Streamlit interface and command-line search. It does not retrieve or analyze full paper PDFs.

[Project report](docs/PROJECT_REPORT.md) summarizes the implementation, evidence, limitations, and next steps.

## Features

- Cleans and deduplicates corpus records and derives stable paper IDs.
- Embeds paper titles and abstracts with Sentence Transformers and searches normalized vectors using FAISS.
- Shows ranked paper titles, abstracts, similarity scores, and source paper IDs in a Streamlit UI.
- Offers an optional Groq answer grounded in retrieved abstracts. The UI disables this option unless `GROQ_API_KEY` is configured.
- Includes a notebook that uses the shared loader, index, and retrieval code, with an optional tool-calling agent.
- Provides a rerunnable retrieval evaluation and candidate-label benchmark. Candidate relevance is explicitly **UNVERIFIED** pending human review.

## Architecture

```mermaid
flowchart LR
    A[Hugging Face paper dataset] --> B[Clean and deduplicate]
    B --> C[Stable paper IDs]
    B --> D[Sentence Transformer embeddings]
    D --> E[Normalized FAISS index]
    F[Query] --> G[Query embedding]
    G --> E
    E --> H[Ranked titles abstracts scores and IDs]
    H --> I[Streamlit UI or CLI]
    H --> J{GROQ_API_KEY configured?}
    J -->|Yes and requested| K[Grounded optional Groq answer]
    J -->|No| L[Results only]
```

## Setup

Use a supported Python version from `pyproject.toml`. Install the exact dependency set from the lock file, including the test and notebook tools:

```bash
uv sync --locked --extra test --extra notebook
```

Copy the environment template and optionally add a Groq key:

```powershell
Copy-Item .env.example .env
```

On macOS or Linux:

```bash
cp .env.example .env
```

`.env` is ignored by Git. `GROQ_API_KEY` is optional; without it, retrieval works and LLM answers remain disabled. The checked-in `.env.example` contains a placeholder, not a credential.

## Usage

Start the web UI:

```bash
uv run --locked streamlit run app.py
```

The first search loads the configured corpus and builds or reuses the local index. Search results show the paper ID as their source identifier.

Prepare the index or search from the command line:

```bash
uv run --locked python -m src.cli prepare
uv run --locked python -m src.cli search "graph neural networks for node classification"
```

Open `Research_Paper_Intelligence_System_1.ipynb` in a notebook environment using the installed project kernel and run its cells from top to bottom. Its demo uses a capped sample; first execution requires the dataset and embedding model downloads. The agent cell only creates a Groq-backed agent when `GROQ_API_KEY` is present.

## Tests

Run the test suite with the locked environment:

```bash
uv run --locked python -m pytest
```

GitHub Actions installs from the lock file and runs the test suite on every push and pull request. The tests use deterministic fixtures and mocks; the retrieval evaluator and full notebook additionally require model/data downloads.

## Retrieval evaluation and measured results

The benchmark generator selects candidate papers from the configured corpus using lexical overlap. These are candidate labels, **not relevance judgments**; every checked-in query is marked `UNVERIFIED`. Regenerating the benchmark replaces its current contents:

```bash
uv run --locked python scripts/create_candidate_benchmark.py
```

Run the evaluation:

```bash
uv run --locked python scripts/evaluate_real_retrieval.py
```

The script reports precision@k, recall@k, and MRR against those candidate labels and prints a prominent warning. Its JSON sets `metrics_final` to `false` while any label is unverified. **Do not present or interpret these metrics as final retrieval quality until you have reviewed and verified the candidate labels.** To change the evaluation corpus size or `k`, use `--sample-size` or `--k`; candidate IDs must exist in the selected corpus.

No final retrieval-quality result is claimed in this README. Run the evaluation script to produce current exploratory metrics; all results remain provisional until the labels have been checked.

**Observed exploratory run (not final):** the evaluation command with a 15,000-record sample and `k=5` processed 30 queries and returned precision@5 `0.13333333333333333`, recall@5 `0.13333333333333333`, and MRR `0.2611111111111111`. The script marked `metrics_final` as `false`; these values are against unverified candidate labels, not final retrieval-quality results.

## Limitations

- Retrieval covers titles and abstracts only; it does not ingest PDFs or full text.
- Initial use requires access to Hugging Face data and embedding-model downloads.
- Lexically selected benchmark candidates may be irrelevant. Human label verification is required before metrics can be treated as final.
- Optional answer quality depends on the Groq model and API; no live Groq answer is guaranteed.
- Paper IDs identify corpus records but are not external paper URLs.

## Secrets and manual actions

No common committed credential patterns were found in the tracked files, and `.env` is ignored. No specific key was identified for rotation. If a real credential was ever committed outside the current tracked content, revoke and rotate it with its provider; do not put the replacement in source control.
