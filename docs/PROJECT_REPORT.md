# Project Report: Research Paper Intelligence System

## Problem, goals, and scope

Researchers and readers who need to find machine-learning literature may not know the exact words used in paper titles or abstracts. This project provides semantic search over paper titles and abstracts, with ranked results and source identifiers. The intended audience is inferred from the product behavior; the repository contains no user research, validated user segments, usage telemetry, or feedback.

The implemented goal is to retrieve relevant-looking records from a configured slice of `CShorten/ML-ArXiv-Papers`, expose the search through a Streamlit interface and CLI, and optionally ask a hosted language model to synthesize an answer from the retrieved abstracts. It is not a full-text or PDF search system, a citation graph, or a verified research-quality evaluation. No user-facing relevance or accuracy claim is established by this report.

## Architecture

```mermaid
flowchart LR
    HF[Hugging Face dataset: train split] --> Load[Take configured sample]
    Load --> Clean[Normalize title and abstract; drop incomplete records; deduplicate]
    Clean --> ID[Generate short SHA-256 paper ID]
    Clean --> Text[Join title and abstract]
    Text --> Embed[Sentence Transformer embeddings]
    Embed --> Normalize[Normalize vectors]
    Normalize --> Index[FAISS IndexFlatIP]
    Index --> Cache[Persist vectors, index, and manifest]
    Query[User query] --> QEmbed[Embed and normalize query]
    QEmbed --> Index
    Index --> Results[Ranked titles, abstracts, scores, IDs]
    Results --> UI[Streamlit UI]
    Results --> CLI[CLI]
    Results --> Optional{Groq key and answer requested?}
    Optional -->|Yes| LLM[Grounded answer from retrieved abstracts]
    Optional -->|No| UI
```

`src.data` loads the dataset and delegates record preparation to `src.documents`. `src.cli.prepare` creates an `EmbeddingProvider`, checks the local `VectorIndex` cache, and either loads it or embeds and builds it. Search embeds the query and returns ranked metadata. The web app caches the prepared retrieval service for the Streamlit process; CLI commands prepare the same index on demand. The notebook reuses those shared components and caps its demo at at most 1,000 records. The optional Groq path is separate from retrieval and runs only when explicitly selected with a configured API key.

## Data source, size, and preparation

The configured source is the `train` split of the public Hugging Face dataset `CShorten/ML-ArXiv-Papers`. The application default is a 15,000-row sample; CLI commands can override the sample size. The checked-in candidate benchmark records 30 queries and five lexical candidate papers per query, all marked `UNVERIFIED`. That benchmark is not the application corpus and does not provide human relevance judgments.

For each sampled record, preparation trims strings, collapses consecutive whitespace, drops records without both a title and abstract, and deduplicates by a 16-character prefix of SHA-256 over the case-folded cleaned title and abstract. The retrieval text is the title followed by the abstract. No source-native ID, author, date, venue, or full-text field is used. Because the external dataset is loaded at runtime and its revision is not pinned in this repository, the exact source snapshot and number of records remaining after cleaning were not measured for this report. The 15,000 setting is a configured cap, not a measured final corpus size. In addition, the loader currently converts the full split to a Python list before slicing to the cap, so the cap does not bound the initial materialization.

## Key design decisions and trade-offs

| Decision evidenced in code | Alternative not implemented or documented | Trade-off and evidence boundary |
|---|---|---|
| Dense embeddings from `all-MiniLM-L6-v2`; title and abstract are embedded together. | Lexical-only retrieval or a tested alternate embedding model. | Semantic matching can retrieve beyond exact term overlap, but needs model downloads and does not establish relevance. No retrieval baseline comparison is checked in. |
| Normalize vectors and use FAISS `IndexFlatIP` for similarity ranking. | Approximate-nearest-neighbor index or a hosted vector service. | Flat inner-product search is straightforward and exact within the loaded sample, but computation and stored vectors grow with that sample. No scale test is checked in. |
| Cache embeddings, FAISS index, and a manifest keyed by model, dimension, record count, and corpus fingerprint. | Recompute on every launch or use a managed index. | A compatible local cache avoids re-embedding; it adds local artifact lifecycle and consistency failure cases. The cache validation does not cross-check the loaded FAISS index against the manifest and embedding count. |
| Keep LLM answers optional; prompt the Groq model to use retrieved abstracts and cite source labels. | Retrieval-only output or an always-on generative response. | Retrieval remains available without a key, while the optional path adds external service, credential, latency, and answer-quality dependencies. Prompt instructions are not a guarantee of factuality. |
| Generate a compact ID from title and abstract rather than expose dataset-specific identifiers. | Preserve a source-native identifier or use a longer content hash. | IDs are repeatable for identical normalized text, but are not external paper URLs; the repository does not document collision handling or source-record provenance. |

These are implementation choices, not evidence that the chosen approach is superior. Alternatives and performance trade-offs have not been compared experimentally in the checked-in evaluation.

## Testing and observed results

Commands were run from the repository root before writing this report:

```text
uv sync --locked --extra test
```

Outcome: completed successfully; the locked test environment and package were installed.

```text
uv run --locked python -m pytest
```

Outcome: `20 passed in 9.25s`. The suite covers configuration, document preparation, cache metadata, retrieval behavior, prompt construction, web integration, evaluation metrics, benchmark-label status, and notebook syntax/dependencies. These tests use fixtures and mocks; they do not establish live dataset retrieval quality.

```text
uv run --locked python -m src.cli --help
```

Outcome: completed successfully and listed `prepare`, `search`, and `answer`.

The app was started with:

```text
uv run --locked streamlit run app.py --server.headless true --server.port 8501
```

The health endpoint check was:

```text
curl.exe --fail --silent --show-error --max-time 10 --write-out "\nHTTP %{http_code}\n" http://127.0.0.1:8501/_stcore/health
```

Outcome: `ok`, HTTP 200. This verifies app startup only; no live search was submitted. Dataset/model downloads, the real-corpus evaluator, and a live Groq request were not run for this report. The benchmark labels remain unverified, so no final retrieval-quality result is reported.

## Limitations, failure cases, and next steps

- Search is limited to sampled titles and abstracts. Dataset changes can change results because the source revision is not pinned; the post-cleaning record count is not recorded here.
- `load_hugging_face_corpus` materializes the complete dataset split before selecting the requested prefix, which can use more memory and time than the configured cap suggests.
- The real-corpus benchmark is produced by lexical token overlap, not human judgment. All 30 stored queries are marked `UNVERIFIED`; evaluation metrics against them must not be presented as final quality results.
- Cache validation loads `.npy` embeddings without handling corrupt-file exceptions, and it does not verify the FAISS index dimension or vector count against the documents and manifest before reuse. A damaged or mismatched cache can therefore fail at load/search time or return inconsistent results. This is a source-inspection finding, not a reproduced incident.
- Search results are not external paper links; the optional LLM can only use the retrieved abstracts and depends on Groq availability and configuration.

Recommended next steps are to stream or otherwise bound dataset loading, record a reproducible dataset revision and post-cleaning count, validate cached FAISS metadata and test corrupted-cache recovery, and have reviewers label the candidate benchmark before using it for quality claims. No production deployment, user feedback, or acceptance criteria are documented, so further product goals require evidence from project stakeholders.
