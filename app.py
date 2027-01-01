from __future__ import annotations

import streamlit as st

from src.cli import prepare
from src.config import Settings
from src.retrieval import RetrievalService
from src.web import run_search


@st.cache_resource(show_spinner="Loading the paper corpus and search index...")
def load_retrieval(sample_size: int, artifact_dir: str) -> RetrievalService:
    documents, provider, vector = prepare(sample_size, artifact_dir)
    if vector.embeddings is None:
        raise RuntimeError("The paper embeddings are not available")
    return RetrievalService(documents, vector.embeddings, provider, vector.index)


def main() -> None:
    st.set_page_config(page_title="Research Paper Intelligence")
    st.title("Research Paper Intelligence")
    st.write("Search research-paper titles and abstracts, with source-attributed results.")

    settings = Settings.from_env()
    query = st.text_input("Research query")
    k = int(st.number_input("Top results", min_value=1, max_value=20, value=5))
    use_llm = st.checkbox(
        "Generate an optional answer from retrieved abstracts",
        disabled=not settings.groq_api_key,
    )
    if not settings.groq_api_key:
        st.info("Set GROQ_API_KEY in .env to enable optional LLM answers.")

    if st.button("Search", type="primary", disabled=not query.strip()):
        retrieval = load_retrieval(settings.sample_size, "artifacts")
        results, answer = run_search(
            retrieval,
            query,
            k,
            settings,
            generate_answer=use_llm,
        )
        st.subheader("Top results")
        if not results:
            st.info("No matching papers were found.")
        for position, result in enumerate(results, start=1):
            st.markdown(f"**{position}. {result['title']}**")
            st.caption(
                f"Source: paper_id={result['paper_id']} | "
                f"Similarity: {result['score']:.4f}"
            )
            with st.expander("Abstract"):
                st.write(result["abstract"])
        if answer is not None:
            st.subheader("Answer")
            st.write(answer)


if __name__ == "__main__":
    main()
