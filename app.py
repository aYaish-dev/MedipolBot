from __future__ import annotations

from pathlib import Path

import streamlit as st

from medipolbot.config import get_config
from medipolbot.rag import MedipolBot


ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "data" / "index"
EXAMPLE_QUESTIONS = [
    "What office manages student registration and personal academic records?",
    "How many ECTS credits are required for the Midwifery bachelor's degree?",
    "How many ECTS credits are required for the School of Medicine diploma?",
    "Where can candidates inspect quotas and fee information?",
    "What is the cafeteria menu for next Friday?",
]


@st.cache_resource(show_spinner=False)
def load_bot(index_dir: str, embedding_model: str, ollama_model: str) -> MedipolBot:
    return MedipolBot.load(index_dir=Path(index_dir), embedding_model=embedding_model, llm_model=ollama_model)


@st.cache_data(show_spinner=False)
def load_manifest(index_dir: str) -> dict:
    manifest_path = Path(index_dir) / "manifest.json"
    if not manifest_path.exists():
        return {}
    import json

    return json.loads(manifest_path.read_text(encoding="utf-8"))


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return

    st.subheader("Sources")
    for source in sources:
        label = f"[S{source['label']}] {source['title']}"
        with st.expander(label, expanded=False):
            st.markdown(f"[Open source]({source['url']})")
            if source.get("page"):
                st.caption(f"Page: {source['page']}")
            st.write(source.get("excerpt", ""))


def main() -> None:
    cfg = get_config()
    st.set_page_config(page_title="MedipolBot", page_icon="M", layout="wide")

    st.title("MedipolBot")
    manifest = load_manifest(str(INDEX_DIR))
    if manifest:
        st.caption(f"Index: {manifest.get('source_count', 0)} official sources, {manifest.get('chunk_count', 0)} chunks")

    controls = st.columns([1, 1, 2])
    with controls[0]:
        mode = st.radio("Mode", ["MedipolBot RAG", "Vanilla Mistral", "Compare"], horizontal=False)
    with controls[1]:
        top_k = st.slider("Sources", min_value=1, max_value=10, value=cfg.top_k)
    with controls[2]:
        example = st.selectbox("Example", ["Custom question", *EXAMPLE_QUESTIONS])
        question = st.text_area(
            "Question",
            placeholder="Ask about registration, graduation, scholarships, course selection, or student services.",
            height=110,
        )

    ask = st.button("Ask", type="primary", use_container_width=False)

    if not ask:
        return

    question_text = question.strip()
    if not question_text and example != "Custom question":
        question_text = example

    if not question_text:
        st.warning("Enter a question first.")
        return

    try:
        bot = load_bot(str(INDEX_DIR), cfg.embedding_model, cfg.ollama_model)
    except Exception as exc:
        st.error("The FAISS index is not ready. Run ingestion first.")
        st.code("python -m medipolbot.ingest --sources data/sources.yaml --index-dir data/index", language="powershell")
        st.exception(exc)
        return

    with st.spinner("Answering..."):
        if mode == "Vanilla Mistral":
            answer = bot.answer_without_retrieval(question_text)
            st.subheader("Answer")
            st.write(answer)
            return

        if mode == "Compare":
            rag_result = bot.ask(question_text, top_k=top_k)
            baseline_answer = bot.answer_without_retrieval(question_text)
            rag_col, baseline_col = st.columns(2)
            with rag_col:
                st.subheader("MedipolBot RAG")
                st.write(rag_result.answer)
            with baseline_col:
                st.subheader("Vanilla Mistral")
                st.write(baseline_answer)
            render_sources(rag_result.sources)
            return

        result = bot.ask(question_text, top_k=top_k)

    st.subheader("Answer")
    st.write(result.answer)
    render_sources(result.sources)


if __name__ == "__main__":
    main()
