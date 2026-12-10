"""Step 8: Streamlit UI.  Run:  streamlit run app.py"""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from rag import config
from rag.data_loader import read_uploaded
from rag.evaluation import evaluate, load_test_cases, summarise, to_markdown
from rag.llm import list_groq_models, make_client
from rag.pipeline import RAGPipeline
from rag.retriever import FaissRetriever, SentenceTransformerEmbedder
from ui import components as ui

st.set_page_config(page_title="Dataset RAG Chatbot", page_icon="📚", layout="wide")
ui.inject_theme()


# ---------- cached resources ----------
@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder(name: str):
    return SentenceTransformerEmbedder(name)


@st.cache_resource(show_spinner="Cleaning dataset and building the FAISS index…")
def build_index(file_bytes: bytes, filename: str, model_name: str):
    docs, df, report = read_uploaded(file_bytes, filename)
    return FaissRetriever(get_embedder(model_name), docs), df, report


@st.cache_data(ttl=3600, show_spinner=False)
def available_groq_models(api_key: str) -> list[str]:
    """Ask Groq which chat models exist right now; fall back to the built-in list."""
    try:
        return list_groq_models(api_key) or config.GROQ_MODELS
    except Exception:
        return config.GROQ_MODELS


# ---------- sidebar ----------
with st.sidebar:
    ui.brand()

    st.subheader("Dataset")
    upload = st.file_uploader("Upload your own CSV / JSON (optional)", type=["csv", "json"])
    if upload is not None:
        data_bytes, data_name = upload.getvalue(), upload.name
    else:
        data_bytes, data_name = config.DEFAULT_DATASET.read_bytes(), config.DEFAULT_DATASET.name
    st.caption(f"Using **{data_name}**")

    st.subheader("Language model")
    provider = st.radio("Provider", ["groq", "ollama"], horizontal=True,
                        index=0 if config.LLM_PROVIDER == "groq" else 1)
    api_key = None
    if provider == "groq":
        if not config.GROQ_API_KEY:
            api_key = st.text_input("Groq API key", type="password", help="Or set GROQ_API_KEY in .env")
        models = available_groq_models(api_key or config.GROQ_API_KEY)
        model = st.selectbox("Groq model", models,
                             index=models.index(config.GROQ_MODEL) if config.GROQ_MODEL in models else 0)
    else:
        model = st.text_input("Ollama model", config.OLLAMA_MODEL)

    st.subheader("Retrieval")
    top_k = st.slider("Top-k records", 1, 10, config.TOP_K)
    threshold = st.slider("Similarity threshold", 0.0, 1.0, config.SIMILARITY_THRESHOLD, 0.01,
                          help="If the best match scores below this, the bot refuses without calling the LLM.")
    show_sources = st.toggle("Show retrieved sources & scores", value=True)
    if st.button("🗑️ Clear chat", width="stretch"):
        st.session_state.messages = []

# ---------- build pipeline ----------
try:
    retriever, clean_df, clean_report = build_index(data_bytes, data_name, config.EMBEDDING_MODEL)
except Exception as e:  # bad upload etc.
    st.error(f"Could not load the dataset: {e}")
    st.stop()

dataset_key = hashlib.md5(data_bytes).hexdigest()
if st.session_state.get("dataset_key") != dataset_key:
    st.session_state.dataset_key = dataset_key
    st.session_state.messages = []

llm_error = None
try:
    llm = make_client(provider, model, api_key)
except Exception as e:
    llm, llm_error = None, str(e)

pipeline = RAGPipeline(retriever, llm, top_k, threshold) if llm else None


def render_sources(sources: list[dict], refused: bool, reason: str):
    if refused:
        ui.refusal_note(reason)
    if not show_sources or not sources:
        return
    label = "Retrieved records (none were used)" if refused else f"Sources used ({len(sources)})"
    with st.expander(label):
        ui.record_cards(sources)


# ---------- header ----------
with st.sidebar:
    ui.sidebar_status(len(clean_df), data_name, llm.name if llm else None, pipeline is not None)

head_l, head_r = st.columns([6, 1], vertical_alignment="center")
with head_l:
    st.html(ui.header_html(data_name, len(clean_df), config.EMBEDDING_MODEL.split("/")[-1], llm.name if llm else None))
with head_r:
    if st.button("＋ New chat", key="new_chat", width="stretch"):
        st.session_state.messages = []  # same action as the sidebar "Clear chat"

VIEWS = ["💬 Chat", "📊 Evaluation", "🗂️ Dataset"]
with st.container(key="view_nav"):
    view = st.radio("View", VIEWS, horizontal=True, key="view", label_visibility="collapsed")

# ---------- chat ----------
if view == VIEWS[0]:
    chat_box = ui.scroll_container()
    with chat_box:
        if llm_error:  # shown inside the chat panel so it never pushes the layout down
            st.warning(f"LLM not ready: {llm_error}")
        welcome_slot = st.empty()
        if not st.session_state.get("messages"):
            with welcome_slot.container():
                ui.welcome(data_name)
                examples = ["What is the B.Tech tuition fee?", "When does the girls' hostel close?",
                            "Can I sit for placements with a backlog?", "Who is the principal?"]
                for row in (examples[:2], examples[2:]):
                    cols = st.columns(len(row))
                    for c, ex in zip(cols, row):
                        if c.button(ex, width="stretch", key=f"ex_{ex}"):
                            st.session_state.pending = ex

        for m in st.session_state.get("messages", []):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    render_sources(m["sources"], m["refused"], m["reason"])
                    ui.meta_line(m["latency"], m["model"])

    question = st.chat_input("Ask a question about the dataset…") or st.session_state.pop("pending", None)
    if question:
        welcome_slot.empty()
        st.session_state.messages.append({"role": "user", "content": question})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                if not pipeline:
                    st.error("Configure an LLM in the sidebar first.")
                else:
                    with st.spinner("Retrieving and generating…"):
                        try:
                            r = pipeline.ask(question)
                        except Exception as e:
                            st.error(f"LLM call failed: {e}")
                            st.stop()
                    shown = r.sources if r.sources else r.retrieved
                    src = [{"id": d.doc["id"], "score": d.score, "text": d.doc["text"]} for d in shown]
                    st.markdown(r.answer)
                    render_sources(src, r.refused, r.refusal_reason)
                    ui.meta_line(r.latency_s, r.model)
                    st.session_state.messages.append({
                        "role": "assistant", "content": r.answer, "sources": src, "refused": r.refused,
                        "reason": r.refusal_reason, "latency": r.latency_s, "model": r.model,
                    })

# ---------- evaluation ----------
if view == VIEWS[1]:
    st.subheader("Retrieval accuracy & answer quality")
    tests_path = config.ROOT_DIR / "tests" / "test_questions.json"
    if upload is not None:
        st.info("The built-in test set is written for the default college FAQ dataset. Remove the upload to evaluate.")
    else:
        cases = load_test_cases(tests_path)
        st.caption(f"{len(cases)} test questions: factual, paraphrased and out-of-dataset.")

        st.markdown("**1 · Retrieval only (free, no LLM calls)**")
        rows = []
        for c in cases:
            hits = retriever.search(c["question"], 10)
            ids = [h.doc["id"] for h in hits]
            rows.append({"ID": c["id"], "Type": c["type"], "Top score": round(hits[0].score, 3),
                         "Rank of expected": (ids.index(c["expected_source"]) + 1)
                         if c["expected_source"] in ids else None})
        rdf = pd.DataFrame(rows)
        ans = rdf[rdf["Type"] != "out_of_dataset"]
        ood = rdf[rdf["Type"] == "out_of_dataset"]
        m = st.columns(4)
        for col, k in zip(m[:3], (1, 3, 5)):
            col.metric(f"Hit@{k}", f"{(ans['Rank of expected'] <= k).mean():.0%}")
        m[3].metric("MRR", f"{(1 / ans['Rank of expected']).fillna(0).mean():.2f}")
        lo_ans, hi_ood = ans["Top score"].min(), ood["Top score"].max()
        verdict = (
            "A threshold between these separates them at the retrieval stage."
            if hi_ood < lo_ans else
            "They overlap, so near-topic questions (e.g. a fee the dataset doesn't list) pass the gate "
            "and the strict prompt has to refuse them. Keep the threshold below the lowest answerable score."
        )
        st.caption(
            f"Threshold check — lowest top score of an answerable question: **{lo_ans:.3f}**, "
            f"highest top score of an out-of-dataset question: **{hi_ood:.3f}**. {verdict}"
        )
        st.dataframe(rdf, width="stretch", hide_index=True)

        st.markdown("**2 · Full RAG run (calls the LLM once per answerable question)**")
        if st.button("▶️ Run full evaluation", disabled=pipeline is None):
            bar = st.progress(0.0, "Running…")
            df = evaluate(pipeline, cases, progress=lambda i, n: bar.progress(i / n, f"{i}/{n}"))
            bar.empty()
            st.session_state.eval = (df, summarise(df), llm.name)
        if "eval" in st.session_state:
            df, summary, name = st.session_state.eval
            cols = st.columns(len(summary))
            for col, (k, v) in zip(cols, summary.items()):
                col.metric(k, v)
            st.dataframe(df, width="stretch", hide_index=True)
            md = to_markdown(df, summary, name, top_k, threshold)
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Test report (.md)", md, "test_report.md", width="stretch")
            d2.download_button("⬇️ Results (.csv)", df.to_csv(index=False), "test_results.csv", width="stretch")

# ---------- dataset ----------
if view == VIEWS[2]:
    st.subheader("Cleaning summary")
    st.table(pd.Series(clean_report.as_dict(), name="Count"))
    st.subheader("Cleaned records")
    st.dataframe(clean_df, width="stretch", hide_index=True)

ui.install_chat_helpers()
