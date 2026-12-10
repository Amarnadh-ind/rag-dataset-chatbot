"""Small presentation helpers. Every value interpolated into HTML is escaped."""
from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

_CSS_PATH = Path(__file__).with_name("theme.css")
_JS_PATH = Path(__file__).with_name("chat_helpers.js")


def inject_theme() -> None:
    """Load the global stylesheet (scoped to Streamlit's own DOM, no external scripts)."""
    st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def install_chat_helpers() -> None:
    """'Jump to latest' button + scroll-to-bottom when a new message appears.

    Presentation only: it reads the DOM and never touches Streamlit state. If the installed
    Streamlit cannot run scripts through st.html the chat still works (the scroll container
    auto-scrolls natively and the button is simply absent).
    """
    try:
        st.html(f"<script>{_JS_PATH.read_text(encoding='utf-8')}</script>", unsafe_allow_javascript=True)
    except TypeError:
        pass


def scroll_container(height: int = 560):
    """Fixed-height, internally scrolling container that auto-scrolls to the newest message."""
    for kwargs in (
        {"height": height, "border": False, "key": "chat_scroll", "autoscroll": True},
        {"height": height, "border": False, "key": "chat_scroll"},
        {"height": height},
    ):
        try:
            return st.container(**kwargs)
        except TypeError:
            continue
    return st.container()


def brand() -> None:
    st.html(
        '<div class="brand">'
        '<div class="brand-logo"></div>'
        '<div><div class="brand-name">Dataset RAG Chatbot</div>'
        '<div class="brand-tag">Grounded answers · FAISS</div></div></div>'
    )


def sidebar_status(records: int, dataset: str, llm_name: str | None, ready: bool) -> None:
    dot = "ok" if ready else "warn"
    state = "Ready" if ready else "LLM not configured"
    st.html(
        '<div class="status-card">'
        f'<div class="status-row"><span class="dot {dot}"></span><b>{escape(state)}</b></div>'
        f'<div class="status-row muted">{records} records · {escape(dataset)}</div>'
        f'<div class="status-row muted">{escape(llm_name or "no LLM")}</div></div>'
    )


def header_html(dataset: str, records: int, embed_model: str, llm_name: str | None) -> str:
    return (
        '<div class="app-header"><div class="app-header-text">'
        '<div class="app-title">Dataset RAG Chatbot</div>'
        '<div class="app-sub">Intelligent conversations with your dataset.</div></div>'
        '<div class="pills">'
        f'<span class="pill ok"><span class="dot ok"></span>{escape(dataset)} · {records} records</span>'
        f'<span class="pill">{escape(embed_model)} + FAISS</span>'
        f'<span class="pill">{escape(llm_name or "no LLM")}</span></div></div>'
    )


def welcome(dataset: str) -> None:
    st.html(
        '<div class="welcome"><div class="welcome-orb"></div>'
        '<div class="welcome-title">Ask anything about your dataset</div>'
        f'<div class="welcome-sub">Answers come <b>only</b> from <b>{escape(dataset)}</b>. '
        'If the answer is not there, the bot says so instead of guessing.</div></div>'
    )
    st.html('<div class="try-label">Try asking</div>')


def refusal_note(reason: str) -> None:
    why = ("best match was below the similarity threshold — the LLM was not called"
           if reason == "low_similarity" else "the LLM found no answer in the retrieved records")
    st.html(f'<div class="refusal"><span class="refusal-icon">!</span>Refused: {escape(why)}.</div>')


def record_cards(sources: list[dict]) -> None:
    cards = []
    for s in sources:
        pct = max(0.0, min(1.0, float(s["score"]))) * 100
        text = escape(str(s["text"])).replace("\n", "<br>")
        cards.append(
            '<div class="rec"><div class="rec-top">'
            f'<span class="rec-id">Record #{escape(str(s["id"]))}</span>'
            f'<span class="rec-score">similarity <b>{float(s["score"]):.3f}</b></span></div>'
            f'<div class="rec-bar"><span style="width:{pct:.1f}%"></span></div>'
            f'<div class="rec-text">{text}</div></div>'
        )
    st.html("".join(cards))


def meta_line(latency_s: float, model: str) -> None:
    st.html(f'<div class="meta"><span>⏱ {latency_s:.2f}s</span><span class="sep">·</span>'
            f'<span>{escape(model)}</span></div>')
