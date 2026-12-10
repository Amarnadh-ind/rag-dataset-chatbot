"""UI-layer tests: rendering helpers must escape everything that comes from data or the model."""
import streamlit as st

from ui import components as ui

EVIL = '<img src=x onerror=alert(1)><script>alert(2)</script>'


def _capture(monkeypatch):
    out = []
    monkeypatch.setattr(st, "html", lambda body, **kw: out.append(str(body)))
    return out


def test_record_cards_escape_dataset_text(monkeypatch):
    out = _capture(monkeypatch)
    ui.record_cards([{"id": EVIL, "score": 0.5, "text": f"Question: {EVIL}\nAnswer: ok"}])
    html = out[0]
    assert "<script>" not in html and "<img" not in html
    assert "&lt;script&gt;" in html and "<br>" in html          # newlines become <br>, markup is inert


def test_header_and_status_escape_names(monkeypatch):
    out = _capture(monkeypatch)
    assert "<script>" not in ui.header_html(EVIL, 3, EVIL, EVIL)
    ui.sidebar_status(3, EVIL, EVIL, True)
    ui.meta_line(0.5, EVIL)
    ui.welcome(EVIL)
    assert all("<script>" not in h and "<img" not in h for h in out)


def test_similarity_bar_is_clamped(monkeypatch):
    out = _capture(monkeypatch)
    ui.record_cards([{"id": 1, "score": 7.0, "text": "x"}, {"id": 2, "score": -3.0, "text": "y"}])
    assert "width:100.0%" in out[0] and "width:0.0%" in out[0]


def test_refusal_note_text_matches_original(monkeypatch):
    out = _capture(monkeypatch)
    ui.refusal_note("low_similarity")
    ui.refusal_note("llm_refused")
    assert "best match was below the similarity threshold — the LLM was not called" in out[0]
    assert "the LLM found no answer in the retrieved records" in out[1]


def test_theme_files_exist_and_js_has_no_markup():
    assert ui._CSS_PATH.read_text(encoding="utf-8").strip()
    js = ui._JS_PATH.read_text(encoding="utf-8")
    import re
    assert not re.search(r"<[/!A-Za-z]", js), "st.html's sanitiser drops scripts that contain tags"
