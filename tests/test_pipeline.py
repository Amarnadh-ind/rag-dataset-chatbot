"""Offline unit tests: no model download and no API key needed.

A tiny bag-of-words embedder and a fake LLM stand in for the real ones, so these tests
check the plumbing (cleaning, indexing, the grounding gate, refusal handling).
Run:  pytest -q
"""
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from rag import config
from rag.data_loader import load_and_clean, load_documents
from rag.pipeline import RAGPipeline, is_refusal
from rag.retriever import FaissRetriever

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "college_faq.csv"


class BowEmbedder:
    """Hashing bag-of-words, L2-normalised. Good enough to test retrieval plumbing."""

    dim = 512

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class FakeLLM:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def chat(self, system, user):
        self.calls += 1
        assert "ONLY the information in the retrieved context" in system
        assert "[Source" in user
        return self.reply


@pytest.fixture(scope="module")
def docs():
    d, _, _ = load_documents(DATASET)
    return d


def test_cleaning_removes_bad_rows():
    df, report = load_and_clean(DATASET)
    assert report.rows_loaded == 53
    assert report.empty_rows_dropped == 1
    assert report.exact_duplicates_dropped == 1
    assert report.near_duplicates_dropped == 1
    assert report.rows_kept == 50 == len(df)
    assert not (df["answer"] == "").any()


def test_documents_contain_question_and_answer(docs):
    assert len(docs) == 50
    assert docs[0]["text"].startswith("Category: Admissions\nQuestion:")
    assert "Answer:" in docs[0]["text"]


def test_test_set_sources_exist(docs):
    ids = {d["id"] for d in docs}
    cases = json.loads((ROOT / "tests" / "test_questions.json").read_text(encoding="utf-8"))
    assert len(cases) >= 10
    for c in cases:
        if c["type"] != "out_of_dataset":
            assert c["expected_source"] in ids, c["id"]
            doc = next(d for d in docs if d["id"] == c["expected_source"])
            for fact in c["must_contain"]:
                assert fact.lower() in doc["text"].lower(), (c["id"], fact)


def test_retriever_finds_exact_question(docs):
    r = FaissRetriever(BowEmbedder(), docs)
    hits = r.search("What are the library timings?", top_k=3)
    assert hits[0].doc["id"] == "32"
    assert hits[0].score >= hits[-1].score


def test_low_similarity_refuses_without_calling_llm(docs):
    llm = FakeLLM("Paris")
    p = RAGPipeline(FaissRetriever(BowEmbedder(), docs), llm, top_k=3, threshold=0.99)
    resp = p.ask("What is the capital of France?")
    assert resp.answer == config.NOT_FOUND_MESSAGE
    assert resp.refused and resp.refusal_reason == "low_similarity"
    assert llm.calls == 0 and resp.sources == []


def test_llm_refusal_is_normalised(docs):
    llm = FakeLLM("Sorry, the context does not contain information about the principal.")
    p = RAGPipeline(FaissRetriever(BowEmbedder(), docs), llm, top_k=3, threshold=0.0)
    resp = p.ask("Who is the principal of GIT?")
    assert resp.answer == config.NOT_FOUND_MESSAGE
    assert resp.refusal_reason == "llm_refused" and resp.sources == []


def test_grounded_answer_keeps_sources(docs):
    llm = FakeLLM("The library is open 8 AM to 10 PM on weekdays [Source 32].")
    p = RAGPipeline(FaissRetriever(BowEmbedder(), docs), llm, top_k=3, threshold=0.0)
    resp = p.ask("What are the library timings?")
    assert not resp.refused and llm.calls == 1
    assert "32" in [s.doc["id"] for s in resp.sources]


def test_refusal_detector():
    assert is_refusal(config.NOT_FOUND_MESSAGE)
    assert not is_refusal("The fee is Rs 1,80,000 per year.")


def test_json_upload_generic_columns(tmp_path):
    f = tmp_path / "movies.json"
    f.write_text(json.dumps({"movies": [
        {"title": "A", "plot": "x"}, {"title": "A", "plot": "x"}, {"title": "B", "plot": ""}
    ]}))
    docs, df, rep = load_documents(f)
    assert rep.exact_duplicates_dropped == 1
    assert len(docs) == 2 and "title: A" in docs[0]["text"]
