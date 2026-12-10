"""Step 9: evaluation of retrieval accuracy and grounded answer quality.

Metrics
- Retrieval Hit@k : for answerable questions, is the expected record among the top-k?
- MRR            : mean reciprocal rank of the expected record.
- Answer correct : answer contains every required key fact (numbers/phrases).
- Grounded       : answerable -> answered with the right source and correct facts;
                   out-of-dataset -> refused with the exact sentence (no hallucination).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import config
from .pipeline import RAGPipeline


def load_test_cases(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(s: str) -> str:
    # Some LLMs (e.g. Groq's gpt-oss models) write a narrow no-break space (U+202F) or
    # other Unicode spacing before units/numbers instead of a plain ASCII space. Strip
    # the "Rs " currency prefix and the "₹" symbol first (while whitespace still
    # separates words, so this can't eat into "hours"/"years"/etc.), then collapse
    # *all* Unicode whitespace - not just " " - so "30 April 2027" still matches
    # "30 April 2027": the fact is correct either way.
    s = s.lower().replace("₹", "")
    s = re.sub(r"\brs\s+", "", s)
    return re.sub(r"\s+", "", s)


def evaluate(pipeline: RAGPipeline, cases: list[dict], progress=None) -> pd.DataFrame:
    rows = []
    for i, case in enumerate(cases):
        resp = pipeline.ask(case["question"])
        retrieved_ids = [d.doc["id"] for d in resp.retrieved]
        cited_ids = [d.doc["id"] for d in resp.sources]
        answerable = case["type"] != "out_of_dataset"

        if answerable:
            hit = case["expected_source"] in retrieved_ids
            rr = 1 / (retrieved_ids.index(case["expected_source"]) + 1) if hit else 0.0
            facts_ok = (not resp.refused) and all(_norm(f) in _norm(resp.answer) for f in case["must_contain"])
            grounded = facts_ok and case["expected_source"] in cited_ids
        else:
            hit, rr = None, None
            facts_ok = resp.refused and resp.answer == config.NOT_FOUND_MESSAGE
            grounded = facts_ok

        rows.append(
            {
                "ID": case["id"],
                "Type": case["type"],
                "Question": case["question"],
                "Expected answer": case["expected_answer"],
                "Actual answer": resp.answer,
                "Top match score": round(resp.retrieved[0].score, 3) if resp.retrieved else None,
                "Retrieved ids": ", ".join(retrieved_ids),
                "Expected source": case["expected_source"] or "-",
                "Retrieval hit": hit,
                "Reciprocal rank": rr,
                "Answer correct": facts_ok,
                "Correctly grounded": grounded,
                "Refusal reason": resp.refusal_reason or "-",
                "Latency (s)": round(resp.latency_s, 2),
            }
        )
        if progress:
            progress(i + 1, len(cases))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict:
    ans = df[df["Type"] != "out_of_dataset"]
    ood = df[df["Type"] == "out_of_dataset"]
    return {
        "Questions": len(df),
        "Retrieval Hit@k": f"{ans['Retrieval hit'].mean():.0%}" if len(ans) else "-",
        "MRR": f"{ans['Reciprocal rank'].mean():.2f}" if len(ans) else "-",
        "Answerable correct": f"{int(ans['Answer correct'].sum())}/{len(ans)}",
        "Out-of-dataset refused": f"{int(ood['Correctly grounded'].sum())}/{len(ood)}",
        "Overall grounded": f"{int(df['Correctly grounded'].sum())}/{len(df)} ({df['Correctly grounded'].mean():.0%})",
    }


def _yn(v) -> str:
    return "-" if v is None or (isinstance(v, float) and pd.isna(v)) else ("✅ Yes" if v else "❌ No")


def to_markdown(df: pd.DataFrame, summary: dict, model: str, top_k: int, threshold: float) -> str:
    lines = [
        "# Test Report — RAG Dataset Chatbot",
        "",
        f"- **LLM:** {model}",
        f"- **Embedding model:** {config.EMBEDDING_MODEL}",
        f"- **Vector store:** FAISS (IndexFlatIP, cosine similarity)",
        f"- **Top-k:** {top_k} · **Similarity threshold:** {threshold}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in summary.items()],
        "",
        "## Results",
        "",
        "| # | Type | Question | Expected answer | Actual answer | Top score | Retrieved | Correctly grounded |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        actual = str(r["Actual answer"]).replace("\n", " ").replace("|", "/")
        lines.append(
            f"| {r['ID']} | {r['Type']} | {r['Question']} | {r['Expected answer']} | {actual} | "
            f"{r['Top match score']} | {r['Retrieved ids']} | {_yn(r['Correctly grounded'])} |"
        )
    lines += [
        "",
        "**How grounding is judged:** an answerable question counts as grounded only if the answer contains the",
        "required facts *and* cites the expected source record. An out-of-dataset question counts as grounded only",
        f'if the bot replies exactly: "{config.NOT_FOUND_MESSAGE}"',
    ]
    return "\n".join(lines)
