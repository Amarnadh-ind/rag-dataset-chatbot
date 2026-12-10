"""Steps 1 & 2: load a CSV/JSON dataset, clean it, and turn each record into a searchable document."""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Union

import pandas as pd

Source = Union[str, Path, IO[bytes], IO[str]]


@dataclass
class CleaningReport:
    rows_loaded: int = 0
    empty_rows_dropped: int = 0
    exact_duplicates_dropped: int = 0
    near_duplicates_dropped: int = 0
    rows_kept: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "Rows loaded": self.rows_loaded,
            "Rows with missing text dropped": self.empty_rows_dropped,
            "Exact duplicates dropped": self.exact_duplicates_dropped,
            "Near-duplicates dropped": self.near_duplicates_dropped,
            "Rows kept": self.rows_kept,
        }


def _read_raw(source: Source, filename: str | None = None) -> pd.DataFrame:
    """Read CSV or JSON from a path or an uploaded file object."""
    name = (filename or str(getattr(source, "name", source))).lower()
    if name.endswith(".json"):
        raw = source.read() if hasattr(source, "read") else Path(source).read_text(encoding="utf-8")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        if isinstance(data, dict):  # e.g. {"faqs": [...]} -> take the first list value
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        return pd.json_normalize(data)
    if name.endswith(".csv"):
        return pd.read_csv(source, dtype=str, keep_default_na=True, encoding="utf-8")
    raise ValueError("Unsupported file type. Please use a .csv or .json file.")


def _normalise_text(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip()


def _dedupe_key(text: str) -> str:
    """Lower-case, punctuation-free form used to spot near-duplicates."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def detect_text_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Find question/answer-style columns, if the dataset has them."""
    cols = {c.lower().strip(): c for c in df.columns}
    q = next((cols[c] for c in ("question", "questions", "query", "title", "q") if c in cols), None)
    a = next((cols[c] for c in ("answer", "answers", "response", "description", "a", "content") if c in cols), None)
    return q, a


def load_and_clean(source: Source, filename: str | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Load the dataset and clean missing / duplicate records."""
    report = CleaningReport()
    df = _read_raw(source, filename)
    report.rows_loaded = len(df)
    df.columns = [str(c).strip() for c in df.columns]

    # Normalise every text cell (strip, collapse whitespace, NaN -> "").
    df = df.apply(lambda col: col.map(_normalise_text))

    q_col, a_col = detect_text_columns(df)
    content_cols = [c for c in (q_col, a_col) if c] or [c for c in df.columns if c.lower() != "id"]

    # 1. Missing values: a Q&A row without an answer cannot answer anything.
    if a_col:
        mask_empty = df[a_col] == ""
        if q_col:
            mask_empty |= df[q_col] == ""
    else:
        mask_empty = (df[content_cols] == "").all(axis=1)
    report.empty_rows_dropped = int(mask_empty.sum())
    df = df[~mask_empty]

    # 2. Exact duplicates (ignoring the id column).
    compare_cols = [c for c in df.columns if c.lower() != "id"]
    before = len(df)
    df = df.drop_duplicates(subset=compare_cols)
    report.exact_duplicates_dropped = before - len(df)

    # 3. Near-duplicates: same question after normalising case/spaces/punctuation.
    key_col = q_col or content_cols[0]
    before = len(df)
    df = df[~df[key_col].map(_dedupe_key).duplicated()]
    report.near_duplicates_dropped = before - len(df)

    df = df.reset_index(drop=True)
    if "id" not in [c.lower() for c in df.columns]:
        df.insert(0, "id", [str(i + 1) for i in range(len(df))])
    report.rows_kept = len(df)
    return df, report


def build_documents(df: pd.DataFrame) -> list[dict]:
    """Turn each row into one text chunk plus metadata.

    FAQ rows are short, so one row = one chunk keeps each answer intact and makes the
    source citation exact. For other datasets every non-empty column is included as
    "column: value" so the embedding still sees all useful fields.
    """
    q_col, a_col = detect_text_columns(df)
    id_col = next(c for c in df.columns if c.lower() == "id")
    docs = []
    for _, row in df.iterrows():
        if q_col and a_col:
            parts = []
            if "category" in [c.lower() for c in df.columns]:
                cat_col = next(c for c in df.columns if c.lower() == "category")
                parts.append(f"Category: {row[cat_col]}")
            parts += [f"Question: {row[q_col]}", f"Answer: {row[a_col]}"]
            title = row[q_col]
        else:
            parts = [f"{c}: {row[c]}" for c in df.columns if c != id_col and row[c]]
            title = next((row[c] for c in df.columns if c != id_col and row[c]), f"Row {row[id_col]}")
        docs.append({"id": str(row[id_col]), "title": title, "text": "\n".join(parts), "row": row.to_dict()})
    return docs


def load_documents(source: Source, filename: str | None = None):
    df, report = load_and_clean(source, filename)
    return build_documents(df), df, report


def read_uploaded(file_bytes: bytes, filename: str):
    """Helper for Streamlit uploads."""
    return load_documents(io.BytesIO(file_bytes), filename)
