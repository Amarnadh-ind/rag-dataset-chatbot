# 📚 Dataset RAG Chatbot

A Retrieval-Augmented Generation chatbot that answers questions **strictly from a supplied dataset**.
If the answer is not in the dataset, it replies exactly:

> I could not find this information in the provided dataset.

Built with **Pandas · Sentence Transformers · FAISS · Groq (GPT-OSS open-weight models) or Ollama · Streamlit**.

---

## Architecture

```mermaid
flowchart LR
    Q[User question] --> E[Embedding model<br/>all-MiniLM-L6-v2]
    E --> V[(FAISS index<br/>cosine similarity)]
    V --> K[Top-k records + scores]
    K --> G{Best score ≥<br/>threshold?}
    G -- no --> R[Refuse<br/>LLM not called]
    G -- yes --> P[Strict prompt:<br/>context + question]
    P --> L[LLM · temperature 0]
    L --> C{Refusal?}
    C -- yes --> R
    C -- no --> A[Grounded answer<br/>+ cited sources]
    R --> UI[Streamlit UI]
    A --> UI
```

### Three layers against hallucination

| Layer | What it does | Why |
|---|---|---|
| 1. Retrieval gate | If the best match is below `SIMILARITY_THRESHOLD`, refuse **without calling the LLM** | Off-topic questions ("capital of France?") never reach the model, so it can't fall back on general knowledge |
| 2. Strict prompt | LLM gets only the retrieved records, is told to use nothing else and to reply with the exact refusal sentence otherwise. Temperature 0 | Handles near-topic questions that pass the gate (e.g. "PhD fee" when only B.Tech/MCA fees exist) |
| 3. Output check | Any refusal-style reply is normalised to the exact sentence and shown with no sources | A refusal never looks "backed" by a record; makes grading consistent |

---

## Project structure

```
rag-dataset-chatbot/
├── app.py                  # Streamlit UI: Chat · Evaluation · Dataset views
├── app_classic.py          # the original plain UI (same logic) kept as a fallback
├── ui/                     # presentation layer only (theme, layout helpers)
│   ├── theme.css           # dark design system + responsive rules
│   ├── components.py       # header, record cards, status card (all values escaped)
│   └── chat_helpers.js     # "Jump to latest" button + scroll-on-new-message
├── evaluate.py             # CLI: runs the test set, writes reports/test_report.md
├── rag/
│   ├── config.py           # all settings (env-overridable)
│   ├── data_loader.py      # steps 1-2: load CSV/JSON, clean, build documents
│   ├── retriever.py        # steps 3-5: embeddings + FAISS + top-k search
│   ├── llm.py              # step 6: Groq and Ollama clients
│   ├── pipeline.py         # step 7: grounded RAG pipeline (3 safety layers)
│   └── evaluation.py       # step 9: Hit@k, MRR, correctness, grounding
├── data/
│   ├── college_faq.csv     # source dataset (53 raw rows → 50 clean)
│   └── README.md           # dataset description
├── tests/
│   ├── test_questions.json # 15 test questions with expected answers
│   ├── test_pipeline.py    # offline unit tests (no API key needed)
│   └── test_ui.py          # UI helpers escape dataset/model text
├── reports/                # generated test report + CSV
├── docs/screenshots/       # UI screenshots
├── requirements.txt
└── .env.example
```

---

## Setup

Requires **Python 3.10+**.

```bash
git clone <your-repo-url>
cd rag-dataset-chatbot
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Get a free API key at https://console.groq.com/keys, then:

```bash
cp .env.example .env        # Windows: copy .env.example .env
# edit .env and set GROQ_API_KEY=...
```

The first run downloads the embedding model (~90 MB) from Hugging Face.

**Fully offline alternative:** install [Ollama](https://ollama.com), run `ollama pull llama3.2`,
then pick **ollama** in the sidebar (or set `LLM_PROVIDER=ollama`).

## Run

```bash
streamlit run app.py
```

Opens at http://localhost:8501.

- **💬 Chat**: ask questions; expand *Sources used* to see the exact records and similarity scores.
- **📊 Evaluation**: retrieval-only metrics (free) and a full RAG test run with downloadable report.
- **🗂️ Dataset**: cleaning summary and the cleaned records.
- **Sidebar**: upload your own CSV/JSON, switch LLM provider/model, tune top-k and threshold.

## Test

```bash
pytest -q              # 14 offline unit tests: cleaning, indexing, refusal gate, JSON upload, safe HTML rendering
python evaluate.py     # full test set against the real models → reports/test_report.md
```

---

## Dataset handling

`college_faq.csv` is a synthetic FAQ for a fictional institute (see [data/README.md](data/README.md)).
Cleaning steps in `rag/data_loader.py`:

1. Normalise text: trim, collapse repeated whitespace, NaN → empty.
2. Drop rows missing a question or answer (**1 dropped**).
3. Drop exact duplicates (**1 dropped**).
4. Drop near-duplicates: same question after lower-casing and removing punctuation (**1 dropped**).

Each clean row becomes **one chunk**: `Category / Question / Answer`. FAQ answers are short, so
one row per chunk keeps every answer intact and makes citations exact. Uploaded datasets without
question/answer columns are converted to `column: value` lines so every field is searchable.

## Design choices

| Choice | Reason |
|---|---|
| `all-MiniLM-L6-v2` | Small (~90 MB), fast on CPU, strong on short semantic matching |
| FAISS `IndexFlatIP` on normalised vectors | Exact cosine search; for a few thousand rows exact search is instant, approximate indexes add nothing |
| Top-k = 3 | Enough to catch a paraphrase whose best record ranks 2nd, small enough to keep the prompt focused |
| Threshold = 0.35 | Starting value; check the *Threshold check* line in the Evaluation tab and keep it below the lowest answerable score |
| Temperature 0 | Removes creative variation; the same question gives the same answer |
| `openai/gpt-oss-20b` (default) | Groq's recommended replacement after it retired the Llama 3.x models for free accounts in Aug 2026. Reasoning effort is set to *low*: answering from 3 records needs little reasoning. The sidebar reads Groq's live model list, so a future retirement won't break the app |

## User interface

Premium dark UI built on Streamlit with a small CSS/JS layer in `ui/` (no extra dependencies).
The RAG pipeline, retrieval, LLM clients and session state are unchanged; the original UI is still
available as `streamlit run app_classic.py`.

- **Chat panel** scrolls on its own and jumps to the newest answer; the page never moves.
  A **Jump to latest** button appears when you scroll up, and the composer stays fixed at the bottom.
- **Bubbles**: your questions on the right, answers on the left in an elevated card, Markdown supported.
- **Sources / Retrieved records** open as cards with the record id, similarity score bar and exact text;
  refusals show *why* the bot refused (below threshold, or the LLM found nothing).
- **Sidebar** (collapsible): dataset upload, provider (Groq / Ollama), model, top-k, threshold, status card.
- **Views**: Chat · Evaluation · Dataset; **New chat** and sidebar **Clear chat** reset the conversation.
- Responsive from phone to 4K; respects *reduced motion*.

## Test report

The test set (`tests/test_questions.json`) has **15 questions**:
6 factual, 5 paraphrased, and 4 out-of-dataset, including two traps:

- **Q13 "PhD fee"**: near-topic (fees exist, PhD doesn't) — tests the prompt layer.
- **Q14 "hostel laundry fee"**: this row existed but had an empty answer and was removed during cleaning.

Run `python evaluate.py` to produce `reports/test_report.md` with expected answer, actual answer,
similarity score, retrieved records and a grounded yes/no per question, plus a summary
(Hit@k, MRR, correct answers, refusals).

### Results (Groq · `openai/gpt-oss-20b`, top-k 3, threshold 0.35)

| Metric | Value |
|---|---|
| Questions | 15 |
| Retrieval Hit@k | 100% |
| MRR | 1.00 |
| Answerable correct | 10/11 |
| Out-of-dataset refused | 4/4 |
| Overall grounded | 14/15 (93%) |

Full per-question table: [reports/test_report.md](reports/test_report.md) · raw data: [reports/test_results.csv](reports/test_results.csv)

**No hallucinations:** every out-of-dataset question, including both traps, got the exact refusal sentence.

**The one miss (Q11, "Can I sit for placements if I still have an arrear?")** was a safe failure: the
expected record says "backlogs", and the embedding model scored the word "arrear" too far from it
(0.257, below the 0.35 threshold), so the bot refused instead of guessing. A synonym list or
query rewriting would fix it; lowering the threshold globally would weaken the refusal gate.

*Grading note:* `gpt-oss` models put narrow no-break spaces (U+202F) inside phrases like "30 April 2027"
and "50 %". The grader strips all Unicode whitespace before comparing facts so correct answers are not
marked wrong.

## Screenshots

| Main interface | Grounded answer |
|---|---|
| ![Main interface](docs/screenshots/main_interface.png) | ![Grounded answer](docs/screenshots/answer.png) |

| Sources with similarity scores | Out-of-dataset refusal |
|---|---|
| ![Sources](docs/screenshots/sources_expanded.png) | ![Refusal](docs/screenshots/refusal.png) |

| Upload your own dataset | Model selection |
|---|---|
| ![Upload](docs/screenshots/upload_dataset.png) | ![Model selection](docs/screenshots/model_selection.png) |

| Evaluation view |
|---|
| ![Evaluation](docs/screenshots/evaluation.png) |

## Assignment checklist

| Requirement | Where |
|---|---|
| 1 Load & clean dataset | `rag/data_loader.py` · Dataset tab |
| 2 Prepare documents | `build_documents()` |
| 3 Embeddings (Sentence Transformers) | `rag/retriever.py` |
| 4 Vector index (FAISS) | `FaissRetriever` |
| 5 Top-k retrieval | `FaissRetriever.search()` |
| 6 LLM (Groq / Ollama) | `rag/llm.py` |
| 7 Grounding & refusal | `rag/pipeline.py` |
| 8 Streamlit UI | `app.py` |
| 9 Testing | `tests/`, `evaluate.py`, `reports/` |
| Bonus: source rows, similarity scores, citations | Chat → *Sources used* |
| Bonus: conversation history | Chat tab |
| Bonus: upload your own dataset | Sidebar |
| Bonus: multiple LLM options | Sidebar (live Groq model list + Ollama) |
| Bonus: evaluation page | Evaluation tab |

## Limitations & next steps

- Each question is answered on its own; a follow-up like "and for MCA?" is not rewritten using chat history.
  Next step: rewrite follow-ups into standalone questions before retrieval.
- The refusal check is pattern-based; an LLM-as-judge faithfulness check would be stricter.
- For large datasets, persist the FAISS index to disk and chunk long text fields.
