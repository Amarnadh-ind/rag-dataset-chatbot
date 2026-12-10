"""Step 7: the grounded RAG pipeline.

Hallucination is blocked at three layers:
  1. Retrieval gate  - if the best match is below SIMILARITY_THRESHOLD the LLM is never
                       called; we return the refusal sentence directly.
  2. Strict prompt   - the LLM sees ONLY the retrieved records and is told to refuse with
                       the exact sentence when they don't contain the answer. Temperature 0.
  3. Output check    - if the model refuses (even with slightly different wording) we
                       normalise to the exact sentence and show no sources, so a refusal
                       never looks like it is "backed" by a record.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import config
from .llm import LLMClient
from .retriever import FaissRetriever, RetrievedDoc

SYSTEM_PROMPT = f"""You are a question-answering assistant for a specific dataset.

Rules you must follow:
1. Answer using ONLY the information in the retrieved context below. Never use outside or general knowledge.
2. If the context does not contain the answer, reply with exactly this sentence and nothing else:
   "{config.NOT_FOUND_MESSAGE}"
3. Do not invent facts, numbers, dates, names or links. Do not guess.
4. If the context answers only part of the question, answer that part and say the rest is not in the dataset.
5. Keep the answer short and clear (1-4 sentences). Cite the record ids you used, like [Source 12].
"""

USER_TEMPLATE = """Retrieved context:
{context}

Question: {question}

Answer using only the retrieved context. If the context does not contain the answer, say: "{not_found}" Do not invent facts."""

_REFUSAL_PATTERNS = re.compile(
    r"could not find this information|not (available|present|mentioned|found) in the (provided )?(dataset|context)"
    r"|(dataset|context) does not (contain|mention|include)",
    re.IGNORECASE,
)


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: list[RetrievedDoc] = field(default_factory=list)  # records the answer is based on
    retrieved: list[RetrievedDoc] = field(default_factory=list)  # everything retrieved (for debugging/UI)
    refused: bool = False
    refusal_reason: str = ""  # "low_similarity" | "llm_refused" | ""
    latency_s: float = 0.0
    model: str = ""


def format_context(docs: list[RetrievedDoc]) -> str:
    return "\n\n".join(f"[Source {d.doc['id']}]\n{d.doc['text']}" for d in docs)


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL_PATTERNS.search(text))


class RAGPipeline:
    def __init__(
        self,
        retriever: FaissRetriever,
        llm: LLMClient,
        top_k: int = config.TOP_K,
        threshold: float = config.SIMILARITY_THRESHOLD,
    ):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.threshold = threshold

    def retrieve(self, question: str) -> list[RetrievedDoc]:
        return self.retriever.search(question, self.top_k)

    def ask(self, question: str) -> RAGResponse:
        start = time.perf_counter()
        question = question.strip()
        retrieved = self.retrieve(question)
        resp = RAGResponse(question=question, answer="", retrieved=retrieved, model=self.llm.name)

        # Layer 1: retrieval gate.
        relevant = [d for d in retrieved if d.score >= self.threshold]
        if not relevant:
            resp.answer = config.NOT_FOUND_MESSAGE
            resp.refused, resp.refusal_reason = True, "low_similarity"
            resp.latency_s = time.perf_counter() - start
            return resp

        # Layer 2: grounded generation on the relevant records only.
        user_msg = USER_TEMPLATE.format(
            context=format_context(relevant), question=question, not_found=config.NOT_FOUND_MESSAGE
        )
        answer = self.llm.chat(SYSTEM_PROMPT, user_msg)

        # Layer 3: normalise refusals.
        if is_refusal(answer) and len(answer) < 220:
            resp.answer = config.NOT_FOUND_MESSAGE
            resp.refused, resp.refusal_reason = True, "llm_refused"
        else:
            resp.answer = answer
            resp.sources = relevant
        resp.latency_s = time.perf_counter() - start
        return resp
