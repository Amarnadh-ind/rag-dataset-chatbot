"""Run the test set and write reports/test_report.md + reports/test_results.csv.

Usage:
    python evaluate.py                       # Groq, default model
    python evaluate.py --provider ollama --model llama3.2
    python evaluate.py --top-k 5 --threshold 0.3
"""
import argparse

from rag import config
from rag.data_loader import load_documents
from rag.evaluation import evaluate, load_test_cases, summarise, to_markdown
from rag.llm import make_client
from rag.pipeline import RAGPipeline
from rag.retriever import FaissRetriever, SentenceTransformerEmbedder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default=config.LLM_PROVIDER, choices=["groq", "ollama"])
    p.add_argument("--model", default=None)
    p.add_argument("--top-k", type=int, default=config.TOP_K)
    p.add_argument("--threshold", type=float, default=config.SIMILARITY_THRESHOLD)
    p.add_argument("--dataset", default=str(config.DEFAULT_DATASET))
    p.add_argument("--tests", default=str(config.ROOT_DIR / "tests" / "test_questions.json"))
    args = p.parse_args()

    docs, _, report = load_documents(args.dataset)
    print("Cleaning:", report.as_dict())
    retriever = FaissRetriever(SentenceTransformerEmbedder(config.EMBEDDING_MODEL), docs)
    llm = make_client(args.provider, args.model)
    pipeline = RAGPipeline(retriever, llm, args.top_k, args.threshold)

    cases = load_test_cases(args.tests)
    df = evaluate(pipeline, cases, progress=lambda i, n: print(f"  [{i}/{n}] done"))
    summary = summarise(df)

    config.REPORTS_DIR.mkdir(exist_ok=True)
    df.to_csv(config.REPORTS_DIR / "test_results.csv", index=False)
    md = to_markdown(df, summary, llm.name, args.top_k, args.threshold)
    (config.REPORTS_DIR / "test_report.md").write_text(md, encoding="utf-8")

    print("\nSummary")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nWrote {config.REPORTS_DIR / 'test_report.md'} and test_results.csv")


if __name__ == "__main__":
    main()
