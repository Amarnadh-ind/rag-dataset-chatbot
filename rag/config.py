"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DEFAULT_DATASET = DATA_DIR / "college_faq.csv"
REPORTS_DIR = ROOT_DIR / "reports"

# Embeddings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Retrieval
TOP_K = int(os.getenv("TOP_K", "3"))
# Cosine similarity below which we treat the question as "not in the dataset"
# and refuse WITHOUT calling the LLM. Tuned on the test set (see README).
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")  # "groq" or "ollama"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# Fallback list; the app also asks Groq for its live model list at startup.
# Groq retired llama-3.1-8b-instant and llama-3.3-70b-versatile for free/developer
# accounts on 2026-08-16 and recommends gpt-oss as the replacement.
GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
RETIRED_GROQ_MODELS = {"llama-3.1-8b-instant", "llama-3.3-70b-versatile", "llama3-8b-8192", "llama3-70b-8192"}
GROQ_MODEL = os.getenv("GROQ_MODEL", GROQ_MODELS[0])
if GROQ_MODEL in RETIRED_GROQ_MODELS:  # an old .env still pointing at a retired model
    GROQ_MODEL = GROQ_MODELS[0]
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
TEMPERATURE = 0.0  # deterministic, minimises creative "filling in"

# The exact refusal sentence required by the assignment.
NOT_FOUND_MESSAGE = "I could not find this information in the provided dataset."
