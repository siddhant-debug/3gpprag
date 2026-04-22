import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

# ── LLM (OpenAI-compatible local server) ──────────────────────────────────────
LLM_BASE_URL    = os.getenv("LLM_BASE_URL",    "http://192.168.1.80:8080/openai")
LLM_MODEL       = os.getenv("LLM_MODEL",       "google/gemma-4-e4b")
LLM_MAX_TOKENS  = int(os.getenv("LLM_MAX_TOKENS",  "800"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
API_KEY         = os.getenv("API_KEY", "your-api-key-here")

# ── Embedding (local sentence-transformers — no rate limits, 768-dim) ────────────
EMBED_MODEL      = os.getenv("EMBED_MODEL", "all-mpnet-base-v2")
EMBED_DIM        = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH_SIZE = 32

# ── Chunking ──────────────────────────────────────────────────────────────────
MAX_CHUNK_TOKENS  = int(os.getenv("MAX_CHUNK_TOKENS",   "350"))
CHUNK_OVERLAP     = int(os.getenv("CHUNK_OVERLAP",      "50"))

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K              = int(os.getenv("TOP_K",               "5"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS",  "1800"))

# ── Storage ───────────────────────────────────────────────────────────────────
CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma_db")
DB_URL      = os.getenv("DB_URL", "postgresql+asyncpg://user:password@localhost:5432/specdb")

# ── Prompt ────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a 3GPP specification expert.\n"
    "Answer using ONLY the provided context from 3GPP specs.\n"
    "If the answer is not in the context, say so explicitly.\n"
    "Always cite the clause ID when referencing spec content.\n"
    "Be concise and precise."
)
