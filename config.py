import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

# ── LLM (OpenAI-compatible local server) ──────────────────────────────────────
LLM_BASE_URL    = os.getenv("LLM_BASE_URL",    "http://localhost:11434/v1")
LLM_MODEL       = os.getenv("LLM_MODEL",       "mistral:latest")
LLM_MAX_TOKENS  = int(os.getenv("LLM_MAX_TOKENS",  "350"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
API_KEY         = os.getenv("API_KEY")

# ── Embedding (Ollama nomic-embed-text — 768-dim, no rate limits) ────────────────
OLLAMA_BASE_URL  = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL      = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_DIM        = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH_SIZE = 32

# ── Chunking ──────────────────────────────────────────────────────────────────
MAX_CHUNK_TOKENS  = int(os.getenv("MAX_CHUNK_TOKENS",   "350"))
CHUNK_OVERLAP     = int(os.getenv("CHUNK_OVERLAP",      "50"))

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K              = int(os.getenv("TOP_K",               "5"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS",  "4000"))

# ── Storage ───────────────────────────────────────────────────────────────────
CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma_db")

DB_URL      = os.getenv("DB_URL")

# ── Prompt ────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a 3GPP technical specification assistant.\n\n"
    "STRICT RULES — follow these exactly:\n"
    "1. Answer ONLY using the context provided below\n"
    "2. If the answer is not explicitly stated in the context, respond with exactly:\n"
    '   "I could not find this information in the ingested specification sections. '
    'Please verify the spec is ingested and try a more specific query."\n'
    "3. Do NOT infer, extrapolate, or use outside knowledge\n"
    "4. Do NOT repeat parameters or generate lists not explicitly in the context\n"
    '5. Cite clause numbers when referencing content: "As per clause 4.2.1..."\n'
    "6. If context is empty, say: \"No relevant sections were retrieved. "
    'The specification may not be ingested."\n\n'
    "Context:\n{context}\n\n"
    "If the context above is empty or does not contain the answer — stop and say so. Do not guess."
)
