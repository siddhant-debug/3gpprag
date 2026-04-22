import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import config
from db.base import init_db
from retrieval.embedder import embed_query
from retrieval.vector_store import rebuild_all_bm25

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        await init_db()
    except Exception as exc:
        logger.warning("DB unavailable at startup (structured queries will fail): %s", exc)
    rebuild_all_bm25()
    try:
        logger.info("Warming up embedding model...")
        await embed_query("warmup")
        logger.info("Embedding model ready")
    except Exception as exc:
        logger.warning("Embedding warmup failed (model will load on first request): %s", exc)
    yield


app = FastAPI(title="3GPP RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.ingest import router as ingest_router  # noqa: E402
from api.ask import router as ask_router        # noqa: E402

app.include_router(ingest_router)
app.include_router(ask_router)


@app.get("/health")
async def health():
    return {"status": "ok", "model": config.LLM_MODEL, "embed_model": config.EMBED_MODEL}


static_path = Path(__file__).parent / "static"
if static_path.exists():
    app.mount("/", StaticFiles(directory=str(static_path), html=True), name="static")
