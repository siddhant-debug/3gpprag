import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import config
from db.base import init_db, get_db
from retrieval.embedder import embed_query
from retrieval.vector_store import rebuild_all_bm25

logger = logging.getLogger(__name__)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("[startup] %s — initialising DB", _ts())
    try:
        await init_db()
    except Exception as exc:
        logger.warning("[startup] DB unavailable (structured queries will fail): %s", exc)

    logger.info("[startup] %s — rebuilding BM25 indices", _ts())
    rebuild_all_bm25()

    logger.info("[startup] %s — rebuilding knowledge graph", _ts())
    try:
        from graph.store import rebuild_from_db
        async for session in get_db():
            await rebuild_from_db(session)
            break
    except Exception as exc:
        logger.warning("[startup] Graph rebuild failed (Graph RAG unavailable): %s", exc)

    try:
        logger.info("[startup] %s — warming up embedding model", _ts())
        await embed_query("warmup")
        logger.info("[startup] %s — embedding model ready", _ts())
    except Exception as exc:
        logger.warning("[startup] Embedding warmup failed (model will load on first request): %s", exc)

    logger.info("[startup] %s — server ready", _ts())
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
