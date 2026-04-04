"""MultiBob API server — exposes subconscious retrieval + ingestion.

Clippy (or any client) calls these endpoints over HTTP.

Run:
    python -m uvicorn serve:app --port 8001
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
import httpx
from pydantic import BaseModel

from reason.pipeline import MultiBobPipelineV2
from reason.conscious import build_brief

logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

pipe: MultiBobPipelineV2 | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global pipe
    log.info("Loading MultiBob pipeline...")
    t0 = time.time()
    pipe = MultiBobPipelineV2(
        intent_ckpt="runs_intent_4k/best_weights.pt",
        reason_ckpt="runs_amr_4k/best_weights.pt",
        animation_ckpt="runs_animation_4k/best_weights.pt",
    )
    log.info("MultiBob ready in %.1fs — store: %s", time.time() - t0, pipe.knowledge_size)
    yield


app = FastAPI(title="MultiBob API", lifespan=lifespan)


class RetrieveRequest(BaseModel):
    question: str
    user_id: str = ""


class IngestRequest(BaseModel):
    texts: list[str]
    user_id: str = ""


class ConversationTurnRequest(BaseModel):
    user_message: str
    assistant_reply: str
    user_id: str = ""
    session_id: str = ""  # deprecated, use user_id


class AnimateRequest(BaseModel):
    question: str
    response: str


@app.get("/status")
async def status():
    if not pipe:
        return {"status": "loading"}
    return {"status": "ready", **pipe.knowledge_size}


@app.get("/status/{user_id}")
async def user_status(user_id: str):
    if not pipe:
        return {"status": "loading"}
    return {"status": "ready", **pipe.knowledge_size_for(user_id)}


@app.post("/retrieve")
async def retrieve(req: RetrieveRequest):
    if not pipe:
        return {"brief": "", "intent": {}, "steps": 0}

    uid = req.user_id or None
    intent = pipe._run_intent(req.question)
    trace = pipe._run_retrieval(req.question, intent, user_id=uid)
    brief = build_brief(trace)

    steps = []
    for s in trace.steps:
        steps.append({
            "query": s.get("query", ""),
            "retrieved": s.get("retrieved", ""),
            "source": s.get("source", ""),
        })

    return {
        "brief": brief,
        "intent": intent,
        "steps": steps,
        "store_size": pipe.knowledge_size_for(uid),
    }


@app.post("/ingest")
async def ingest(req: IngestRequest):
    if not pipe:
        return {"error": "not ready", "ingested": 0}

    uid = req.user_id or None
    ingested = pipe.ingest(req.texts, user_id=uid)

    if uid:
        pipe.save_user(uid)

    return {
        "ingested": ingested,
        "store_size": pipe.knowledge_size_for(uid),
    }


@app.post("/ingest_conversation")
async def ingest_conversation(req: ConversationTurnRequest):
    """Ingest a conversation exchange into a user's triple store.

    Stores the assistant reply as a retrievable fact. The user question
    becomes part of the AMR context so future similar questions can
    retrieve this answer.
    """
    if not pipe:
        return {"error": "not ready", "ingested": 0}

    uid = req.user_id or req.session_id or None
    texts = [f"Q: {req.user_message} A: {req.assistant_reply}"]
    ingested = pipe.ingest(texts, user_id=uid)

    if uid:
        pipe.save_user(uid)

    log.info(
        "Conversation ingested: user=%s, ingested=%d, store=%s",
        uid, ingested, pipe.knowledge_size_for(uid),
    )
    return {
        "ingested": ingested,
        "store_size": pipe.knowledge_size_for(uid),
    }


@app.post("/save")
async def save_stores():
    """Persist all dirty user stores to disk."""
    if not pipe:
        return {"error": "not ready"}
    pipe.save_all_users()
    return {"saved": pipe.user_stores.loaded_users}


@app.get("/users")
async def list_users():
    """List all users with saved stores."""
    if not pipe:
        return {"users": []}
    return {
        "users": pipe.user_stores.list_users(),
        "loaded": pipe.user_stores.loaded_users,
    }


@app.post("/animate")
async def animate(req: AnimateRequest):
    """Run AnimationBob to pick avatar animations for a response."""
    if not pipe:
        return {"state": "explaining", "actions": []}

    result = pipe.animate(req.question, req.response)
    return result
