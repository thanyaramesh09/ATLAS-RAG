from contextlib import asynccontextmanager
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse
import secrets
import logging
from starlette.concurrency import run_in_threadpool
from .config import Settings
from .models import AskRequest, ReindexRequest, Strategy
from .store import Store

@asynccontextmanager
async def lifespan(app):
    app.state.store = await run_in_threadpool(Store, Settings())
    yield

app=FastAPI(title="AtlasRAG",version="1.0.0",description="Hybrid retrieval and verified citations for internal documentation.",lifespan=lifespan)

@app.middleware("http")
async def authenticate(request:Request,call_next):
    token=app.state.store.s.api_token
    if token and request.url.path.startswith("/v1/"):
        if not secrets.compare_digest(request.headers.get("Authorization",""),f"Bearer {token}"):
            return JSONResponse(status_code=401,content={"detail":"Invalid or missing API token"})
    return await call_next(request)

def safe_error(exc):
    if isinstance(exc,(ValueError,UnicodeError)):
        return HTTPException(400,str(exc))
    logging.getLogger("atlasrag").warning("Request failed: %s",type(exc).__name__)
    return HTTPException(503,"Processing failed. Check provider configuration and service logs.")

@app.get("/health")
def health():
    s=app.state.store
    with s.lock:
        return {"status":"ready" if not s.needs_reindex else "reindex_required",
                "chunks":len(s.chunks),"strategy":s.strategy,"embedding_provider":s.s.embedding_provider,
                "llm_provider":s.s.llm_provider,"vector_backend":s.s.vector_backend}

@app.get("/v1/documents")
def documents():
    return {"documents":app.state.store.documents()}

@app.get("/v1/documents/{filename}/sections")
def document_sections(filename:str):
    import json
    with app.state.store.lock:
        for doc in app.state.store.document_rows():
            if doc["name"]==filename:
                return {"name":filename,"sections":json.loads(doc["sections"])}
    raise HTTPException(404,"Unknown document")

@app.get("/v1/duplicates")
def duplicates():
    with app.state.store.lock:
        return {"duplicates":app.state.store.duplicates}

@app.post("/v1/ingest")
async def ingest(files:list[UploadFile]=File(...), strategy:Strategy|None=Form(None)):
    store=app.state.store
    if len(files)>20:
        raise HTTPException(413,"Maximum 20 files per request")
    try:
        uploads=[]
        for file in files:
            raw=await file.read(store.s.max_upload_bytes+1)
            if len(raw)>store.s.max_upload_bytes:
                raise HTTPException(413,"File exceeds upload size limit")
            uploads.append((file.filename or "",raw))
        return await run_in_threadpool(store.update,uploads,strategy)
    except HTTPException:
        raise
    except Exception as exc:
        raise safe_error(exc) from exc
    finally:
        for file in files:
            await file.close()

@app.post("/v1/reindex")
def reindex(request:ReindexRequest):
    try:
        return app.state.store.update(strategy=request.strategy)
    except Exception as exc:
        raise safe_error(exc) from exc

@app.post("/v1/ask")
def ask(request:AskRequest):
    try:
        return app.state.store.ask(request)
    except Exception as exc:
        raise safe_error(exc) from exc
