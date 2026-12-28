"""SQLite is the authoritative document/chunk snapshot; Chroma is optional.

A new vector collection is staged before the transaction publishes a snapshot.
A process-wide lock ensures BM25, dense search and source metadata share one generation.
Run one API worker; a multi-worker deployment requires a distributed lock.
"""
import json
import sqlite3
import uuid
from dataclasses import asdict
from pathlib import Path
from threading import RLock
from .ingestion import load_document, build_chunks
from .models import Chunk, Section
from .providers import Providers
from .retrieval import Retriever

class Store:
    def __init__(self, settings):
        self.s = settings
        self.s.data_dir.mkdir(parents=True,exist_ok=True)
        self.db_path = self.s.data_dir/"atlasrag.sqlite3"
        self.lock = RLock()
        self.providers=Providers(settings)
        self.client=None
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS documents(name TEXT PRIMARY KEY, raw BLOB NOT NULL, sections TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS snapshot(id INTEGER PRIMARY KEY CHECK(id=1), generation TEXT, strategy TEXT,
              signature TEXT, chunks TEXT, duplicates TEXT);
            """)
        self.reload()

    def connect(self):
        db = sqlite3.connect(self.db_path,timeout=30)
        db.row_factory=sqlite3.Row
        return db

    def _chroma_client(self):
        if self.s.vector_backend!="chroma":
            return None
        if self.client is None:
            import chromadb
            self.client=chromadb.HttpClient(host=self.s.chroma_host,port=self.s.chroma_port)
        return self.client

    def _stage_collection(self, generation, chunks):
        client=self._chroma_client()
        if client is None or not chunks:
            return None
        name=f"atlasrag-{generation}"
        # Immutable generation: clean/re-create only if recovering an incomplete stage.
        existing={getattr(c,"name",c) for c in client.list_collections()}
        if name in existing:
            collection=client.get_collection(name=name)
            if collection.count()==len(chunks):
                return collection
            client.delete_collection(name=name)
        collection=client.create_collection(name=name,metadata={"hnsw:space":"cosine"})
        for i in range(0,len(chunks),128):
            batch=chunks[i:i+128]
            collection.add(ids=[c.id for c in batch],embeddings=[c.embedding for c in batch],
                documents=[c.text for c in batch],
                metadatas=[{k:v for k,v in c.metadata().items() if v is not None} for c in batch])
        if collection.count()!=len(chunks):
            raise RuntimeError("Vector snapshot count mismatch")
        return collection

    def reload(self):
        with self.lock,self.connect() as db:
            row=db.execute("SELECT * FROM snapshot WHERE id=1").fetchone()
            self.generation=row["generation"] if row else ""
            self.strategy=row["strategy"] if row else "recursive"
            self.chunks=[Chunk(**c) for c in json.loads(row["chunks"])] if row else []
            self.duplicates=json.loads(row["duplicates"]) if row else []
            self.needs_reindex=bool(row and row["signature"]!=self.s.embedding_signature)
            collection=self._stage_collection(self.generation,self.chunks) if self.chunks and not self.needs_reindex else None
            self.retriever=Retriever(self.chunks,self.providers,collection)

    def document_rows(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT name,raw,sections FROM documents ORDER BY name")]

    def documents(self):
        with self.lock:
            return [{"name":r["name"],"size_bytes":len(r["raw"]),
                     "sections":len(json.loads(r["sections"])),
                     "chunks":sum(c.document==r["name"] for c in self.chunks),
                     "duplicates_skipped":sum(d["skipped"]["document"]==r["name"] for d in self.duplicates)}
                    for r in self.document_rows()]

    def update(self, uploads=None, strategy=None):
        with self.lock:
            strategy=strategy or self.strategy
            docs={r["name"]:r for r in self.document_rows()}
            for filename,raw in uploads or []:
                filename=Path(filename.replace("\\","/")).name
                if not filename or filename in {".",".."}:
                    raise ValueError("Invalid filename")
                if len(raw)>self.s.max_upload_bytes:
                    raise ValueError(f"{filename} exceeds upload limit")
                sections=load_document(filename,raw)
                docs[filename]={"name":filename,"raw":raw,"sections":json.dumps([asdict(s) for s in sections],ensure_ascii=False)}
            normalized={name:[Section(**s) for s in json.loads(row["sections"])] for name,row in docs.items()}
            chunks,duplicates=build_chunks(normalized,strategy,self.s,self.providers)
            generation=uuid.uuid4().hex
            old_generation=self.generation
            collection=None
            try:
                collection=self._stage_collection(generation,chunks)
                retriever=Retriever(chunks,self.providers,collection)
                with self.connect() as db:
                    db.executemany("INSERT OR REPLACE INTO documents(name,raw,sections) VALUES(:name,:raw,:sections)",docs.values())
                    db.execute("INSERT OR REPLACE INTO snapshot VALUES(1,?,?,?,?,?)",
                        (generation,strategy,self.s.embedding_signature,json.dumps([asdict(c) for c in chunks]),json.dumps(duplicates)))
            except Exception:
                if self.client is not None:
                    try: self.client.delete_collection(name=f"atlasrag-{generation}")
                    except Exception: pass
                raise
            self.generation,self.strategy,self.chunks,self.duplicates=generation,strategy,chunks,duplicates
            self.retriever=retriever
            self.needs_reindex=False
            if self.client is not None and old_generation:
                try: self.client.delete_collection(name=f"atlasrag-{old_generation}")
                except Exception: pass
            return {"documents":len(docs),"chunks":len(chunks),"duplicates_skipped":len(duplicates),
                    "strategy":strategy,"generation":generation}

    def ask(self, request):
        from .generation import generate
        with self.lock:
            if self.needs_reindex:
                raise ValueError("Embedding provider changed; reindex the documents first.")
            hits=self.retriever.search(request,self.s)
            result=generate(request.question,hits,self.providers,self.s.retrieval_threshold)
            result.update({"question":request.question,"mode":request.mode,
                           "strategy":self.strategy,"generation":self.generation,
                           "embedding_provider":self.s.embedding_provider,"llm_provider":self.s.llm_provider,
                           "vector_backend":self.s.vector_backend})
            return result
