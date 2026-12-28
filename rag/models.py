from dataclasses import dataclass, asdict
from typing import Literal
from pydantic import BaseModel, Field

Strategy = Literal["fixed", "recursive", "semantic"]
Mode = Literal["hybrid", "dense", "sparse"]

@dataclass
class Section:
    heading: str
    text: str
    page: int | None = None

@dataclass
class Chunk:
    id: str
    document: str
    section: str
    page: int | None
    index: int
    strategy: str
    text: str
    embedding: list[float]

    def metadata(self):
        return {"id": self.id, "document": self.document, "section": self.section,
                "page": self.page, "chunk_index": self.index, "strategy": self.strategy,
                "character_count": len(self.text)}

@dataclass
class Hit:
    chunk: Chunk
    dense_score: float = 0
    sparse_score: float = 0
    fusion_score: float = 0
    relevance: float = 0

    def public(self):
        return {**self.chunk.metadata(), "text": self.chunk.text,
                "dense_score": round(self.dense_score, 4), "sparse_score": round(self.sparse_score, 4),
                "fusion_score": round(self.fusion_score, 6), "relevance": round(self.relevance, 4)}

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Mode = "hybrid"
    dense_weight: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=1, le=50)
    rerank: bool = True

class ReindexRequest(BaseModel):
    strategy: Strategy
