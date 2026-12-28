from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()

@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    llm_provider: str = os.getenv("LLM_PROVIDER", "local")
    api_token: str = os.getenv("API_TOKEN", "")
    api_key: str = os.getenv("OPENAI_API_KEY", "")
    embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    vector_backend: str = os.getenv("VECTOR_BACKEND", "sqlite")
    chroma_host: str = os.getenv("CHROMA_HOST", "localhost")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8001"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    dedup_threshold: float = float(os.getenv("DEDUP_THRESHOLD", "0.95"))
    retrieval_threshold: float = float(os.getenv("RETRIEVAL_THRESHOLD", "0.23"))
    top_k: int = int(os.getenv("TOP_K", "10"))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "5"))
    dense_weight: float = float(os.getenv("DENSE_WEIGHT", "0.7"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", "10485760"))

    def __post_init__(self):
        if self.embedding_provider not in {"local", "openai"} or self.llm_provider not in {"local", "openai"}:
            raise ValueError("Providers must be local or openai")
        if self.vector_backend not in {"sqlite", "chroma"}:
            raise ValueError("VECTOR_BACKEND must be sqlite or chroma")
        if "openai" in {self.embedding_provider, self.llm_provider} and not self.api_key.startswith("sk-"):
            raise ValueError("Set a valid OPENAI_API_KEY before selecting OpenAI providers")
        if not 0 <= self.overlap < self.chunk_size or self.chunk_size < 100:
            raise ValueError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE and CHUNK_SIZE >= 100")
        if not all(0 <= x <= 1 for x in (self.dedup_threshold, self.retrieval_threshold, self.dense_weight)):
            raise ValueError("Thresholds and weights must be in [0,1]")
        if self.top_k < 1 or self.rerank_top_k < 1 or self.max_upload_bytes < 1:
            raise ValueError("Limits must be positive")

    @property
    def embedding_signature(self):
        return "local-hash-v1-512" if self.embedding_provider == "local" else f"openai:{self.embedding_model}"
