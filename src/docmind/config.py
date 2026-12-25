"""Runtime settings, read from environment variables prefixed with DOCMIND_."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["none", "groq", "openai", "gemini", "ollama"]
ReasoningEffort = Literal["none", "low", "medium", "high"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DOCMIND_", extra="ignore")

    embedding_backend: Literal["e5", "hashing"] = "e5"
    embedding_model: str = "intfloat/multilingual-e5-small"

    vector_backend: Literal["memory", "qdrant"] = "memory"
    qdrant_url: str | None = None
    qdrant_collection: str = "docmind"
    index_dir: Path = Path("data/index")

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    rrf_k: int = 60

    reranker: Literal["none", "cross_encoder"] = "cross_encoder"
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    rerank_candidates: int = 20  # hybrid pool size handed to the reranker

    agent_max_steps: int = 4  # tool-calling rounds before a forced final answer
    agent_doc_top_k: int = 4  # passages per doc_search call
    agent_web_search: bool = True  # Wikipedia search tool
    chat_memory_turns: int = 6  # Q&A turns kept per session
    chat_max_sessions: int = 1000  # least recently used sessions are evicted beyond this

    grounding: bool = True  # check LLM answers for uncited / unsupported claims
    grounding_min_support: float = 0.5  # sigmoid(cross-encoder logit); calibrated in PROGRESS

    llm_provider: LLMProvider = "none"
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    # Override the provider's endpoint, e.g. a local Ollama/vLLM/LM Studio OpenAI-compatible URL
    llm_base_url: str | None = None
    # None = 30 s for hosted APIs, 300 s for ollama (CPU inference is slow)
    llm_timeout_s: float | None = None
    # Sent as `reasoning_effort` when set; "none" turns thinking off on hybrid models
    llm_reasoning_effort: ReasoningEffort | None = None
    llm_max_retries: int = 3  # on 429 / 5xx / network errors, with backoff
    # USD per 1M tokens for the cost estimate; None = built-in price list (telemetry.PRICES)
    llm_price_input: float | None = None
    llm_price_output: float | None = None
    # Default for queries that don't set `rewrite`; needs an LLM. Off until Phase 3 measures it.
    query_rewrite: bool = False

    request_log: Path | None = None  # JSONL, one line per request (no question/answer text)
    rate_limit_per_minute: int = 0  # per client IP on the work endpoints; 0 = unlimited
    read_only: bool = False  # refuse uploads and deletions (public demos)
    preload_dir: Path | None = None  # ingest this folder at startup (demo deployments)
    web_dir: Path = Path("web/out")  # built UI, served at / when it exists


@lru_cache
def get_settings() -> Settings:
    return Settings()
