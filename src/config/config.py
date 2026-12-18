"""config 配置文件."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

from constants.exception import (
    DETAIL_INVALID_MEMORY_BUDGET,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE, override=False)


def _env(name: str, default: str | None = None) -> str:
    value = os.getenv(name)
    return value if value else (default if default is not None else "")


class _Settings(BaseModel):
    """系统运行时配置."""

    agent_key: str = _env("AGENT_KEY")
    agent_base_url: str = _env("AGENT_BASE_URL")
    agent_model: str = _env("AGENT_MODEL", "deepseek-chat")
    agent_temperature: float = float(_env("AGENT_TEMPERATURE", "0.0"))
    agent_recursion_limit: int = int(_env("AGENT_RECURSION_LIMIT", "24"))
    agent_timeout_seconds: float = float(_env("AGENT_TIMEOUT_SECONDS", "60"))
    memory_trigger_tokens: int = Field(
        default=int(_env("MEMORY_TRIGGER_TOKENS", "8000")),
        gt=0,
        validate_default=True,
    )
    memory_keep_tokens: int = Field(
        default=int(_env("MEMORY_KEEP_TOKENS", "3000")),
        gt=0,
        validate_default=True,
    )
    memory_summary_max_tokens: int = Field(
        default=int(_env("MEMORY_SUMMARY_MAX_TOKENS", "800")),
        gt=0,
        validate_default=True,
    )
    summary_max_output_tokens: int = int(
        _env("SUMMARY_MAX_OUTPUT_TOKENS", "1024")
    )
    chat_max_output_tokens: int = int(
        _env("CHAT_MAX_OUTPUT_TOKENS", "1024")
    )
    app_env: str = _env("APP_ENV", "development")
    server_host: str = _env("SERVER_HOST", "0.0.0.0")
    server_port: int = int(_env("SERVER_PORT", "8003"))
    server_keep_alive_seconds: int = int(_env("SERVER_KEEP_ALIVE_SECONDS", "5"))
    server_shutdown_timeout_seconds: int = int(
        _env("SERVER_SHUTDOWN_TIMEOUT_SECONDS", "30")
    )
    grpc_url: str = _env("IM_GRPC_URL", "linux:50051")
    grpc_time_out: int = int(_env("IM_GRPC_TIMEOUT_SECONDS", "5"))
    milvus_uri: str = _env("MILVUS_URI", "http://milvus:19530")
    embedding_model_id: str = _env(
        "EMBEDDING_MODEL_ID",
        "Qwen/Qwen3-Embedding-0.6B",
    )
    reranker_model_id: str = _env(
        "RERANKER_MODEL_ID",
        "Qwen/Qwen3-Reranker-0.6B",
    )
    embedding_dimension: int = int(_env("EMBEDDING_DIMENSION", "1024"))
    rag_device: str = _env("RAG_DEVICE", "cpu")
    # BM25 需要在建表时配置稀疏向量字段，使用新集合保留旧的纯向量集合。
    milvus_collection: str = _env(
        "MILVUS_HYBRID_COLLECTION", "group_message_child_chunks_hybrid"
    )
    mysql_url: str = Field(default=_env("MYSQL_URL"), exclude=True, repr=False)
    mysql_max_open_conns: int = int(_env("MYSQL_MAX_OPEN_CONNS", "50"))
    mysql_max_idle_conns: int = int(_env("MYSQL_MAX_IDLE_CONNS", "50"))
    mysql_conn_max_lifetime_seconds: int = int(
        _env("MYSQL_CONN_MAX_LIFETIME_SECONDS", "240")
    )
    mysql_slow_threshold_milliseconds: int = int(
        _env("MYSQL_SLOW_THRESHOLD_MILLISECONDS", "1000")
    )
    rag_parent_message_count: int = Field(
        default=int(_env("RAG_PARENT_MESSAGE_COUNT", "50")),
        gt=0,
        le=4096,
        validate_default=True,
    )
    rag_parent_max_chars: int = Field(
        default=int(_env("RAG_PARENT_MAX_CHARS", "2000")), ge=1, validate_default=True
    )
    rag_chunk_max_chars: int = Field(
        default=int(_env("RAG_CHUNK_MAX_CHARS", "500")), ge=1, validate_default=True
    )
    rag_message_max_chars: int = Field(
        default=int(_env("RAG_MESSAGE_MAX_CHARS", "100")), ge=1, validate_default=True
    )
    rag_timezone: str = _env("RAG_TIMEZONE", "Asia/Shanghai")
    rag_temporal_rank_weight: float = Field(
        default=float(_env("RAG_TEMPORAL_RANK_WEIGHT", "1")),
        ge=0,
        validate_default=True,
    )
    rag_rrf_k: int = int(_env("RAG_RRF_K", "60"))
    rag_candidate_top_k: int = int(_env("RAG_CANDIDATE_TOP_K", "10"))
    rag_rerank_input_top_n: int = int(_env("RAG_RERANK_INPUT_TOP_N", "10"))
    rag_final_top_n: int = int(_env("RAG_FINAL_TOP_N", "3"))
    llm_max_retries: int = int(_env("LLM_MAX_RETRIES", "2"))
    llm_retry_initial_delay_seconds: float = float(
        _env("LLM_RETRY_INITIAL_DELAY_SECONDS", "1")
    )
    llm_retry_max_delay_seconds: float = float(
        _env("LLM_RETRY_MAX_DELAY_SECONDS", "8")
    )
    cluster_max_output_tokens: int = int(_env("CLUSTER_MAX_OUTPUT_TOKENS", "3072"))

    kafka_bootstrap_servers: str = _env("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    kafka_index_topic: str = _env("KAFKA_INDEX_TOPIC", "group.index.pending")
    kafka_index_group: str = _env("KAFKA_INDEX_GROUP", "group-agent-indexer")
    kafka_index_max_attempts: int = int(_env("KAFKA_INDEX_MAX_ATTEMPTS", "3"))
    kafka_index_retry_initial_seconds: float = float(
        _env("KAFKA_INDEX_RETRY_INITIAL_SECONDS", "0.5")
    )
    kafka_index_retry_max_seconds: float = float(
        _env("KAFKA_INDEX_RETRY_MAX_SECONDS", "4")
    )
    snowflake_instance_id: str = "1"

    @model_validator(mode="after")
    def validate_memory_budget(self) -> "_Settings":
        """为近期对话和历史摘要保留足够的压缩空间."""
        if (
            self.memory_keep_tokens + self.memory_summary_max_tokens
            >= self.memory_trigger_tokens
        ):
            raise ValueError(DETAIL_INVALID_MEMORY_BUDGET)
        return self


settings = _Settings()
