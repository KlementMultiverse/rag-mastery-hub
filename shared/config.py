"""
Configuration management module for RAG Mastery Hub.

This module provides a centralized configuration system following SOLID principles:
- Single Responsibility: Each config class handles one domain
- Open/Closed: Extensible through inheritance
- Liskov Substitution: All configs implement BaseConfig
- Interface Segregation: Separate configs for different concerns
- Dependency Inversion: Depend on abstractions (BaseConfig)
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, List
from enum import Enum


class Environment(str, Enum):
    """Environment types for the application."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class LogLevel(str, Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class VectorDBProvider(str, Enum):
    """Supported vector database providers."""
    CHROMA = "chroma"
    PINECONE = "pinecone"
    WEAVIATE = "weaviate"
    QDRANT = "qdrant"
    MILVUS = "milvus"


class EmbeddingProvider(str, Enum):
    """Supported embedding providers."""
    OPENAI = "openai"
    COHERE = "cohere"
    HUGGINGFACE = "huggingface"
    VOYAGE = "voyage"
    JINA = "jina"


@dataclass
class BaseConfig(ABC):
    """
    Abstract base configuration class.

    All configuration classes should inherit from this and implement
    the validate() method to ensure configuration integrity.
    """

    @abstractmethod
    def validate(self) -> bool:
        """
        Validate the configuration.

        Returns:
            bool: True if configuration is valid

        Raises:
            ValueError: If configuration is invalid
        """
        pass

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


@dataclass
class GrokConfig(BaseConfig):
    """
    Configuration for Grok API (xAI).

    Attributes:
        api_key: Grok API key (from environment)
        base_url: Base URL for Grok API
        model: Model name to use
        temperature: Sampling temperature (0.0-2.0)
        max_tokens: Maximum tokens in response
        top_p: Nucleus sampling parameter
        timeout: Request timeout in seconds
        max_retries: Maximum number of retry attempts
        retry_delay: Delay between retries in seconds
    """
    api_key: str = field(default_factory=lambda: os.getenv("GROK_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv("GROK_BASE_URL", "https://api.x.ai/v1"))
    model: str = field(default_factory=lambda: os.getenv("GROK_MODEL", "grok-beta"))
    temperature: float = field(default_factory=lambda: float(os.getenv("GROK_TEMPERATURE", "0.7")))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("GROK_MAX_TOKENS", "2048")))
    top_p: float = field(default_factory=lambda: float(os.getenv("GROK_TOP_P", "0.9")))
    timeout: int = field(default_factory=lambda: int(os.getenv("GROK_TIMEOUT", "60")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("GROK_MAX_RETRIES", "3")))
    retry_delay: float = field(default_factory=lambda: float(os.getenv("GROK_RETRY_DELAY", "1.0")))
    stream: bool = field(default_factory=lambda: os.getenv("GROK_STREAM", "false").lower() == "true")

    def validate(self) -> bool:
        """Validate Grok configuration."""
        if not self.api_key:
            raise ValueError("GROK_API_KEY is required")
        if not self.base_url:
            raise ValueError("GROK_BASE_URL cannot be empty")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("Temperature must be between 0.0 and 2.0")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0.0 and 1.0")
        if self.timeout < 1:
            raise ValueError("timeout must be at least 1 second")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        return True


@dataclass
class EmbeddingConfig(BaseConfig):
    """
    Configuration for embedding models.

    Attributes:
        provider: Embedding provider to use
        model_name: Name of the embedding model
        api_key: API key for the provider
        dimension: Embedding dimension size
        batch_size: Batch size for embedding operations
        cache_embeddings: Whether to cache embeddings
        normalize: Whether to normalize embeddings
    """
    provider: EmbeddingProvider = field(
        default_factory=lambda: EmbeddingProvider(os.getenv("EMBEDDING_PROVIDER", "openai"))
    )
    model_name: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    api_key: str = field(default_factory=lambda: os.getenv("EMBEDDING_API_KEY", ""))
    dimension: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "1536")))
    batch_size: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_BATCH_SIZE", "100")))
    cache_embeddings: bool = field(
        default_factory=lambda: os.getenv("CACHE_EMBEDDINGS", "true").lower() == "true"
    )
    normalize: bool = field(default_factory=lambda: os.getenv("NORMALIZE_EMBEDDINGS", "true").lower() == "true")

    def validate(self) -> bool:
        """Validate embedding configuration."""
        if not self.model_name:
            raise ValueError("model_name is required")
        if self.dimension < 1:
            raise ValueError("dimension must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        # API key validation depends on provider
        if self.provider in [EmbeddingProvider.OPENAI, EmbeddingProvider.COHERE, EmbeddingProvider.VOYAGE]:
            if not self.api_key:
                raise ValueError(f"api_key is required for {self.provider.value}")
        return True


@dataclass
class VectorDBConfig(BaseConfig):
    """
    Configuration for vector databases.

    Attributes:
        provider: Vector DB provider to use
        collection_name: Name of the collection/index
        api_key: API key for cloud providers
        host: Host for self-hosted DBs
        port: Port for self-hosted DBs
        persist_directory: Directory for persistent storage
        distance_metric: Distance metric for similarity
        index_type: Type of index to use
    """
    provider: VectorDBProvider = field(
        default_factory=lambda: VectorDBProvider(os.getenv("VECTOR_DB_PROVIDER", "chroma"))
    )
    collection_name: str = field(default_factory=lambda: os.getenv("VECTOR_DB_COLLECTION", "rag_documents"))
    api_key: str = field(default_factory=lambda: os.getenv("VECTOR_DB_API_KEY", ""))
    environment: str = field(default_factory=lambda: os.getenv("VECTOR_DB_ENVIRONMENT", ""))
    host: str = field(default_factory=lambda: os.getenv("VECTOR_DB_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("VECTOR_DB_PORT", "6333")))
    persist_directory: str = field(
        default_factory=lambda: os.getenv("VECTOR_DB_PERSIST_DIR", "./data/vector_db")
    )
    distance_metric: str = field(default_factory=lambda: os.getenv("VECTOR_DB_DISTANCE", "cosine"))
    index_type: str = field(default_factory=lambda: os.getenv("VECTOR_DB_INDEX_TYPE", "hnsw"))

    def validate(self) -> bool:
        """Validate vector DB configuration."""
        if not self.collection_name:
            raise ValueError("collection_name is required")

        # Cloud providers need API keys
        if self.provider == VectorDBProvider.PINECONE:
            if not self.api_key:
                raise ValueError("api_key is required for Pinecone")
            if not self.environment:
                raise ValueError("environment is required for Pinecone")

        if self.distance_metric not in ["cosine", "euclidean", "dot", "l2"]:
            raise ValueError(f"Invalid distance_metric: {self.distance_metric}")

        return True


@dataclass
class RAGConfig(BaseConfig):
    """
    Configuration for RAG systems.

    Attributes:
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        top_k: Number of documents to retrieve
        similarity_threshold: Minimum similarity score
        use_reranking: Whether to use reranking
        reranker_model: Model to use for reranking
        use_query_rewriting: Whether to rewrite queries
        max_context_length: Maximum context length
    """
    chunk_size: int = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_OVERLAP", "200")))
    top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.7"))
    )
    use_reranking: bool = field(
        default_factory=lambda: os.getenv("RAG_USE_RERANKING", "false").lower() == "true"
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    use_query_rewriting: bool = field(
        default_factory=lambda: os.getenv("RAG_USE_QUERY_REWRITING", "false").lower() == "true"
    )
    max_context_length: int = field(default_factory=lambda: int(os.getenv("RAG_MAX_CONTEXT_LENGTH", "4000")))
    include_metadata: bool = field(
        default_factory=lambda: os.getenv("RAG_INCLUDE_METADATA", "true").lower() == "true"
    )

    def validate(self) -> bool:
        """Validate RAG configuration."""
        if self.chunk_size < 100:
            raise ValueError("chunk_size should be at least 100")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        if self.max_context_length < 100:
            raise ValueError("max_context_length should be at least 100")
        return True


@dataclass
class ApplicationConfig(BaseConfig):
    """
    Main application configuration.

    Attributes:
        environment: Application environment
        debug: Debug mode flag
        log_level: Logging level
        data_directory: Directory for data storage
        cache_directory: Directory for cache
        enable_telemetry: Whether to enable telemetry
        enable_metrics: Whether to enable metrics
    """
    environment: Environment = field(
        default_factory=lambda: Environment(os.getenv("APP_ENVIRONMENT", "development"))
    )
    debug: bool = field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")
    log_level: LogLevel = field(default_factory=lambda: LogLevel(os.getenv("LOG_LEVEL", "INFO")))
    data_directory: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "./data")))
    cache_directory: Path = field(default_factory=lambda: Path(os.getenv("CACHE_DIR", "./cache")))
    enable_telemetry: bool = field(
        default_factory=lambda: os.getenv("ENABLE_TELEMETRY", "false").lower() == "true"
    )
    enable_metrics: bool = field(
        default_factory=lambda: os.getenv("ENABLE_METRICS", "true").lower() == "true"
    )
    max_workers: int = field(default_factory=lambda: int(os.getenv("MAX_WORKERS", "4")))

    def validate(self) -> bool:
        """Validate application configuration."""
        # Create directories if they don't exist
        self.data_directory.mkdir(parents=True, exist_ok=True)
        self.cache_directory.mkdir(parents=True, exist_ok=True)

        if self.max_workers < 1:
            raise ValueError("max_workers must be at least 1")

        return True


@dataclass
class Config:
    """
    Master configuration container.

    This class aggregates all configuration objects and provides
    a single point of access to all settings.
    """
    app: ApplicationConfig = field(default_factory=ApplicationConfig)
    grok: GrokConfig = field(default_factory=GrokConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)

    def __post_init__(self) -> None:
        """Validate all configurations after initialization."""
        self.validate_all()

    def validate_all(self) -> bool:
        """
        Validate all configuration sections.

        Returns:
            bool: True if all configurations are valid

        Raises:
            ValueError: If any configuration is invalid
        """
        configs = [self.app, self.grok, self.embedding, self.vector_db, self.rag]
        for config in configs:
            config.validate()
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Convert entire configuration to dictionary."""
        return {
            "app": self.app.to_dict(),
            "grok": self.grok.to_dict(),
            "embedding": self.embedding.to_dict(),
            "vector_db": self.vector_db.to_dict(),
            "rag": self.rag.to_dict(),
        }

    @classmethod
    def from_env(cls) -> "Config":
        """
        Create configuration from environment variables.

        Returns:
            Config: Initialized configuration object
        """
        return cls()

    def __repr__(self) -> str:
        """String representation of config (sanitized for security)."""
        safe_dict = self.to_dict()
        # Mask sensitive values
        if "api_key" in safe_dict.get("grok", {}):
            safe_dict["grok"]["api_key"] = "***REDACTED***"
        if "api_key" in safe_dict.get("embedding", {}):
            safe_dict["embedding"]["api_key"] = "***REDACTED***"
        if "api_key" in safe_dict.get("vector_db", {}):
            safe_dict["vector_db"]["api_key"] = "***REDACTED***"
        return f"Config({safe_dict})"


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """
    Get or create the global configuration instance.

    This function implements the singleton pattern to ensure
    only one configuration object exists.

    Returns:
        Config: The global configuration instance
    """
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def reload_config() -> Config:
    """
    Reload configuration from environment variables.

    Useful for testing or when environment changes.

    Returns:
        Config: Newly created configuration instance
    """
    global _config
    _config = Config.from_env()
    return _config


if __name__ == "__main__":
    # Example usage and validation
    try:
        config = get_config()
        print("Configuration loaded successfully!")
        print(f"Environment: {config.app.environment.value}")
        print(f"Grok Model: {config.grok.model}")
        print(f"Vector DB: {config.vector_db.provider.value}")
        print(f"Embedding Provider: {config.embedding.provider.value}")
    except ValueError as e:
        print(f"Configuration error: {e}")
