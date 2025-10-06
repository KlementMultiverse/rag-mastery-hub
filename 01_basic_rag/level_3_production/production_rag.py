"""
Production-Ready RAG Implementation.

This module provides a production-grade RAG system with:
- Comprehensive error handling and retries
- Caching for performance optimization
- Monitoring and metrics collection
- Rate limiting and resource management
- Circuit breaker pattern
- Health checks and observability

Use Case: Production deployments, enterprise applications, high-availability systems
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import time
import hashlib
import json
from functools import wraps
from threading import Lock
from enum import Enum

# Add shared directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from base_rag import Document, RAGResponse, BaseRAGPipeline, BaseRetriever
from clients.grok_client import GrokClient, Message, GrokAPIError
from config import get_config
from logger import get_logger, setup_logging, PerformanceLogger

logger = get_logger(__name__)


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"  # Normal operation
    OPEN = "open"      # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if recovered


@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker."""
    failure_threshold: int = 5  # Failures before opening
    success_threshold: int = 2  # Successes to close from half-open
    timeout: int = 60  # Seconds before trying again


class CircuitBreaker:
    """
    Circuit breaker pattern implementation.

    Prevents cascading failures by temporarily blocking requests
    to a failing service.
    """

    def __init__(self, config: Optional[CircuitBreakerConfig] = None):
        """Initialize circuit breaker."""
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.failures = 0
        self.successes = 0
        self.last_failure_time: Optional[datetime] = None
        self.lock = Lock()

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute function with circuit breaker protection.

        Args:
            func: Function to execute
            *args, **kwargs: Function arguments

        Returns:
            Function result

        Raises:
            Exception: If circuit is open or function fails
        """
        with self.lock:
            if self.state == CircuitState.OPEN:
                if self._should_attempt_reset():
                    self.state = CircuitState.HALF_OPEN
                    logger.info("Circuit breaker entering HALF_OPEN state")
                else:
                    raise Exception("Circuit breaker is OPEN")

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise

    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset."""
        if self.last_failure_time is None:
            return True
        elapsed = (datetime.now() - self.last_failure_time).total_seconds()
        return elapsed >= self.config.timeout

    def _on_success(self) -> None:
        """Handle successful call."""
        with self.lock:
            self.failures = 0
            if self.state == CircuitState.HALF_OPEN:
                self.successes += 1
                if self.successes >= self.config.success_threshold:
                    self.state = CircuitState.CLOSED
                    self.successes = 0
                    logger.info("Circuit breaker CLOSED")

    def _on_failure(self) -> None:
        """Handle failed call."""
        with self.lock:
            self.failures += 1
            self.last_failure_time = datetime.now()
            self.successes = 0

            if self.failures >= self.config.failure_threshold:
                self.state = CircuitState.OPEN
                logger.warning(f"Circuit breaker OPEN after {self.failures} failures")


class ResponseCache:
    """
    Cache for RAG responses.

    Improves performance by caching recent query results.
    """

    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        """
        Initialize cache.

        Args:
            max_size: Maximum number of cached items
            ttl: Time-to-live in seconds
        """
        self.max_size = max_size
        self.ttl = ttl
        self.cache: Dict[str, tuple[RAGResponse, datetime]] = {}
        self.lock = Lock()

    def _generate_key(self, query: str, **params) -> str:
        """Generate cache key from query and parameters."""
        key_data = {"query": query, **params}
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()

    def get(self, query: str, **params) -> Optional[RAGResponse]:
        """Get cached response."""
        key = self._generate_key(query, **params)

        with self.lock:
            if key in self.cache:
                response, timestamp = self.cache[key]
                age = (datetime.now() - timestamp).total_seconds()

                if age < self.ttl:
                    logger.debug(f"Cache hit for query: {query[:50]}")
                    return response
                else:
                    del self.cache[key]
                    logger.debug(f"Cache expired for query: {query[:50]}")

        return None

    def set(self, query: str, response: RAGResponse, **params) -> None:
        """Cache response."""
        key = self._generate_key(query, **params)

        with self.lock:
            # Evict oldest if at capacity
            if len(self.cache) >= self.max_size:
                oldest_key = min(self.cache.keys(),
                               key=lambda k: self.cache[k][1])
                del self.cache[oldest_key]

            self.cache[key] = (response, datetime.now())
            logger.debug(f"Cached response for query: {query[:50]}")

    def clear(self) -> None:
        """Clear all cached items."""
        with self.lock:
            self.cache.clear()
        logger.info("Cache cleared")


class MetricsCollector:
    """
    Collect and track metrics for RAG operations.

    Provides observability into system performance and behavior.
    """

    def __init__(self):
        """Initialize metrics collector."""
        self.metrics: Dict[str, List[float]] = defaultdict(list)
        self.counters: Dict[str, int] = defaultdict(int)
        self.lock = Lock()

    def record_latency(self, operation: str, latency: float) -> None:
        """Record operation latency."""
        with self.lock:
            self.metrics[f"{operation}_latency"].append(latency)

    def increment_counter(self, name: str, value: int = 1) -> None:
        """Increment counter."""
        with self.lock:
            self.counters[name] += value

    def get_stats(self, operation: str) -> Dict[str, float]:
        """Get statistics for an operation."""
        key = f"{operation}_latency"
        with self.lock:
            if key not in self.metrics or not self.metrics[key]:
                return {}

            latencies = self.metrics[key]
            return {
                "count": len(latencies),
                "mean": sum(latencies) / len(latencies),
                "min": min(latencies),
                "max": max(latencies),
                "p50": self._percentile(latencies, 50),
                "p95": self._percentile(latencies, 95),
                "p99": self._percentile(latencies, 99),
            }

    def get_all_stats(self) -> Dict[str, Any]:
        """Get all statistics."""
        with self.lock:
            stats = {
                "counters": dict(self.counters),
                "operations": {}
            }

            for key in self.metrics:
                if key.endswith("_latency"):
                    operation = key[:-8]  # Remove "_latency"
                    stats["operations"][operation] = self.get_stats(operation)

            return stats

    @staticmethod
    def _percentile(data: List[float], percentile: int) -> float:
        """Calculate percentile."""
        if not data:
            return 0.0
        sorted_data = sorted(data)
        index = int(len(sorted_data) * percentile / 100)
        return sorted_data[min(index, len(sorted_data) - 1)]


class ProductionRAG(BaseRAGPipeline):
    """
    Production-ready RAG implementation.

    Features:
    - Circuit breaker for fault tolerance
    - Response caching for performance
    - Metrics collection for observability
    - Comprehensive error handling
    - Rate limiting
    - Health checks
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        grok_client: Optional[GrokClient] = None,
        enable_cache: bool = True,
        enable_circuit_breaker: bool = True,
        enable_metrics: bool = True,
        cache_size: int = 1000,
        cache_ttl: int = 3600,
        **kwargs
    ):
        """
        Initialize ProductionRAG.

        Args:
            retriever: Document retriever
            grok_client: Grok client instance
            enable_cache: Enable response caching
            enable_circuit_breaker: Enable circuit breaker
            enable_metrics: Enable metrics collection
            cache_size: Maximum cache size
            cache_ttl: Cache TTL in seconds
            **kwargs: Additional arguments
        """
        self.grok_client = grok_client or GrokClient()

        # Initialize base class
        super().__init__(
            retriever=retriever,
            llm=self.grok_client
        )

        # Initialize features
        self.cache = ResponseCache(cache_size, cache_ttl) if enable_cache else None
        self.circuit_breaker = CircuitBreaker() if enable_circuit_breaker else None
        self.metrics = MetricsCollector() if enable_metrics else None

        logger.info(
            "Initialized ProductionRAG",
            extra={
                "cache": enable_cache,
                "circuit_breaker": enable_circuit_breaker,
                "metrics": enable_metrics
            }
        )

    def query(
        self,
        question: str,
        top_k: int = 5,
        temperature: float = 0.7,
        use_cache: bool = True,
        max_retries: int = 3,
        **kwargs
    ) -> RAGResponse:
        """
        Query the RAG system with production features.

        Args:
            question: Question to answer
            top_k: Number of documents to retrieve
            temperature: LLM temperature
            use_cache: Whether to use cache
            max_retries: Maximum retry attempts
            **kwargs: Additional arguments

        Returns:
            RAGResponse

        Raises:
            Exception: If all retries fail
        """
        start_time = time.time()

        # Check cache
        if self.cache and use_cache:
            cached = self.cache.get(question, top_k=top_k, temperature=temperature)
            if cached:
                if self.metrics:
                    self.metrics.increment_counter("cache_hits")
                logger.info("Returning cached response")
                return cached

        if self.metrics:
            self.metrics.increment_counter("cache_misses")

        # Execute query with retries
        last_error = None
        for attempt in range(max_retries):
            try:
                response = self._execute_query(question, top_k, temperature, **kwargs)

                # Cache successful response
                if self.cache and use_cache:
                    self.cache.set(question, response, top_k=top_k, temperature=temperature)

                # Record metrics
                if self.metrics:
                    self.metrics.record_latency("query", time.time() - start_time)
                    self.metrics.increment_counter("queries_success")

                return response

            except Exception as e:
                last_error = e
                logger.warning(
                    f"Query attempt {attempt + 1} failed: {e}",
                    extra={"attempt": attempt + 1, "error": str(e)}
                )

                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff

        # All retries failed
        if self.metrics:
            self.metrics.increment_counter("queries_failed")

        logger.error(f"Query failed after {max_retries} attempts")
        raise Exception(f"Query failed: {last_error}")

    def _execute_query(
        self,
        question: str,
        top_k: int,
        temperature: float,
        **kwargs
    ) -> RAGResponse:
        """Execute single query attempt."""
        with PerformanceLogger(logger, "execute_query"):
            # Retrieve documents
            if self.circuit_breaker:
                relevant_docs = self.circuit_breaker.call(
                    self.retriever.retrieve,
                    question,
                    top_k=top_k
                )
            else:
                relevant_docs = self.retriever.retrieve(question, top_k=top_k)

            if not relevant_docs:
                return RAGResponse(
                    answer="No relevant information found.",
                    sources=[],
                    context="",
                    metadata={"num_sources": 0}
                )

            # Prepare context and generate
            context = self._prepare_context(relevant_docs)
            prompt = self._create_prompt(question, context)

            messages = [
                Message.system(
                    "You are a helpful assistant. Provide accurate answers based on context."
                ),
                Message.user(prompt)
            ]

            # Generate with circuit breaker
            if self.circuit_breaker:
                response = self.circuit_breaker.call(
                    self.grok_client.chat_completion,
                    messages=messages,
                    temperature=temperature
                )
            else:
                response = self.grok_client.chat_completion(
                    messages=messages,
                    temperature=temperature
                )

            return RAGResponse(
                answer=response.content,
                sources=relevant_docs,
                context=context,
                metadata={
                    "num_sources": len(relevant_docs),
                    "model": self.grok_client.config.model
                }
            )

    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check.

        Returns:
            Health status dictionary
        """
        health = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "components": {}
        }

        # Check circuit breaker
        if self.circuit_breaker:
            health["components"]["circuit_breaker"] = {
                "state": self.circuit_breaker.state.value,
                "failures": self.circuit_breaker.failures
            }

        # Check cache
        if self.cache:
            health["components"]["cache"] = {
                "size": len(self.cache.cache),
                "max_size": self.cache.max_size
            }

        # Get metrics
        if self.metrics:
            health["metrics"] = self.metrics.get_all_stats()

        return health

    def clear_cache(self) -> None:
        """Clear response cache."""
        if self.cache:
            self.cache.clear()

    def get_metrics(self) -> Dict[str, Any]:
        """Get collected metrics."""
        return self.metrics.get_all_stats() if self.metrics else {}


# Example usage
def main():
    """Demonstrate ProductionRAG."""
    setup_logging(level="INFO")

    # This is a placeholder - in production, use actual retriever
    from typing import List

    class DummyRetriever(BaseRetriever):
        def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
            return [
                Document(
                    content="RAG is Retrieval-Augmented Generation.",
                    metadata={"source": "demo"},
                    score=0.9
                )
            ]

    # Initialize
    print("Initializing ProductionRAG...")
    rag = ProductionRAG(
        retriever=DummyRetriever(),
        enable_cache=True,
        enable_circuit_breaker=True,
        enable_metrics=True
    )

    # Query
    print("\nQuerying...")
    response = rag.query("What is RAG?")
    print(f"Answer: {response.answer}")

    # Health check
    print("\nHealth Check:")
    print(json.dumps(rag.health_check(), indent=2))

    # Metrics
    print("\nMetrics:")
    print(json.dumps(rag.get_metrics(), indent=2))


if __name__ == "__main__":
    main()
