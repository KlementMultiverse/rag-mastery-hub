"""
Base RAG (Retrieval-Augmented Generation) classes following SOLID principles.

This module provides abstract base classes and interfaces for building RAG systems:
- Single Responsibility: Each class has one clear purpose
- Open/Closed: Extensible through inheritance
- Liskov Substitution: All implementations follow base contracts
- Interface Segregation: Separate interfaces for different concerns
- Dependency Inversion: Depend on abstractions not concretions
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Protocol
from dataclasses import dataclass, field
from datetime import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from logger import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    """
    Represents a document with content and metadata.

    Attributes:
        content: The text content of the document
        metadata: Additional metadata about the document
        id: Unique identifier for the document
        embedding: Optional vector embedding
        score: Relevance score (used in retrieval)
    """
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: Optional[str] = None
    embedding: Optional[List[float]] = None
    score: Optional[float] = None

    def __post_init__(self):
        """Generate ID if not provided."""
        if self.id is None:
            import hashlib
            content_hash = hashlib.md5(self.content.encode()).hexdigest()
            self.id = f"doc_{content_hash[:12]}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary."""
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "score": self.score
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """Create document from dictionary."""
        return cls(
            content=data.get("content", ""),
            metadata=data.get("metadata", {}),
            id=data.get("id"),
            score=data.get("score")
        )


@dataclass
class RAGResponse:
    """
    Response from RAG system.

    Attributes:
        answer: Generated answer
        sources: List of source documents used
        context: Retrieved context
        metadata: Additional metadata about the response
        execution_time: Time taken to generate response
    """
    answer: str
    sources: List[Document] = field(default_factory=list)
    context: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    execution_time: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert response to dictionary."""
        return {
            "answer": self.answer,
            "sources": [doc.to_dict() for doc in self.sources],
            "context": self.context,
            "metadata": self.metadata,
            "execution_time": self.execution_time
        }


# Protocol for type hints (duck typing)
class Embedder(Protocol):
    """Protocol for embedding models."""

    def embed_text(self, text: str) -> List[float]:
        """Embed a single text."""
        ...

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts."""
        ...


class VectorStore(Protocol):
    """Protocol for vector stores."""

    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the store."""
        ...

    def search(self, query_embedding: List[float], top_k: int) -> List[Document]:
        """Search for similar documents."""
        ...


class LLM(Protocol):
    """Protocol for language models."""

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from prompt."""
        ...


# Abstract Base Classes
class BaseDocumentLoader(ABC):
    """
    Abstract base class for document loaders.

    Document loaders are responsible for loading documents from various sources
    (files, databases, APIs, etc.) and converting them to Document objects.
    """

    @abstractmethod
    def load(self) -> List[Document]:
        """
        Load documents from source.

        Returns:
            List of Document objects

        Raises:
            Exception: If loading fails
        """
        pass

    def load_with_metadata(self, extra_metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """
        Load documents and add extra metadata.

        Args:
            extra_metadata: Additional metadata to add to all documents

        Returns:
            List of Document objects with metadata
        """
        documents = self.load()
        if extra_metadata:
            for doc in documents:
                doc.metadata.update(extra_metadata)
        return documents


class BaseTextSplitter(ABC):
    """
    Abstract base class for text splitters.

    Text splitters divide documents into smaller chunks for processing.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize text splitter.

        Args:
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks.

        Args:
            text: Text to split

        Returns:
            List of text chunks
        """
        pass

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller documents.

        Args:
            documents: List of documents to split

        Returns:
            List of split documents
        """
        split_docs = []
        for doc in documents:
            chunks = self.split_text(doc.content)
            for i, chunk in enumerate(chunks):
                split_doc = Document(
                    content=chunk,
                    metadata={
                        **doc.metadata,
                        "chunk_index": i,
                        "parent_id": doc.id,
                        "total_chunks": len(chunks)
                    }
                )
                split_docs.append(split_doc)

        logger.info(
            f"Split {len(documents)} documents into {len(split_docs)} chunks",
            extra={"original_count": len(documents), "chunk_count": len(split_docs)}
        )

        return split_docs


class BaseRetriever(ABC):
    """
    Abstract base class for retrievers.

    Retrievers are responsible for finding relevant documents given a query.
    """

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Query string
            top_k: Number of documents to retrieve

        Returns:
            List of relevant documents with scores
        """
        pass

    def retrieve_with_threshold(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0
    ) -> List[Document]:
        """
        Retrieve documents above a score threshold.

        Args:
            query: Query string
            top_k: Number of documents to retrieve
            score_threshold: Minimum score threshold

        Returns:
            List of documents above threshold
        """
        documents = self.retrieve(query, top_k)
        filtered = [doc for doc in documents if (doc.score or 0) >= score_threshold]

        logger.debug(
            f"Filtered {len(documents)} documents to {len(filtered)} above threshold {score_threshold}"
        )

        return filtered


class BaseReranker(ABC):
    """
    Abstract base class for rerankers.

    Rerankers improve the ordering of retrieved documents using more
    sophisticated models (e.g., cross-encoders).
    """

    @abstractmethod
    def rerank(self, query: str, documents: List[Document], top_k: int = 5) -> List[Document]:
        """
        Rerank documents based on relevance to query.

        Args:
            query: Query string
            documents: List of documents to rerank
            top_k: Number of top documents to return

        Returns:
            Reranked list of documents
        """
        pass


class BaseQueryRewriter(ABC):
    """
    Abstract base class for query rewriters.

    Query rewriters transform user queries to improve retrieval quality.
    """

    @abstractmethod
    def rewrite(self, query: str, context: Optional[str] = None) -> str:
        """
        Rewrite query for better retrieval.

        Args:
            query: Original query
            context: Optional context for rewriting

        Returns:
            Rewritten query
        """
        pass

    def rewrite_multiple(self, query: str, num_variations: int = 3) -> List[str]:
        """
        Generate multiple query variations.

        Args:
            query: Original query
            num_variations: Number of variations to generate

        Returns:
            List of query variations
        """
        return [self.rewrite(query) for _ in range(num_variations)]


class BaseRAGPipeline(ABC):
    """
    Abstract base class for RAG pipelines.

    A RAG pipeline orchestrates the entire process:
    1. Query processing (optional rewriting)
    2. Document retrieval
    3. Context preparation
    4. Answer generation
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: Any,
        reranker: Optional[BaseReranker] = None,
        query_rewriter: Optional[BaseQueryRewriter] = None
    ):
        """
        Initialize RAG pipeline.

        Args:
            retriever: Retriever for finding relevant documents
            llm: Language model for generation
            reranker: Optional reranker for improving results
            query_rewriter: Optional query rewriter
        """
        self.retriever = retriever
        self.llm = llm
        self.reranker = reranker
        self.query_rewriter = query_rewriter

    @abstractmethod
    def query(self, question: str, **kwargs) -> RAGResponse:
        """
        Execute RAG query.

        Args:
            question: User question
            **kwargs: Additional parameters

        Returns:
            RAGResponse with answer and sources
        """
        pass

    def _prepare_context(self, documents: List[Document]) -> str:
        """
        Prepare context from retrieved documents.

        Args:
            documents: List of retrieved documents

        Returns:
            Formatted context string
        """
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"[Document {i}]")
            context_parts.append(doc.content)
            if doc.metadata:
                source = doc.metadata.get("source", "Unknown")
                context_parts.append(f"Source: {source}")
            context_parts.append("")  # Empty line between documents

        return "\n".join(context_parts)

    def _create_prompt(self, question: str, context: str) -> str:
        """
        Create prompt for LLM.

        Args:
            question: User question
            context: Retrieved context

        Returns:
            Formatted prompt
        """
        return f"""Answer the question based on the provided context. If the context doesn't contain enough information to answer the question, say so.

Context:
{context}

Question: {question}

Answer:"""

    def process_query(
        self,
        question: str,
        top_k: int = 5,
        use_reranking: bool = True,
        use_query_rewriting: bool = False,
        **kwargs
    ) -> RAGResponse:
        """
        Process query through the RAG pipeline.

        Args:
            question: User question
            top_k: Number of documents to retrieve
            use_reranking: Whether to use reranker
            use_query_rewriting: Whether to rewrite query
            **kwargs: Additional parameters for LLM

        Returns:
            RAGResponse
        """
        import time
        start_time = time.time()

        # Step 1: Query rewriting (optional)
        query = question
        if use_query_rewriting and self.query_rewriter:
            query = self.query_rewriter.rewrite(question)
            logger.info(f"Rewrote query: '{question}' -> '{query}'")

        # Step 2: Retrieve documents
        documents = self.retriever.retrieve(query, top_k=top_k * 2 if use_reranking else top_k)
        logger.info(f"Retrieved {len(documents)} documents")

        # Step 3: Rerank (optional)
        if use_reranking and self.reranker and len(documents) > 0:
            documents = self.reranker.rerank(query, documents, top_k=top_k)
            logger.info(f"Reranked to top {len(documents)} documents")

        # Step 4: Prepare context
        context = self._prepare_context(documents[:top_k])

        # Step 5: Generate answer
        prompt = self._create_prompt(question, context)
        answer = self.llm.generate(prompt, **kwargs) if hasattr(self.llm, 'generate') else str(self.llm)

        # Step 6: Create response
        execution_time = time.time() - start_time

        response = RAGResponse(
            answer=answer.strip(),
            sources=documents[:top_k],
            context=context,
            metadata={
                "original_query": question,
                "processed_query": query,
                "num_sources": len(documents),
                "reranked": use_reranking and self.reranker is not None,
                "query_rewritten": use_query_rewriting and self.query_rewriter is not None
            },
            execution_time=execution_time
        )

        logger.info(
            "RAG query completed",
            extra={
                "execution_time": execution_time,
                "num_sources": len(documents),
                "answer_length": len(answer)
            }
        )

        return response


class BaseEvaluator(ABC):
    """
    Abstract base class for RAG evaluators.

    Evaluators measure the quality of RAG systems.
    """

    @abstractmethod
    def evaluate(
        self,
        query: str,
        answer: str,
        ground_truth: Optional[str] = None,
        sources: Optional[List[Document]] = None
    ) -> Dict[str, float]:
        """
        Evaluate RAG response.

        Args:
            query: Original query
            answer: Generated answer
            ground_truth: Ground truth answer (if available)
            sources: Source documents used

        Returns:
            Dictionary of evaluation metrics
        """
        pass


if __name__ == "__main__":
    # Example usage showing the base classes
    print("Base RAG classes loaded successfully!")
    print("\nAvailable base classes:")
    print("- Document: Data structure for documents")
    print("- RAGResponse: Response structure")
    print("- BaseDocumentLoader: Load documents from sources")
    print("- BaseTextSplitter: Split documents into chunks")
    print("- BaseRetriever: Retrieve relevant documents")
    print("- BaseReranker: Rerank retrieved documents")
    print("- BaseQueryRewriter: Rewrite queries")
    print("- BaseRAGPipeline: Complete RAG pipeline orchestration")
    print("- BaseEvaluator: Evaluate RAG performance")

    # Create a sample document
    doc = Document(
        content="RAG stands for Retrieval-Augmented Generation.",
        metadata={"source": "example.txt", "page": 1}
    )
    print(f"\nSample Document ID: {doc.id}")
    print(f"Sample Document Dict: {doc.to_dict()}")
