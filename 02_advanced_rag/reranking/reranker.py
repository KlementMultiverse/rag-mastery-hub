"""
Reranking module for RAG systems.

Rerankers improve retrieval quality by reordering retrieved documents
using more sophisticated models (cross-encoders) that jointly encode
the query and document.

Techniques:
- Cross-encoder reranking
- LLM-based reranking
- Score fusion

Use Case: Improving precision, reducing false positives, better ranking
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from base_rag import Document, BaseReranker
from clients.grok_client import GrokClient, Message
from logger import get_logger

logger = get_logger(__name__)


class CrossEncoderReranker(BaseReranker):
    """
    Cross-encoder based reranker.

    Uses transformer cross-encoders that jointly encode query and document
    for more accurate relevance scoring.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize cross-encoder reranker.

        Args:
            model_name: HuggingFace model name
        """
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError("Install: pip install sentence-transformers")

        self.model = CrossEncoder(model_name)
        self.model_name = model_name
        logger.info(f"Initialized CrossEncoderReranker with {model_name}")

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Document]:
        """
        Rerank documents using cross-encoder.

        Args:
            query: Search query
            documents: Documents to rerank
            top_k: Number of top documents to return

        Returns:
            Reranked documents
        """
        if not documents:
            return []

        # Prepare query-document pairs
        pairs = [(query, doc.content) for doc in documents]

        # Get relevance scores
        scores = self.model.predict(pairs)

        # Combine documents with new scores
        reranked_docs = []
        for doc, score in zip(documents, scores):
            reranked_doc = Document(
                content=doc.content,
                metadata=doc.metadata.copy(),
                id=doc.id,
                score=float(score)
            )
            reranked_doc.metadata['original_score'] = doc.score
            reranked_doc.metadata['rerank_score'] = float(score)
            reranked_docs.append(reranked_doc)

        # Sort by new scores
        reranked_docs.sort(key=lambda x: x.score or 0, reverse=True)

        result = reranked_docs[:top_k]
        logger.info(f"Reranked {len(documents)} documents to top {len(result)}")

        return result


class LLMReranker(BaseReranker):
    """
    LLM-based reranker using Grok.

    Uses the LLM to judge relevance of each document to the query.
    More expensive but can provide nuanced relevance judgments.
    """

    def __init__(self, grok_client: Optional[GrokClient] = None):
        """
        Initialize LLM reranker.

        Args:
            grok_client: GrokClient instance
        """
        self.grok_client = grok_client or GrokClient()
        logger.info("Initialized LLMReranker")

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Document]:
        """
        Rerank documents using LLM.

        Args:
            query: Search query
            documents: Documents to rerank
            top_k: Number of top documents to return

        Returns:
            Reranked documents
        """
        if not documents:
            return []

        # Score each document
        scored_docs = []
        for doc in documents:
            score = self._score_document(query, doc.content)
            reranked_doc = Document(
                content=doc.content,
                metadata=doc.metadata.copy(),
                id=doc.id,
                score=score
            )
            reranked_doc.metadata['original_score'] = doc.score
            reranked_doc.metadata['llm_score'] = score
            scored_docs.append(reranked_doc)

        # Sort by LLM scores
        scored_docs.sort(key=lambda x: x.score or 0, reverse=True)

        result = scored_docs[:top_k]
        logger.info(f"LLM reranked {len(documents)} documents to top {len(result)}")

        return result

    def _score_document(self, query: str, document: str) -> float:
        """
        Score a single document's relevance to query.

        Args:
            query: Search query
            document: Document content

        Returns:
            Relevance score (0-1)
        """
        prompt = f"""Rate the relevance of the following document to the query on a scale of 0-10,
where 0 is completely irrelevant and 10 is perfectly relevant.
Respond with ONLY the numeric score.

Query: {query}

Document: {document[:500]}...

Relevance score (0-10):"""

        messages = [Message.user(prompt)]

        try:
            response = self.grok_client.chat_completion(
                messages=messages,
                temperature=0.1,
                max_tokens=10
            )

            # Extract numeric score
            score_text = response.content.strip()
            score = float(score_text) / 10.0  # Normalize to 0-1

            return max(0.0, min(1.0, score))  # Clamp to [0, 1]

        except Exception as e:
            logger.warning(f"Error scoring document: {e}")
            return 0.5  # Default score


class FusionReranker(BaseReranker):
    """
    Fusion reranker combining multiple scoring methods.

    Uses reciprocal rank fusion to combine scores from different rerankers.
    """

    def __init__(
        self,
        rerankers: List[BaseReranker],
        weights: Optional[List[float]] = None
    ):
        """
        Initialize fusion reranker.

        Args:
            rerankers: List of rerankers to combine
            weights: Optional weights for each reranker
        """
        self.rerankers = rerankers
        self.weights = weights or [1.0] * len(rerankers)

        if len(self.weights) != len(self.rerankers):
            raise ValueError("Number of weights must match number of rerankers")

        logger.info(f"Initialized FusionReranker with {len(rerankers)} rerankers")

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Document]:
        """
        Rerank using reciprocal rank fusion.

        Args:
            query: Search query
            documents: Documents to rerank
            top_k: Number of top documents to return

        Returns:
            Reranked documents
        """
        if not documents:
            return []

        # Get rankings from each reranker
        rankings = []
        for reranker in self.rerankers:
            ranked = reranker.rerank(query, documents, top_k=len(documents))
            rankings.append(ranked)

        # Calculate fusion scores
        fusion_scores = {}
        k = 60  # Constant for RRF

        for weight, ranked_docs in zip(self.weights, rankings):
            for rank, doc in enumerate(ranked_docs, 1):
                if doc.id not in fusion_scores:
                    fusion_scores[doc.id] = 0.0
                fusion_scores[doc.id] += weight * (1.0 / (k + rank))

        # Create reranked documents with fusion scores
        doc_map = {doc.id: doc for doc in documents}
        reranked = []

        for doc_id, score in fusion_scores.items():
            doc = doc_map[doc_id]
            reranked_doc = Document(
                content=doc.content,
                metadata=doc.metadata.copy(),
                id=doc.id,
                score=score
            )
            reranked_doc.metadata['fusion_score'] = score
            reranked.append(reranked_doc)

        # Sort and return top-k
        reranked.sort(key=lambda x: x.score or 0, reverse=True)
        result = reranked[:top_k]

        logger.info(f"Fusion reranked {len(documents)} to top {len(result)}")
        return result


# Example usage
if __name__ == "__main__":
    from logger import setup_logging

    setup_logging(level="INFO")

    # Sample documents
    docs = [
        Document(content="RAG combines retrieval with generation.", score=0.8),
        Document(content="Vector databases store embeddings.", score=0.7),
        Document(content="Machine learning is fascinating.", score=0.6),
    ]

    query = "What is RAG?"

    # Test cross-encoder reranker
    print("Testing CrossEncoderReranker...")
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank(query, docs, top_k=2)

    for i, doc in enumerate(reranked, 1):
        print(f"{i}. Score: {doc.score:.4f} - {doc.content[:50]}")
