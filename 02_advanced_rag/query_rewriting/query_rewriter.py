"""
Query Rewriting for improved RAG retrieval.

This module implements query rewriting techniques using LLMs to transform
user queries into more effective search queries. Techniques include:
- Query expansion
- Query decomposition
- Hypothetical Document Embeddings (HyDE)
- Multi-query generation

Use Case: Ambiguous queries, complex questions, improved recall
"""

import sys
from pathlib import Path
from typing import List, Optional, Dict, Any
from enum import Enum

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from base_rag import BaseQueryRewriter
from clients.grok_client import GrokClient, Message
from logger import get_logger

logger = get_logger(__name__)


class RewriteStrategy(Enum):
    """Query rewriting strategies."""
    EXPANSION = "expansion"  # Expand with synonyms and related terms
    DECOMPOSITION = "decomposition"  # Break into sub-questions
    HYDE = "hyde"  # Generate hypothetical documents
    CLARIFICATION = "clarification"  # Clarify ambiguous queries
    MULTI_QUERY = "multi_query"  # Generate multiple query variants


class LLMQueryRewriter(BaseQueryRewriter):
    """
    Query rewriter using LLM (Grok).

    Uses advanced prompting techniques to improve query quality
    for better retrieval results.
    """

    def __init__(self, grok_client: Optional[GrokClient] = None, temperature: float = 0.7):
        """
        Initialize query rewriter.

        Args:
            grok_client: GrokClient instance
            temperature: LLM temperature for rewriting
        """
        self.grok_client = grok_client or GrokClient()
        self.temperature = temperature
        logger.info("Initialized LLMQueryRewriter")

    def rewrite(
        self,
        query: str,
        context: Optional[str] = None,
        strategy: RewriteStrategy = RewriteStrategy.EXPANSION
    ) -> str:
        """
        Rewrite query using specified strategy.

        Args:
            query: Original query
            context: Optional context
            strategy: Rewriting strategy

        Returns:
            Rewritten query
        """
        if strategy == RewriteStrategy.EXPANSION:
            return self._expand_query(query)
        elif strategy == RewriteStrategy.HYDE:
            return self._hyde_rewrite(query)
        elif strategy == RewriteStrategy.CLARIFICATION:
            return self._clarify_query(query, context)
        else:
            return self._expand_query(query)

    def _expand_query(self, query: str) -> str:
        """Expand query with related terms."""
        prompt = f"""Rewrite the following query by expanding it with relevant synonyms,
related terms, and context that would help in searching a document database.
Keep it concise but comprehensive.

Original query: {query}

Expanded query:"""

        messages = [Message.user(prompt)]
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=self.temperature,
            max_tokens=200
        )

        rewritten = response.content.strip()
        logger.info(f"Expanded query: '{query}' -> '{rewritten}'")
        return rewritten

    def _hyde_rewrite(self, query: str) -> str:
        """Generate hypothetical document for query."""
        prompt = f"""Generate a hypothetical passage that would perfectly answer this question.
This will be used for semantic search.

Question: {query}

Hypothetical passage:"""

        messages = [Message.user(prompt)]
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=self.temperature,
            max_tokens=300
        )

        return response.content.strip()

    def _clarify_query(self, query: str, context: Optional[str]) -> str:
        """Clarify ambiguous query."""
        ctx = f"\nContext: {context}" if context else ""
        prompt = f"""Rewrite this query to be more specific and clear, removing ambiguity.{ctx}

Original query: {query}

Clarified query:"""

        messages = [Message.user(prompt)]
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=self.temperature,
            max_tokens=150
        )

        return response.content.strip()

    def generate_multi_queries(
        self,
        query: str,
        num_queries: int = 3
    ) -> List[str]:
        """
        Generate multiple query variations.

        Args:
            query: Original query
            num_queries: Number of variations

        Returns:
            List of query variations
        """
        prompt = f"""Generate {num_queries} different versions of the following query,
each focusing on different aspects or using different wording.
Return only the queries, one per line.

Original query: {query}

Alternative queries:"""

        messages = [Message.user(prompt)]
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=0.8,
            max_tokens=300
        )

        queries = [q.strip() for q in response.content.strip().split('\n') if q.strip()]
        return queries[:num_queries]

    def decompose_query(self, query: str) -> List[str]:
        """
        Decompose complex query into sub-questions.

        Args:
            query: Complex query

        Returns:
            List of sub-questions
        """
        prompt = f"""Break down this complex question into simpler sub-questions.
Each sub-question should be self-contained.
Return only the sub-questions, one per line.

Complex question: {query}

Sub-questions:"""

        messages = [Message.user(prompt)]
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=self.temperature,
            max_tokens=300
        )

        sub_questions = [q.strip() for q in response.content.strip().split('\n') if q.strip()]
        logger.info(f"Decomposed query into {len(sub_questions)} sub-questions")
        return sub_questions


# Example usage
if __name__ == "__main__":
    from logger import setup_logging

    setup_logging(level="INFO")

    rewriter = LLMQueryRewriter()

    # Test different strategies
    query = "What is RAG?"

    print("Original query:", query)
    print("\n1. Expanded:", rewriter.rewrite(query, strategy=RewriteStrategy.EXPANSION))
    print("\n2. HyDE:", rewriter._hyde_rewrite(query))
    print("\n3. Multi-query:")
    for i, q in enumerate(rewriter.generate_multi_queries(query), 1):
        print(f"   {i}. {q}")
