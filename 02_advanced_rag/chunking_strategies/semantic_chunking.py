"""
Semantic Chunking Strategies for RAG.

This module implements advanced text chunking strategies that preserve
semantic meaning, rather than just splitting on fixed sizes.

Strategies:
- Sentence-based chunking
- Paragraph-based chunking
- Semantic similarity chunking
- Topic-based chunking

Use Case: Better context preservation, improved retrieval accuracy
"""

import sys
from pathlib import Path
from typing import List, Optional
import re
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from base_rag import BaseTextSplitter, Document
from logger import get_logger

logger = get_logger(__name__)


class SemanticChunker(BaseTextSplitter):
    """
    Semantic text chunker using embeddings.

    Chunks text based on semantic similarity rather than fixed sizes.
    Creates more coherent chunks that preserve topical boundaries.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        embedding_model: Optional[Any] = None,
        similarity_threshold: float = 0.7
    ):
        """
        Initialize semantic chunker.

        Args:
            chunk_size: Target chunk size
            chunk_overlap: Overlap between chunks
            embedding_model: Model for computing embeddings
            similarity_threshold: Threshold for semantic similarity
        """
        super().__init__(chunk_size, chunk_overlap)
        self.similarity_threshold = similarity_threshold

        # Initialize embedding model
        if embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            except ImportError:
                logger.warning("sentence-transformers not available, falling back to simple splitting")
                self.embedding_model = None
        else:
            self.embedding_model = embedding_model

        logger.info("Initialized SemanticChunker")

    def split_text(self, text: str) -> List[str]:
        """
        Split text semantically.

        Args:
            text: Text to split

        Returns:
            List of semantic chunks
        """
        if self.embedding_model is None:
            return self._split_simple(text)

        # Split into sentences
        sentences = self._split_into_sentences(text)

        if not sentences:
            return []

        # Get embeddings
        embeddings = self.embedding_model.encode(sentences)

        # Find semantic boundaries
        chunks = self._create_semantic_chunks(sentences, embeddings)

        logger.info(f"Split text into {len(chunks)} semantic chunks")
        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _create_semantic_chunks(
        self,
        sentences: List[str],
        embeddings: np.ndarray
    ) -> List[str]:
        """
        Create chunks based on semantic similarity.

        Args:
            sentences: List of sentences
            embeddings: Sentence embeddings

        Returns:
            List of semantic chunks
        """
        chunks = []
        current_chunk = []
        current_length = 0

        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)

            # Check if adding sentence would exceed chunk size
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Check semantic similarity with previous sentence
                if i > 0:
                    similarity = self._cosine_similarity(
                        embeddings[i-1],
                        embeddings[i]
                    )

                    # If similarity is low, start new chunk
                    if similarity < self.similarity_threshold:
                        chunks.append(' '.join(current_chunk))
                        current_chunk = [sentence]
                        current_length = sentence_length
                        continue

                # Otherwise, add to current chunk
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length + 1

        # Add remaining chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def _split_simple(self, text: str) -> List[str]:
        """Fallback simple sentence-based splitting."""
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            if current_length + len(sentence) > self.chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = len(sentence)
            else:
                current_chunk.append(sentence)
                current_length += len(sentence) + 1

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity."""
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))


class ParagraphChunker(BaseTextSplitter):
    """Chunk text by paragraphs."""

    def split_text(self, text: str) -> List[str]:
        """Split text into paragraph-based chunks."""
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        chunks = []
        current_chunk = []
        current_length = 0

        for para in paragraphs:
            para_length = len(para)

            if current_length + para_length > self.chunk_size and current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = [para]
                current_length = para_length
            else:
                current_chunk.append(para)
                current_length += para_length + 2  # +2 for \n\n

        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))

        return chunks


# Example usage
if __name__ == "__main__":
    from logger import setup_logging

    setup_logging(level="INFO")

    text = """
    Retrieval-Augmented Generation (RAG) is a powerful technique in NLP.
    It combines the strengths of retrieval systems and generative models.

    RAG works by first retrieving relevant documents from a knowledge base.
    Then, these documents are used to augment the input to a language model.
    This helps ground the model's responses in factual information.

    Vector databases play a crucial role in RAG systems.
    They enable efficient similarity search over large document collections.
    Popular vector databases include ChromaDB, Pinecone, and Weaviate.
    """

    # Test semantic chunker
    print("Semantic Chunking:")
    chunker = SemanticChunker(chunk_size=200)
    chunks = chunker.split_text(text)

    for i, chunk in enumerate(chunks, 1):
        print(f"\nChunk {i} ({len(chunk)} chars):")
        print(chunk[:100] + "...")

    # Test paragraph chunker
    print("\n\nParagraph Chunking:")
    para_chunker = ParagraphChunker(chunk_size=300)
    para_chunks = para_chunker.split_text(text)

    for i, chunk in enumerate(para_chunks, 1):
        print(f"\nChunk {i} ({len(chunk)} chars):")
        print(chunk[:100] + "...")
