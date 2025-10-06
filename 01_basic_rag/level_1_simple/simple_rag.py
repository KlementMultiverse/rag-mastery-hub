"""
Simple RAG implementation with Grok API.

This is a basic, straightforward implementation of RAG without vector databases.
It demonstrates the core RAG concept: retrieve relevant documents and use them
to generate contextual answers.

Use Case: Quick prototyping, small document sets, educational purposes
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import re

# Add shared directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from base_rag import Document, RAGResponse, BaseRAGPipeline, BaseRetriever, BaseTextSplitter
from clients.grok_client import GrokClient, Message
from config import get_config
from logger import get_logger, setup_logging

logger = get_logger(__name__)


class SimpleTextSplitter(BaseTextSplitter):
    """
    Simple text splitter that splits on sentences or fixed character count.

    This implementation uses basic sentence detection and falls back to
    character-based splitting for very long sentences.
    """

    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks.

        Args:
            text: Text to split

        Returns:
            List of text chunks
        """
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)

        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            # If single sentence is too long, split it
            if sentence_length > self.chunk_size:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                    current_chunk = []
                    current_length = 0

                # Split long sentence into character chunks
                for i in range(0, len(sentence), self.chunk_size - self.chunk_overlap):
                    chunk = sentence[i:i + self.chunk_size]
                    if chunk.strip():
                        chunks.append(chunk.strip())
                continue

            # Check if adding this sentence would exceed chunk_size
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # Start new chunk with overlap
                overlap_text = ' '.join(current_chunk)
                if len(overlap_text) > self.chunk_overlap:
                    overlap_text = overlap_text[-self.chunk_overlap:]
                current_chunk = [overlap_text] if overlap_text else []
                current_length = len(overlap_text)

            current_chunk.append(sentence)
            current_length += sentence_length + 1  # +1 for space

        # Add remaining chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return [chunk.strip() for chunk in chunks if chunk.strip()]


class SimpleRetriever(BaseRetriever):
    """
    Simple keyword-based retriever using TF-IDF scoring.

    This retriever doesn't use embeddings or vector databases. Instead,
    it uses keyword matching and simple TF-IDF-like scoring.
    """

    def __init__(self, documents: List[Document]):
        """
        Initialize retriever with documents.

        Args:
            documents: List of documents to search
        """
        self.documents = documents
        self._preprocess_documents()

    def _preprocess_documents(self) -> None:
        """Preprocess documents for efficient search."""
        for doc in self.documents:
            # Store lowercase content for matching
            doc.metadata['_normalized_content'] = doc.content.lower()
            # Store words for keyword matching
            doc.metadata['_words'] = set(re.findall(r'\w+', doc.content.lower()))

    def _calculate_score(self, query: str, document: Document) -> float:
        """
        Calculate relevance score between query and document.

        Uses a simple scoring method:
        1. Keyword match count
        2. Phrase match bonus
        3. Position bonus (earlier matches score higher)

        Args:
            query: Search query
            document: Document to score

        Returns:
            Relevance score
        """
        query_lower = query.lower()
        content_lower = document.metadata.get('_normalized_content', '')
        doc_words = document.metadata.get('_words', set())

        score = 0.0

        # Exact phrase match (highest score)
        if query_lower in content_lower:
            score += 10.0
            # Bonus for position (earlier is better)
            position = content_lower.find(query_lower)
            position_score = max(0, 1.0 - (position / len(content_lower)))
            score += position_score * 2.0

        # Keyword matching
        query_words = set(re.findall(r'\w+', query_lower))
        if query_words:
            matched_words = query_words.intersection(doc_words)
            word_match_ratio = len(matched_words) / len(query_words)
            score += word_match_ratio * 5.0

        # Partial word matches
        for query_word in query_words:
            if len(query_word) > 3:  # Only for longer words
                for doc_word in doc_words:
                    if query_word in doc_word or doc_word in query_word:
                        score += 0.5

        return score

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Retrieve top-k most relevant documents.

        Args:
            query: Search query
            top_k: Number of documents to return

        Returns:
            List of documents sorted by relevance
        """
        if not self.documents:
            logger.warning("No documents to search")
            return []

        # Score all documents
        scored_docs = []
        for doc in self.documents:
            score = self._calculate_score(query, doc)
            if score > 0:
                # Create a copy with score
                doc_copy = Document(
                    content=doc.content,
                    metadata=doc.metadata.copy(),
                    id=doc.id,
                    score=score
                )
                scored_docs.append(doc_copy)

        # Sort by score (descending)
        scored_docs.sort(key=lambda x: x.score or 0, reverse=True)

        # Return top-k
        results = scored_docs[:top_k]

        logger.info(
            f"Retrieved {len(results)} documents for query",
            extra={"query": query[:50], "num_results": len(results)}
        )

        return results


class SimpleRAG(BaseRAGPipeline):
    """
    Simple RAG implementation without vector databases.

    This implementation demonstrates the basic RAG workflow:
    1. Load documents
    2. Split into chunks
    3. Retrieve relevant chunks using keyword matching
    4. Generate answer using Grok API

    Perfect for: Small document sets, prototyping, learning
    """

    def __init__(
        self,
        documents: Optional[List[Document]] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        grok_client: Optional[GrokClient] = None
    ):
        """
        Initialize Simple RAG.

        Args:
            documents: List of documents (can be added later)
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            grok_client: GrokClient instance (creates new if None)
        """
        # Initialize components
        self.text_splitter = SimpleTextSplitter(chunk_size, chunk_overlap)
        self.chunks: List[Document] = []
        self.grok_client = grok_client or GrokClient()

        # Process documents if provided
        if documents:
            self.add_documents(documents)

        # Initialize retriever
        self.retriever = SimpleRetriever(self.chunks)

        # Initialize base class
        super().__init__(
            retriever=self.retriever,
            llm=self.grok_client
        )

        logger.info("Initialized SimpleRAG")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the RAG system.

        Args:
            documents: List of documents to add
        """
        # Split documents into chunks
        new_chunks = self.text_splitter.split_documents(documents)
        self.chunks.extend(new_chunks)

        # Update retriever
        self.retriever = SimpleRetriever(self.chunks)
        self.retriever = self.retriever  # Update parent class retriever

        logger.info(
            f"Added {len(documents)} documents ({len(new_chunks)} chunks)",
            extra={"total_chunks": len(self.chunks)}
        )

    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Add text directly to the RAG system.

        Args:
            text: Text to add
            metadata: Optional metadata
        """
        doc = Document(content=text, metadata=metadata or {})
        self.add_documents([doc])

    def query(
        self,
        question: str,
        top_k: int = 3,
        temperature: float = 0.7,
        system_message: Optional[str] = None
    ) -> RAGResponse:
        """
        Query the RAG system.

        Args:
            question: Question to answer
            top_k: Number of relevant chunks to retrieve
            temperature: LLM temperature
            system_message: Optional system message for Grok

        Returns:
            RAGResponse with answer and sources
        """
        import time
        start_time = time.time()

        logger.info(f"Processing query: {question[:100]}")

        # Retrieve relevant documents
        relevant_docs = self.retriever.retrieve(question, top_k=top_k)

        if not relevant_docs:
            logger.warning("No relevant documents found")
            return RAGResponse(
                answer="I couldn't find any relevant information to answer your question.",
                sources=[],
                context="",
                metadata={"num_sources": 0},
                execution_time=time.time() - start_time
            )

        # Prepare context
        context = self._prepare_context(relevant_docs)

        # Create prompt
        prompt = self._create_prompt(question, context)

        # Generate answer using Grok
        messages = []
        if system_message:
            messages.append(Message.system(system_message))
        else:
            messages.append(Message.system(
                "You are a helpful assistant. Answer questions based on the provided context. "
                "If the context doesn't contain enough information, say so clearly."
            ))
        messages.append(Message.user(prompt))

        try:
            response = self.grok_client.chat_completion(
                messages=messages,
                temperature=temperature
            )
            answer = response.content

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            answer = f"Error generating answer: {str(e)}"

        # Create response
        execution_time = time.time() - start_time

        rag_response = RAGResponse(
            answer=answer,
            sources=relevant_docs,
            context=context,
            metadata={
                "num_sources": len(relevant_docs),
                "top_k": top_k,
                "temperature": temperature,
                "model": self.grok_client.config.model
            },
            execution_time=execution_time
        )

        logger.info(
            f"Query completed in {execution_time:.2f}s",
            extra={"execution_time": execution_time, "num_sources": len(relevant_docs)}
        )

        return rag_response

    def clear(self) -> None:
        """Clear all documents from the system."""
        self.chunks = []
        self.retriever = SimpleRetriever(self.chunks)
        logger.info("Cleared all documents")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the RAG system.

        Returns:
            Dictionary with statistics
        """
        return {
            "total_chunks": len(self.chunks),
            "chunk_size": self.text_splitter.chunk_size,
            "chunk_overlap": self.text_splitter.chunk_overlap,
            "model": self.grok_client.config.model
        }


# Example usage and demonstration
def main():
    """Demonstrate SimpleRAG usage."""
    setup_logging(level="INFO")

    # Sample documents about RAG
    sample_docs = [
        Document(
            content="""
            RAG (Retrieval-Augmented Generation) is a technique that enhances
            large language models by incorporating external knowledge. It works
            by retrieving relevant information from a knowledge base and using
            it to augment the model's response. This approach helps reduce
            hallucinations and provides more accurate, up-to-date information.
            """,
            metadata={"source": "rag_intro.txt", "topic": "RAG basics"}
        ),
        Document(
            content="""
            The RAG pipeline consists of three main steps:
            1) Indexing - documents are split into chunks and stored
            2) Retrieval - relevant chunks are retrieved based on the query
            3) Generation - the LLM generates an answer using the retrieved context
            This process ensures that responses are grounded in factual information.
            """,
            metadata={"source": "rag_pipeline.txt", "topic": "RAG process"}
        ),
        Document(
            content="""
            Vector databases like ChromaDB, Pinecone, and Weaviate are commonly
            used in RAG systems to store and retrieve document embeddings. They
            enable fast similarity search by comparing vector representations of
            queries and documents. However, simple keyword-based retrieval can
            also work well for small document sets.
            """,
            metadata={"source": "vector_dbs.txt", "topic": "Vector databases"}
        ),
    ]

    # Initialize SimpleRAG
    print("Initializing SimpleRAG...")
    rag = SimpleRAG(documents=sample_docs)

    # Show statistics
    stats = rag.get_stats()
    print(f"\nRAG Statistics:")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Chunk size: {stats['chunk_size']}")
    print(f"  Model: {stats['model']}")

    # Query examples
    questions = [
        "What is RAG?",
        "How does the RAG pipeline work?",
        "What vector databases are used in RAG?",
    ]

    for question in questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print('='*60)

        response = rag.query(question, top_k=2)

        print(f"\nAnswer:\n{response.answer}")
        print(f"\nSources used: {len(response.sources)}")
        for i, source in enumerate(response.sources, 1):
            print(f"  {i}. {source.metadata.get('source', 'Unknown')} "
                  f"(score: {source.score:.2f})")
        print(f"\nExecution time: {response.execution_time:.2f}s")


if __name__ == "__main__":
    main()
