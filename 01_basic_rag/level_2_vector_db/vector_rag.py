"""
Vector Database RAG with ChromaDB and Pinecone support.

This implementation uses vector embeddings and vector databases for
semantic similarity search, providing more accurate retrieval than
keyword-based methods.

Supported Vector DBs:
- ChromaDB (local, easy to use)
- Pinecone (cloud-based, production-ready)

Use Case: Production systems, semantic search, large document collections
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import numpy as np

# Add shared directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from base_rag import Document, RAGResponse, BaseRAGPipeline, BaseRetriever
from clients.grok_client import GrokClient, Message
from config import get_config, VectorDBProvider
from logger import get_logger, setup_logging

logger = get_logger(__name__)


class EmbeddingModel:
    """
    Wrapper for embedding models.

    Supports multiple providers through a unified interface.
    """

    def __init__(
        self,
        provider: str = "openai",
        model_name: str = "text-embedding-3-small",
        api_key: Optional[str] = None
    ):
        """
        Initialize embedding model.

        Args:
            provider: Provider name (openai, cohere, huggingface)
            model_name: Model identifier
            api_key: API key for the provider
        """
        self.provider = provider.lower()
        self.model_name = model_name
        self.api_key = api_key

        if self.provider == "openai":
            self._init_openai()
        elif self.provider == "cohere":
            self._init_cohere()
        elif self.provider == "huggingface":
            self._init_huggingface()
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        logger.info(f"Initialized {provider} embeddings with model {model_name}")

    def _init_openai(self) -> None:
        """Initialize OpenAI embeddings."""
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("Install openai: pip install openai")

    def _init_cohere(self) -> None:
        """Initialize Cohere embeddings."""
        try:
            import cohere
            self.client = cohere.Client(api_key=self.api_key)
        except ImportError:
            raise ImportError("Install cohere: pip install cohere")

    def _init_huggingface(self) -> None:
        """Initialize HuggingFace embeddings."""
        try:
            from sentence_transformers import SentenceTransformer
            self.client = SentenceTransformer(self.model_name)
        except ImportError:
            raise ImportError("Install sentence-transformers: pip install sentence-transformers")

    def embed_text(self, text: str) -> List[float]:
        """Embed a single text."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        if self.provider == "openai":
            response = self.client.embeddings.create(
                input=texts,
                model=self.model_name
            )
            return [item.embedding for item in response.data]

        elif self.provider == "cohere":
            response = self.client.embed(
                texts=texts,
                model=self.model_name
            )
            return response.embeddings

        elif self.provider == "huggingface":
            embeddings = self.client.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()

        else:
            raise ValueError(f"Unsupported provider: {self.provider}")


class ChromaDBRetriever(BaseRetriever):
    """
    Retriever using ChromaDB for vector storage.

    ChromaDB is an open-source vector database that's easy to use
    and perfect for local development and small-to-medium deployments.
    """

    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: Optional[str] = None,
        embedding_model: Optional[EmbeddingModel] = None
    ):
        """
        Initialize ChromaDB retriever.

        Args:
            collection_name: Name of the collection
            persist_directory: Directory for persistent storage
            embedding_model: Embedding model to use
        """
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("Install chromadb: pip install chromadb")

        self.collection_name = collection_name
        self.embedding_model = embedding_model or EmbeddingModel()

        # Initialize ChromaDB client
        if persist_directory:
            self.client = chromadb.Client(Settings(
                persist_directory=persist_directory,
                anonymized_telemetry=False
            ))
        else:
            self.client = chromadb.Client()

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        logger.info(f"Initialized ChromaDB collection: {collection_name}")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to ChromaDB.

        Args:
            documents: List of documents to add
        """
        if not documents:
            return

        # Prepare data
        ids = [doc.id for doc in documents]
        texts = [doc.content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(documents)} documents")
        embeddings = self.embedding_model.embed_batch(texts)

        # Add to collection
        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings
        )

        logger.info(f"Added {len(documents)} documents to ChromaDB")

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Retrieve relevant documents.

        Args:
            query: Search query
            top_k: Number of documents to retrieve

        Returns:
            List of relevant documents
        """
        # Embed query
        query_embedding = self.embedding_model.embed_text(query)

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        # Convert to Document objects
        documents = []
        if results['ids']:
            for i, doc_id in enumerate(results['ids'][0]):
                # ChromaDB returns distances, convert to similarity scores
                distance = results['distances'][0][i]
                score = 1 / (1 + distance)  # Convert distance to similarity

                doc = Document(
                    id=doc_id,
                    content=results['documents'][0][i],
                    metadata=results['metadatas'][0][i],
                    score=score
                )
                documents.append(doc)

        logger.info(f"Retrieved {len(documents)} documents for query")
        return documents

    def delete_collection(self) -> None:
        """Delete the collection."""
        self.client.delete_collection(name=self.collection_name)
        logger.info(f"Deleted collection: {self.collection_name}")


class PineconeRetriever(BaseRetriever):
    """
    Retriever using Pinecone for vector storage.

    Pinecone is a managed vector database service designed for
    production-scale applications with high performance.
    """

    def __init__(
        self,
        index_name: str = "rag-documents",
        api_key: Optional[str] = None,
        environment: Optional[str] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        dimension: int = 1536
    ):
        """
        Initialize Pinecone retriever.

        Args:
            index_name: Name of the Pinecone index
            api_key: Pinecone API key
            environment: Pinecone environment
            embedding_model: Embedding model to use
            dimension: Embedding dimension
        """
        try:
            from pinecone import Pinecone, ServerlessSpec
        except ImportError:
            raise ImportError("Install pinecone: pip install pinecone-client")

        self.index_name = index_name
        self.embedding_model = embedding_model or EmbeddingModel()
        self.dimension = dimension

        # Initialize Pinecone
        self.pc = Pinecone(api_key=api_key)

        # Create index if it doesn't exist
        if index_name not in [idx.name for idx in self.pc.list_indexes()]:
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=environment or "us-east-1")
            )
            logger.info(f"Created Pinecone index: {index_name}")

        self.index = self.pc.Index(index_name)
        logger.info(f"Initialized Pinecone index: {index_name}")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to Pinecone.

        Args:
            documents: List of documents to add
        """
        if not documents:
            return

        # Prepare data
        texts = [doc.content for doc in documents]

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(documents)} documents")
        embeddings = self.embedding_model.embed_batch(texts)

        # Prepare vectors for upsert
        vectors = []
        for doc, embedding in zip(documents, embeddings):
            vectors.append({
                "id": doc.id,
                "values": embedding,
                "metadata": {
                    "content": doc.content,
                    **doc.metadata
                }
            })

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)

        logger.info(f"Added {len(documents)} documents to Pinecone")

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Retrieve relevant documents.

        Args:
            query: Search query
            top_k: Number of documents to retrieve

        Returns:
            List of relevant documents
        """
        # Embed query
        query_embedding = self.embedding_model.embed_text(query)

        # Search
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )

        # Convert to Document objects
        documents = []
        for match in results.matches:
            metadata = match.metadata.copy()
            content = metadata.pop("content", "")

            doc = Document(
                id=match.id,
                content=content,
                metadata=metadata,
                score=match.score
            )
            documents.append(doc)

        logger.info(f"Retrieved {len(documents)} documents for query")
        return documents

    def delete_index(self) -> None:
        """Delete the index."""
        self.pc.delete_index(self.index_name)
        logger.info(f"Deleted index: {self.index_name}")


class VectorRAG(BaseRAGPipeline):
    """
    RAG implementation with vector database support.

    Supports ChromaDB (local) and Pinecone (cloud) for vector storage.
    Uses semantic embeddings for more accurate retrieval compared to
    keyword-based methods.
    """

    def __init__(
        self,
        vector_db_provider: str = "chroma",
        collection_name: str = "rag_documents",
        embedding_provider: str = "openai",
        embedding_model: str = "text-embedding-3-small",
        grok_client: Optional[GrokClient] = None,
        **kwargs
    ):
        """
        Initialize VectorRAG.

        Args:
            vector_db_provider: 'chroma' or 'pinecone'
            collection_name: Name of collection/index
            embedding_provider: Embedding provider
            embedding_model: Embedding model name
            grok_client: GrokClient instance
            **kwargs: Additional arguments for vector DB
        """
        # Initialize embedding model
        self.embedding_model = EmbeddingModel(
            provider=embedding_provider,
            model_name=embedding_model,
            api_key=kwargs.get("embedding_api_key")
        )

        # Initialize vector DB retriever
        if vector_db_provider.lower() == "chroma":
            self.retriever = ChromaDBRetriever(
                collection_name=collection_name,
                persist_directory=kwargs.get("persist_directory"),
                embedding_model=self.embedding_model
            )
        elif vector_db_provider.lower() == "pinecone":
            self.retriever = PineconeRetriever(
                index_name=collection_name,
                api_key=kwargs.get("pinecone_api_key"),
                environment=kwargs.get("pinecone_environment"),
                embedding_model=self.embedding_model,
                dimension=kwargs.get("dimension", 1536)
            )
        else:
            raise ValueError(f"Unsupported vector DB: {vector_db_provider}")

        # Initialize Grok client
        self.grok_client = grok_client or GrokClient()

        # Initialize base class
        super().__init__(
            retriever=self.retriever,
            llm=self.grok_client
        )

        logger.info(f"Initialized VectorRAG with {vector_db_provider}")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the vector database.

        Args:
            documents: List of documents to add
        """
        self.retriever.add_documents(documents)

    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Add text directly to the vector database.

        Args:
            text: Text to add
            metadata: Optional metadata
        """
        doc = Document(content=text, metadata=metadata or {})
        self.add_documents([doc])

    def query(
        self,
        question: str,
        top_k: int = 5,
        temperature: float = 0.7,
        system_message: Optional[str] = None
    ) -> RAGResponse:
        """
        Query the RAG system.

        Args:
            question: Question to answer
            top_k: Number of relevant documents to retrieve
            temperature: LLM temperature
            system_message: Optional system message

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

        # Generate answer
        messages = []
        if system_message:
            messages.append(Message.system(system_message))
        else:
            messages.append(Message.system(
                "You are a helpful assistant. Answer questions based on the provided context. "
                "Be concise and cite specific sources when possible."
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

        return RAGResponse(
            answer=answer,
            sources=relevant_docs,
            context=context,
            metadata={
                "num_sources": len(relevant_docs),
                "top_k": top_k,
                "temperature": temperature,
                "model": self.grok_client.config.model,
                "vector_db": type(self.retriever).__name__
            },
            execution_time=execution_time
        )


# Example usage
def main():
    """Demonstrate VectorRAG usage."""
    setup_logging(level="INFO")

    # Sample documents
    sample_docs = [
        Document(
            content="Vector databases store data as high-dimensional vectors, "
                   "enabling fast similarity search for machine learning applications.",
            metadata={"source": "vectors.txt", "topic": "vectors"}
        ),
        Document(
            content="ChromaDB is an open-source embedding database that makes it easy "
                   "to build LLM applications with embeddings.",
            metadata={"source": "chroma.txt", "topic": "databases"}
        ),
        Document(
            content="Pinecone is a managed vector database service designed for "
                   "production-scale similarity search and machine learning.",
            metadata={"source": "pinecone.txt", "topic": "databases"}
        ),
    ]

    # Initialize VectorRAG with ChromaDB
    print("Initializing VectorRAG with ChromaDB...")
    rag = VectorRAG(
        vector_db_provider="chroma",
        collection_name="demo_collection",
        embedding_provider="openai",  # Change based on your setup
        persist_directory="./chroma_data"
    )

    # Add documents
    print("Adding documents...")
    rag.add_documents(sample_docs)

    # Query
    question = "What is ChromaDB?"
    print(f"\nQuestion: {question}")

    response = rag.query(question, top_k=2)
    print(f"\nAnswer:\n{response.answer}")
    print(f"\nSources: {len(response.sources)}")
    print(f"Execution time: {response.execution_time:.2f}s")


if __name__ == "__main__":
    main()
