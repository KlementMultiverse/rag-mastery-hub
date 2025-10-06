# 🔧 Technology Stack by Module

Complete breakdown of tools, frameworks, and technologies used in each subproject.

---

## 📚 Level 1: Basic RAG

### **01_basic_rag/level_1_simple/**
**Purpose:** Learn RAG fundamentals without external dependencies

**Technologies:**
- 🐍 Python 3.9+ (standard library only)
- 📝 TF-IDF vectorization (sklearn)
- 🤖 Grok API (xAI) for generation
- 🔍 Keyword-based retrieval

**Key Files:**
- `simple_rag.py` - Pure Python implementation
- No vector database required

---

### **01_basic_rag/level_2_vector_db/**
**Purpose:** Add semantic search with vector databases

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔢 **Embeddings:** 
  - OpenAI Embeddings (text-embedding-3-small)
  - HuggingFace Embeddings (sentence-transformers)
- 💾 **Vector Databases:**
  - ChromaDB (local, persistent)
  - Pinecone (cloud, managed)
- 📦 **Libraries:**
  - `chromadb` - Local vector store
  - `pinecone-client` - Managed vector DB
  - `sentence-transformers` - Open-source embeddings

**Key Files:**
- `vector_rag.py` - Multiple vector DB support
- Embedding abstraction layer

---

### **01_basic_rag/level_3_production/**
**Purpose:** Production-ready RAG with resilience patterns

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔢 **Embeddings:** OpenAI / HuggingFace
- 💾 **Vector DB:** ChromaDB / Pinecone
- 🛡️ **Resilience:**
  - Circuit Breaker pattern
  - Response caching (Redis)
  - Retry logic with exponential backoff
- 📊 **Monitoring:**
  - Prometheus metrics
  - Structured logging (JSON)
  - Health checks

**Key Files:**
- `production_rag.py` - Production patterns
- `config.py` - Environment-based config
- `utils.py` - Helper utilities

**Additional Dependencies:**
- `redis` - Caching layer
- `prometheus-client` - Metrics
- `tenacity` - Retry logic

---

## 🔬 Level 2: Advanced RAG

### **02_advanced_rag/query_rewriting/**
**Purpose:** Improve retrieval with query transformation

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔄 **Techniques:**
  - Query expansion
  - HyDE (Hypothetical Document Embeddings)
  - Multi-query generation
  - Step-back prompting

**Key Files:**
- `query_rewriter.py` - Query transformation strategies
- `examples.py` - Usage examples

**Dependencies:**
- `langchain` - Query transformation utilities

---

### **02_advanced_rag/reranking/**
**Purpose:** Re-score retrieved documents for better relevance

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🎯 **Reranking Models:**
  - Cross-Encoder (sentence-transformers)
  - Cohere Rerank API
  - LLM-based reranking
  - Reciprocal Rank Fusion (RRF)

**Key Files:**
- `reranker.py` - Base reranker
- `cross_encoder_rerank.py` - Cross-encoder implementation
- `cohere_rerank.py` - Cohere API integration

**Dependencies:**
- `sentence-transformers` - Cross-encoder models
- `cohere` - Cohere Rerank API
- `transformers` - HuggingFace models

---

### **02_advanced_rag/chunking_strategies/**
**Purpose:** Intelligent document splitting

**Technologies:**
- 🐍 Python 3.9+
- 📝 **Chunking Methods:**
  - Semantic chunking (embedding similarity)
  - Recursive character splitting
  - Sliding window with overlap
  - Paragraph-based chunking

**Key Files:**
- `semantic_chunking.py` - Embedding-based chunks
- `recursive_chunking.py` - Hierarchical splitting
- `sliding_window.py` - Overlapping chunks

**Dependencies:**
- `langchain` - Text splitters
- `sentence-transformers` - Semantic similarity
- `nltk` - Sentence tokenization

---

### **02_advanced_rag/knowledge_graphs/**
**Purpose:** Graph-based reasoning and retrieval

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🕸️ **Graph Database:** Neo4j
- 📊 **Graph Libraries:**
  - `neo4j` - Graph database driver
  - `networkx` - Graph algorithms
  - `py2neo` - Python-Neo4j integration
- 🔍 **NLP:**
  - SpaCy - Entity recognition
  - Stanford NER - Named entity extraction

**Key Files:**
- `kg_rag.py` - Knowledge graph RAG
- `neo4j_integration.py` - Neo4j operations
- `graph_builder.py` - Graph construction

**Dependencies:**
- `neo4j` - Graph database
- `spacy` - NLP processing
- `networkx` - Graph algorithms

---

### **02_advanced_rag/hybrid_search/**
**Purpose:** Combine keyword + semantic search

**Technologies:**
- 🐍 Python 3.9+
- 🔍 **Search Methods:**
  - BM25 (keyword-based)
  - Semantic search (embeddings)
  - Fusion algorithms (RRF, weighted)
- 📦 **Libraries:**
  - `rank-bm25` - BM25 implementation
  - `sentence-transformers` - Semantic search

**Key Files:**
- `hybrid_rag.py` - Hybrid retrieval
- `bm25_semantic.py` - Fusion strategies

**Dependencies:**
- `rank-bm25` - BM25 algorithm
- `sentence-transformers` - Embeddings

---

### **02_advanced_rag/multimodal/**
**Purpose:** Text + image RAG

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLMs:**
  - Grok API (xAI) - Text generation
  - OpenAI GPT-4 Vision - Multimodal
- 🖼️ **Vision:**
  - CLIP (OpenAI) - Image embeddings
  - PIL - Image processing
- 🔢 **Embeddings:**
  - CLIP embeddings for images
  - Text embeddings for captions

**Key Files:**
- `multimodal_rag.py` - Text + image RAG
- `image_text_rag.py` - Joint retrieval

**Dependencies:**
- `transformers` - CLIP model
- `Pillow` - Image processing
- `torch` - Deep learning backend

---

## 🤖 Level 3: Multi-Agent Systems

### **03_multi_agent/langchain/**
**Purpose:** LangChain-based multi-agent workflows

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔗 **Framework:** LangChain
- 🛠️ **Tools:**
  - Web search (DuckDuckGo, Tavily)
  - Python REPL
  - File operations
  - Custom tools
- 👥 **Agent Types:**
  - ReAct agents (reasoning + acting)
  - Research agents
  - Code agents
  - Planning agents

**Key Files:**
- `langchain_agents.py` - Multi-agent coordination
- `research_agent.py` - Web research
- `code_agent.py` - Code generation/execution

**Dependencies:**
- `langchain` - Agent framework
- `langchain-community` - Community tools
- `duckduckgo-search` - Web search
- `tavily-python` - Search API

---

### **03_multi_agent/autogen/**
**Purpose:** Microsoft AutoGen conversational agents

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔧 **Framework:** AutoGen (Microsoft)
- 💬 **Features:**
  - Group chat
  - Human-in-the-loop
  - Code execution
  - Reflection agents
  - Agent collaboration

**Key Files:**
- `autogen_agents.py` - Agent definitions
- `group_chat.py` - Multi-agent conversations
- `reflection_agent.py` - Self-reflection

**Dependencies:**
- `pyautogen` - AutoGen framework
- `docker` - Code execution sandbox

---

### **03_multi_agent/crewai/**
**Purpose:** Role-based agent crews

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 👔 **Framework:** CrewAI
- 🎯 **Features:**
  - Role-based agents
  - Task delegation
  - Sequential/hierarchical processes
  - Custom tools
  - Memory management

**Key Files:**
- `crewai_agents.py` - Crew definitions
- `crew_tasks.py` - Task management
- `crew_tools.py` - Custom tools

**Dependencies:**
- `crewai` - CrewAI framework
- `crewai-tools` - Pre-built tools

---

### **03_multi_agent/langgraph/**
**Purpose:** Graph-based agent workflows

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🕸️ **Framework:** LangGraph
- 📊 **Features:**
  - State graphs
  - Conditional routing
  - Cyclic workflows
  - Checkpointing
  - Human-in-the-loop

**Key Files:**
- `langgraph_agent.py` - Graph workflow
- `state_graph.py` - State management
- `workflow.py` - Workflow definition

**Dependencies:**
- `langgraph` - Graph framework
- `langchain` - LLM integration

---

### **03_multi_agent/amazon_bedrock/**
**Purpose:** AWS-native agent orchestration

**Technologies:**
- 🐍 Python 3.9+
- ☁️ **Cloud:** AWS
- 🤖 **LLMs:**
  - Amazon Bedrock (Claude, Titan)
  - Grok API (xAI) for comparison
- 🛠️ **AWS Services:**
  - Bedrock Agents
  - Bedrock Knowledge Bases
  - S3 (document storage)
  - Lambda (serverless functions)
- 📦 **Features:**
  - Agent orchestration
  - Knowledge base integration
  - Action groups
  - Session management

**Key Files:**
- `bedrock_agents.py` - Agent setup
- `bedrock_kb.py` - Knowledge base
- `bedrock_orchestration.py` - Workflows

**Dependencies:**
- `boto3` - AWS SDK
- `bedrock-agent-runtime` - Bedrock agents

---

## 🏭 Level 4: Production Pipelines

### **04_production_pipelines/ingestion/**
**Purpose:** Document processing & indexing

**Technologies:**
- 🐍 Python 3.9+
- 📄 **Document Processing:**
  - PyPDF2 (PDFs)
  - python-docx (Word)
  - BeautifulSoup (HTML)
  - Unstructured (multi-format)
- 🔢 **Embeddings:** OpenAI / HuggingFace
- 💾 **Storage:**
  - Vector DBs (Pinecone, ChromaDB)
  - S3 (raw documents)
- 🔄 **Processing:**
  - Batch processing
  - Streaming ingestion (Kafka)
  - Parallel processing

**Key Files:**
- `document_processor.py` - Multi-format processing
- `batch_indexer.py` - Batch operations
- `streaming_indexer.py` - Real-time indexing

**Dependencies:**
- `unstructured` - Document parsing
- `kafka-python` - Streaming
- `celery` - Task queue

---

### **04_production_pipelines/evaluation/**
**Purpose:** RAG quality measurement

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 📊 **Metrics:**
  - Answer relevance
  - Faithfulness
  - Context precision/recall
  - RAGAS metrics
  - Custom metrics
- 🔬 **Evaluation:**
  - A/B testing
  - Benchmarking
  - Human evaluation

**Key Files:**
- `rag_evaluator.py` - Evaluation engine
- `metrics.py` - Metric definitions
- `benchmarks.py` - Benchmark suites

**Dependencies:**
- `ragas` - RAG evaluation framework
- `langchain` - Evaluation utilities
- `datasets` - Benchmark datasets

---

### **04_production_pipelines/monitoring/**
**Purpose:** Observability & monitoring

**Technologies:**
- 🐍 Python 3.9+
- 📊 **Monitoring:**
  - Prometheus (metrics)
  - Grafana (dashboards)
  - OpenTelemetry (tracing)
  - LangSmith (LLM observability)
- 📝 **Logging:**
  - Structured logging (JSON)
  - ELK stack integration
  - CloudWatch (AWS)

**Key Files:**
- `observability.py` - OpenTelemetry setup
- `logging.py` - Structured logging
- `tracing.py` - Distributed tracing

**Dependencies:**
- `prometheus-client` - Metrics
- `opentelemetry-api` - Tracing
- `langsmith` - LLM monitoring

---

## ☁️ Level 5: Cloud Deployments

### **05_cloud_deployments/aws/**
**Purpose:** AWS deployment examples

**Technologies:**
- ☁️ **Platform:** AWS
- 🤖 **Compute:**
  - AWS Lambda (serverless)
  - SageMaker (model hosting)
  - ECS/Fargate (containers)
- 💾 **Storage:**
  - S3 (documents)
  - DynamoDB (metadata)
  - OpenSearch (vector search)
- 🔧 **AI Services:**
  - Amazon Bedrock (LLMs)
  - SageMaker Endpoints (embeddings)
- 📦 **Infrastructure:**
  - CloudFormation (IaC)
  - API Gateway (REST API)

**Key Files:**
- `lambda_rag.py` - Serverless RAG
- `sagemaker_rag.py` - SageMaker deployment
- `bedrock_deployment.py` - Bedrock integration
- `cloudformation.yaml` - IaC template

**Dependencies:**
- `boto3` - AWS SDK
- `aws-lambda-powertools` - Lambda utilities

---

### **05_cloud_deployments/gcp/**
**Purpose:** GCP deployment examples

**Technologies:**
- ☁️ **Platform:** GCP
- 🤖 **Compute:**
  - Cloud Functions (serverless)
  - Cloud Run (containers)
  - GKE (Kubernetes)
- 💾 **Storage:**
  - Cloud Storage (documents)
  - Firestore (metadata)
  - Vertex AI Vector Search
- 🔧 **AI Services:**
  - Vertex AI (LLMs, embeddings)
  - PaLM API
- 📦 **Infrastructure:**
  - Terraform (IaC)

**Key Files:**
- `vertex_rag.py` - Vertex AI RAG
- `cloud_run_rag.py` - Cloud Run deployment
- `terraform.tf` - Terraform config

**Dependencies:**
- `google-cloud-aiplatform` - Vertex AI
- `google-cloud-storage` - GCS

---

### **05_cloud_deployments/azure/**
**Purpose:** Azure deployment examples

**Technologies:**
- ☁️ **Platform:** Azure
- 🤖 **Compute:**
  - Azure Functions (serverless)
  - Container Apps
  - AKS (Kubernetes)
- 💾 **Storage:**
  - Blob Storage (documents)
  - Cosmos DB (metadata)
  - Azure Cognitive Search
- 🔧 **AI Services:**
  - Azure OpenAI Service
  - Azure AI Search (vector search)
- 📦 **Infrastructure:**
  - Bicep/ARM templates

**Key Files:**
- `azure_rag.py` - Azure deployment
- `openai_rag.py` - Azure OpenAI
- `bicep.json` - Infrastructure template

**Dependencies:**
- `azure-ai-openai` - Azure OpenAI
- `azure-search-documents` - Cognitive Search

---

## 🎯 Level 6: Use Cases

### **06_use_cases/customer_support/**
**Purpose:** Customer support chatbot

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔧 **Frameworks:** LangChain
- 💾 **Vector DB:** Pinecone
- 📊 **Features:**
  - Ticket categorization
  - Knowledge base search
  - Sentiment analysis
  - Auto-responses

**Dependencies:**
- `langchain` - RAG pipeline
- `textblob` - Sentiment analysis

---

### **06_use_cases/research_assistant/**
**Purpose:** Academic research helper

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔧 **Frameworks:** LangChain, AutoGen
- 🔍 **Search:**
  - arXiv API
  - PubMed API
  - Google Scholar
- 📄 **Processing:**
  - PDF parsing
  - Citation extraction

**Dependencies:**
- `arxiv` - arXiv API
- `biopython` - PubMed access
- `scholarly` - Google Scholar

---

### **06_use_cases/code_assistant/**
**Purpose:** Code generation & analysis

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔧 **Frameworks:** LangChain
- 💻 **Code Analysis:**
  - AST parsing
  - Code execution (sandboxed)
  - GitHub integration
- 🛠️ **Tools:**
  - Python REPL
  - Shell execution
  - File operations

**Dependencies:**
- `ast` - Code parsing
- `pygithub` - GitHub API

---

### **06_use_cases/legal_assistant/**
**Purpose:** Legal document analysis

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **LLM:** Grok API (xAI)
- 🔧 **Frameworks:** LangChain
- 📄 **Document Processing:**
  - Contract analysis
  - Clause extraction
  - Compliance checking
- 🕸️ **Knowledge Graphs:** Neo4j

**Dependencies:**
- `spacy` - Legal NER
- `neo4j` - Entity relationships

---

## 🔧 Shared Components

### **shared/**
**Purpose:** Common utilities across all modules

**Technologies:**
- 🐍 Python 3.9+
- 🤖 **Clients:**
  - Grok API (xAI)
  - Vector databases (Pinecone, ChromaDB, Weaviate, Qdrant)
  - Embedding services (OpenAI, Cohere, HuggingFace)
- 🛠️ **Utilities:**
  - Configuration management
  - Environment handling
  - Logging
  - Prompt templates

**Key Files:**
- `config.py` - SOLID config management
- `env_manager.py` - Environment variables
- `logger.py` - Structured logging
- `clients/grok_client.py` - Grok integration
- `base_rag.py` - RAG abstractions

**Dependencies:**
- `python-dotenv` - Environment management
- `pydantic` - Data validation

---

## 📊 Complete Technology Matrix

| Category | Technologies |
|----------|-------------|
| **LLMs** | Grok (xAI), OpenAI, Claude, Amazon Bedrock |
| **Embeddings** | OpenAI, Cohere, HuggingFace, sentence-transformers |
| **Vector DBs** | Pinecone, ChromaDB, Weaviate, Qdrant, OpenSearch |
| **Multi-Agent** | LangChain, AutoGen, CrewAI, LangGraph, Bedrock Agents |
| **Graph DBs** | Neo4j, NetworkX |
| **Cloud** | AWS (Lambda, SageMaker, Bedrock), GCP (Vertex AI, Cloud Run), Azure (OpenAI, Functions) |
| **Monitoring** | Prometheus, Grafana, OpenTelemetry, LangSmith |
| **Document Processing** | Unstructured, PyPDF2, python-docx, BeautifulSoup |
| **Search** | BM25, Elasticsearch, Azure Cognitive Search |
| **Streaming** | Kafka, Redis Streams |
| **Vision** | CLIP, GPT-4 Vision |
| **DevOps** | Docker, GitHub Actions, Terraform, CloudFormation |

---

## 🎓 Learning Path by Technology

### **For LangChain:**
1. `03_multi_agent/langchain/` - Agent basics
2. `02_advanced_rag/query_rewriting/` - Query transformation
3. `06_use_cases/customer_support/` - Production use case

### **For AutoGen:**
1. `03_multi_agent/autogen/autogen_agents.py` - Setup
2. `03_multi_agent/autogen/group_chat.py` - Multi-agent
3. `06_use_cases/research_assistant/` - Real application

### **For CrewAI:**
1. `03_multi_agent/crewai/crewai_agents.py` - Crew setup
2. `03_multi_agent/crewai/crew_tasks.py` - Task delegation

### **For LangGraph:**
1. `03_multi_agent/langgraph/state_graph.py` - Basics
2. `03_multi_agent/langgraph/workflow.py` - Complex workflows

### **For AWS:**
1. `05_cloud_deployments/aws/lambda_rag.py` - Serverless
2. `05_cloud_deployments/aws/bedrock_deployment.py` - Bedrock
3. `03_multi_agent/amazon_bedrock/` - Bedrock agents

---

**This breakdown shows expertise across 50+ technologies!** 🚀
