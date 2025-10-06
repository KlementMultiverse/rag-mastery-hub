#!/usr/bin/env python3
"""
Create complete RAG Mastery Hub structure
"""

import os
from pathlib import Path

def create_structure():
    """Create complete directory structure"""

    structure = {
        # Level 1: Basic RAG
        "01_basic_rag/level_1_simple": ["simple_rag.py", "README.md", "requirements.txt"],
        "01_basic_rag/level_2_vector_db": ["vector_rag.py", "README.md", "requirements.txt"],
        "01_basic_rag/level_3_production": ["production_rag.py", "config.py", "utils.py", "README.md", "requirements.txt"],

        # Level 2: Advanced RAG
        "02_advanced_rag/query_rewriting": ["query_rewriter.py", "examples.py", "README.md"],
        "02_advanced_rag/reranking": ["reranker.py", "cohere_rerank.py", "cross_encoder_rerank.py", "README.md"],
        "02_advanced_rag/chunking_strategies": ["semantic_chunking.py", "recursive_chunking.py", "sliding_window.py", "README.md"],
        "02_advanced_rag/knowledge_graphs": ["kg_rag.py", "neo4j_integration.py", "graph_builder.py", "README.md"],
        "02_advanced_rag/hybrid_search": ["hybrid_rag.py", "bm25_semantic.py", "README.md"],
        "02_advanced_rag/multimodal": ["multimodal_rag.py", "image_text_rag.py", "README.md"],

        # Level 3: Multi-Agent Systems
        "03_multi_agent/langchain": ["langchain_agents.py", "research_agent.py", "code_agent.py", "README.md"],
        "03_multi_agent/autogen": ["autogen_agents.py", "group_chat.py", "reflection_agent.py", "README.md"],
        "03_multi_agent/crewai": ["crewai_agents.py", "crew_tasks.py", "crew_tools.py", "README.md"],
        "03_multi_agent/amazon_bedrock": ["bedrock_agents.py", "bedrock_kb.py", "bedrock_orchestration.py", "README.md"],
        "03_multi_agent/langgraph": ["langgraph_agent.py", "state_graph.py", "workflow.py", "README.md"],

        # Level 4: Production Pipelines
        "04_production_pipelines/ingestion": ["document_processor.py", "batch_indexer.py", "streaming_indexer.py", "README.md"],
        "04_production_pipelines/evaluation": ["rag_evaluator.py", "metrics.py", "benchmarks.py", "README.md"],
        "04_production_pipelines/monitoring": ["observability.py", "logging.py", "tracing.py", "README.md"],

        # Level 5: Cloud Deployments
        "05_cloud_deployments/aws": ["lambda_rag.py", "sagemaker_rag.py", "bedrock_deployment.py", "README.md", "cloudformation.yaml"],
        "05_cloud_deployments/gcp": ["vertex_rag.py", "cloud_run_rag.py", "README.md", "terraform.tf"],
        "05_cloud_deployments/azure": ["azure_rag.py", "openai_rag.py", "README.md", "bicep.json"],

        # Use Cases
        "06_use_cases/customer_support": ["support_bot.py", "ticket_analyzer.py", "README.md"],
        "06_use_cases/research_assistant": ["research_bot.py", "paper_analyzer.py", "README.md"],
        "06_use_cases/code_assistant": ["code_bot.py", "code_analyzer.py", "README.md"],
        "06_use_cases/legal_assistant": ["legal_bot.py", "document_analyzer.py", "README.md"],

        # Shared utilities
        "shared": ["config.py", "env_manager.py", "logger.py", "utils.py", "base_rag.py"],
        "shared/clients": ["grok_client.py", "vector_db_client.py", "embedding_client.py"],
        "shared/prompts": ["rag_prompts.py", "agent_prompts.py", "evaluation_prompts.py"],

        # Tests
        "tests/unit": ["test_basic_rag.py", "test_advanced_rag.py", "test_agents.py"],
        "tests/integration": ["test_e2e_rag.py", "test_pipelines.py"],

        # Docs
        "docs": ["ARCHITECTURE.md", "SETUP.md", "TUTORIALS.md", "API_REFERENCE.md"],
        "docs/diagrams": [".gitkeep"],

        # DevOps
        ".github/workflows": ["ci.yml", "deploy.yml"],
        "docker": ["Dockerfile.basic", "Dockerfile.advanced", "docker-compose.yml"],

        # Root files
        ".": ["README.md", "requirements.txt", "requirements-dev.txt", ".env.example", ".gitignore", "LICENSE", "setup.py", "Makefile"]
    }

    base_path = Path(".")

    for dir_path, files in structure.items():
        # Create directory
        full_dir = base_path / dir_path
        full_dir.mkdir(parents=True, exist_ok=True)

        # Create files
        for file_name in files:
            file_path = full_dir / file_name
            if not file_path.exists():
                file_path.touch()

    print("✅ Created complete directory structure")
    print(f"📦 Total directories: {len(structure)}")
    print(f"📄 Total files: {sum(len(files) for files in structure.values())}")

if __name__ == "__main__":
    create_structure()
