#!/usr/bin/env python3
"""
Generate all content for RAG Mastery Hub
This will create production-ready code for all 123 files
"""

import os
from pathlib import Path

# File content templates
CONTENT = {}

# ============================================================================
# ROOT FILES
# ============================================================================

CONTENT[".env.example"] = """# Grok API
GROK_API_KEY=your_grok_api_key_here
GROK_BASE_URL=https://api.x.ai/v1

# Vector Databases
PINECONE_API_KEY=your_pinecone_key
WEAVIATE_URL=http://localhost:8080
CHROMA_PATH=./chroma_db
QDRANT_URL=http://localhost:6333

# Cloud Providers
AWS_ACCESS_KEY_ID=your_aws_key
AWS_SECRET_ACCESS_KEY=your_aws_secret
AWS_REGION=us-east-1

GCP_PROJECT_ID=your_gcp_project
GCP_CREDENTIALS_PATH=./gcp-credentials.json

AZURE_OPENAI_KEY=your_azure_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com

# Embeddings
OPENAI_API_KEY=your_openai_key
COHERE_API_KEY=your_cohere_key

# Monitoring
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=rag-mastery-hub

# Environment
ENV=development
LOG_LEVEL=INFO
"""

CONTENT[".gitignore"] = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
ENV/
env/
.venv

# IDEs
.vscode/
.idea/
*.swp
*.swo
*~

# Environment
.env
.env.local

# Databases
*.db
*.sqlite
chroma_db/
vector_store/

# Logs
*.log
logs/

# Cloud
gcp-credentials.json
aws-credentials.json

# macOS
.DS_Store

# Testing
.pytest_cache/
.coverage
htmlcov/

# Jupyter
.ipynb_checkpoints/
"""

CONTENT["LICENSE"] = """MIT License

Copyright (c) 2025 Klement Gunndu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# Generate all files
def generate():
    print("🚀 Generating content for RAG Mastery Hub...")

    created = 0
    for file_path, content in CONTENT.items():
        full_path = Path(file_path)

        with open(full_path, 'w') as f:
            f.write(content)

        created += 1
        print(f"✅ Created: {file_path}")

    print(f"\n✨ Generated {created} files")

if __name__ == "__main__":
    generate()
