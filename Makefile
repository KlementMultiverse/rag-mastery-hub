.PHONY: install test lint format clean docker-build docker-run

install:
	pip install -r requirements.txt
	pip install -r requirements-dev.txt

test:
	pytest tests/ -v --cov=. --cov-report=html

lint:
	flake8 --max-line-length=120 --exclude=venv,__pycache__
	mypy --ignore-missing-imports .

format:
	black .
	isort .

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache htmlcov .coverage

docker-build:
	docker build -t rag-mastery-hub -f docker/Dockerfile.basic .

docker-run:
	docker run -it --env-file .env rag-mastery-hub

help:
	@echo "RAG Mastery Hub - Makefile Commands"
	@echo "===================================="
	@echo "install      - Install dependencies"
	@echo "test         - Run tests with coverage"
	@echo "lint         - Run linters (flake8, mypy)"
	@echo "format       - Format code (black, isort)"
	@echo "clean        - Remove cache files"
	@echo "docker-build - Build Docker image"
	@echo "docker-run   - Run Docker container"
