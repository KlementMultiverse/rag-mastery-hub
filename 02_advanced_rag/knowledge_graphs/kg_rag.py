"""
Knowledge Graph RAG Implementation.

This module implements RAG using knowledge graphs to capture relationships
between entities and enable graph-based reasoning.

Features:
- Entity extraction from documents
- Relationship extraction
- Graph construction and querying
- Graph-enhanced retrieval

Use Case: Complex reasoning, relationship queries, structured knowledge
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict
import json

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from base_rag import Document, RAGResponse, BaseRAGPipeline
from clients.grok_client import GrokClient, Message
from logger import get_logger

logger = get_logger(__name__)


@dataclass
class Entity:
    """Represents an entity in the knowledge graph."""
    name: str
    type: str
    properties: Dict[str, Any] = None

    def __post_init__(self):
        if self.properties is None:
            self.properties = {}

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return isinstance(other, Entity) and self.name == other.name


@dataclass
class Relation:
    """Represents a relationship between entities."""
    source: Entity
    target: Entity
    relation_type: str
    properties: Dict[str, Any] = None

    def __post_init__(self):
        if self.properties is None:
            self.properties = {}


class KnowledgeGraph:
    """
    Simple in-memory knowledge graph.

    For production, use Neo4j, Amazon Neptune, or similar.
    """

    def __init__(self):
        """Initialize knowledge graph."""
        self.entities: Dict[str, Entity] = {}
        self.relations: List[Relation] = []
        self.adjacency: Dict[str, Set[str]] = defaultdict(set)
        logger.info("Initialized KnowledgeGraph")

    def add_entity(self, entity: Entity) -> None:
        """Add entity to graph."""
        self.entities[entity.name] = entity

    def add_relation(self, relation: Relation) -> None:
        """Add relation to graph."""
        # Ensure entities exist
        self.add_entity(relation.source)
        self.add_entity(relation.target)

        # Add relation
        self.relations.append(relation)

        # Update adjacency
        self.adjacency[relation.source.name].add(relation.target.name)

    def get_entity(self, name: str) -> Optional[Entity]:
        """Get entity by name."""
        return self.entities.get(name)

    def get_neighbors(self, entity_name: str, relation_type: Optional[str] = None) -> List[Entity]:
        """Get neighboring entities."""
        neighbors = []
        for relation in self.relations:
            if relation.source.name == entity_name:
                if relation_type is None or relation.relation_type == relation_type:
                    neighbors.append(relation.target)
        return neighbors

    def find_path(self, start: str, end: str, max_depth: int = 3) -> Optional[List[str]]:
        """Find path between two entities (BFS)."""
        if start not in self.entities or end not in self.entities:
            return None

        queue = [(start, [start])]
        visited = {start}

        while queue:
            current, path = queue.pop(0)

            if len(path) > max_depth:
                continue

            if current == end:
                return path

            for neighbor in self.adjacency.get(current, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return None

    def to_dict(self) -> Dict[str, Any]:
        """Export graph to dictionary."""
        return {
            "entities": [
                {"name": e.name, "type": e.type, "properties": e.properties}
                for e in self.entities.values()
            ],
            "relations": [
                {
                    "source": r.source.name,
                    "target": r.target.name,
                    "type": r.relation_type,
                    "properties": r.properties
                }
                for r in self.relations
            ]
        }


class KGExtractor:
    """
    Extract entities and relations from text using LLM.

    Uses Grok to identify entities and their relationships.
    """

    def __init__(self, grok_client: Optional[GrokClient] = None):
        """Initialize extractor."""
        self.grok_client = grok_client or GrokClient()
        logger.info("Initialized KGExtractor")

    def extract_entities_and_relations(self, text: str) -> Tuple[List[Entity], List[Relation]]:
        """
        Extract entities and relations from text.

        Args:
            text: Text to process

        Returns:
            Tuple of (entities, relations)
        """
        prompt = f"""Extract entities and relationships from the following text.
Return them in JSON format with two arrays: "entities" and "relations".

Each entity should have: name, type
Each relation should have: source (entity name), target (entity name), type

Text: {text}

JSON:"""

        messages = [Message.user(prompt)]

        try:
            response = self.grok_client.chat_completion(
                messages=messages,
                temperature=0.3,
                max_tokens=1000
            )

            # Parse JSON response
            content = response.content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]

            data = json.loads(content.strip())

            # Create entities
            entities = []
            entity_map = {}
            for e in data.get("entities", []):
                entity = Entity(name=e["name"], type=e["type"])
                entities.append(entity)
                entity_map[entity.name] = entity

            # Create relations
            relations = []
            for r in data.get("relations", []):
                source = entity_map.get(r["source"])
                target = entity_map.get(r["target"])
                if source and target:
                    relation = Relation(
                        source=source,
                        target=target,
                        relation_type=r["type"]
                    )
                    relations.append(relation)

            logger.info(f"Extracted {len(entities)} entities and {len(relations)} relations")
            return entities, relations

        except Exception as e:
            logger.error(f"Error extracting entities: {e}")
            return [], []


class KnowledgeGraphRAG(BaseRAGPipeline):
    """
    RAG system enhanced with knowledge graph.

    Combines vector-based retrieval with graph-based reasoning
    for more sophisticated question answering.
    """

    def __init__(
        self,
        grok_client: Optional[GrokClient] = None,
        kg: Optional[KnowledgeGraph] = None
    ):
        """
        Initialize KG-RAG.

        Args:
            grok_client: GrokClient instance
            kg: Knowledge graph instance
        """
        self.grok_client = grok_client or GrokClient()
        self.kg = kg or KnowledgeGraph()
        self.extractor = KGExtractor(self.grok_client)

        # Initialize base class with dummy retriever
        super().__init__(
            retriever=None,  # We override retrieval
            llm=self.grok_client
        )

        logger.info("Initialized KnowledgeGraphRAG")

    def add_document(self, document: Document) -> None:
        """
        Add document and extract knowledge.

        Args:
            document: Document to process
        """
        entities, relations = self.extractor.extract_entities_and_relations(
            document.content
        )

        for entity in entities:
            entity.properties["source_doc"] = document.id
            self.kg.add_entity(entity)

        for relation in relations:
            relation.properties["source_doc"] = document.id
            self.kg.add_relation(relation)

        logger.info(f"Added document {document.id} to knowledge graph")

    def query(
        self,
        question: str,
        use_graph_reasoning: bool = True,
        temperature: float = 0.7
    ) -> RAGResponse:
        """
        Query using knowledge graph.

        Args:
            question: Question to answer
            use_graph_reasoning: Whether to use graph reasoning
            temperature: LLM temperature

        Returns:
            RAGResponse
        """
        import time
        start_time = time.time()

        # Extract entities from question
        entities, _ = self.extractor.extract_entities_and_relations(question)

        # Find relevant subgraph
        relevant_info = []
        if use_graph_reasoning and entities:
            for entity in entities:
                kg_entity = self.kg.get_entity(entity.name)
                if kg_entity:
                    # Get neighbors
                    neighbors = self.kg.get_neighbors(entity.name)
                    relevant_info.append(
                        f"Entity: {entity.name} (type: {kg_entity.type})"
                    )
                    for neighbor in neighbors:
                        relevant_info.append(f"  - Related to: {neighbor.name}")

        # Create context from graph
        context = "\n".join(relevant_info) if relevant_info else "No graph context found."

        # Generate answer
        prompt = f"""Answer the question using the knowledge graph context.

Knowledge Graph Context:
{context}

Question: {question}

Answer:"""

        messages = [
            Message.system("You are a helpful assistant that uses knowledge graphs to answer questions."),
            Message.user(prompt)
        ]

        try:
            response = self.grok_client.chat_completion(
                messages=messages,
                temperature=temperature
            )
            answer = response.content

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            answer = f"Error: {str(e)}"

        execution_time = time.time() - start_time

        return RAGResponse(
            answer=answer,
            sources=[],
            context=context,
            metadata={
                "graph_entities": len(self.kg.entities),
                "graph_relations": len(self.kg.relations),
                "entities_in_query": len(entities)
            },
            execution_time=execution_time
        )

    def export_graph(self, filepath: Path) -> None:
        """Export knowledge graph to file."""
        with open(filepath, 'w') as f:
            json.dump(self.kg.to_dict(), f, indent=2)
        logger.info(f"Exported knowledge graph to {filepath}")


# Example usage
if __name__ == "__main__":
    from logger import setup_logging

    setup_logging(level="INFO")

    # Initialize
    kg_rag = KnowledgeGraphRAG()

    # Add sample documents
    docs = [
        Document(
            content="RAG is a technique that combines retrieval with generation. "
                   "It was popularized by Facebook AI Research.",
            metadata={"source": "doc1"}
        ),
        Document(
            content="Vector databases like ChromaDB enable semantic search. "
                   "They store embeddings for fast similarity matching.",
            metadata={"source": "doc2"}
        )
    ]

    print("Adding documents to knowledge graph...")
    for doc in docs:
        kg_rag.add_document(doc)

    # Query
    print("\nQuerying knowledge graph...")
    response = kg_rag.query("What is RAG and who developed it?")

    print(f"\nAnswer: {response.answer}")
    print(f"\nContext:\n{response.context}")
    print(f"\nMetadata: {response.metadata}")
