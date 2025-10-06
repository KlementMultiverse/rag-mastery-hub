"""
LangGraph-Style Workflow Agent with Grok.

This module implements a LangGraph-inspired stateful workflow system
using graph-based agent orchestration. Supports conditional edges,
state management, and complex workflow patterns.

Features:
- Graph-based workflow definition
- State management across nodes
- Conditional routing
- Cyclic and acyclic graphs
- Error handling and recovery

Use Case: Complex workflows, state machines, decision trees, iterative processes
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable, TypedDict
from dataclasses import dataclass, field
from enum import Enum

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from clients.grok_client import GrokClient, Message
from logger import get_logger

logger = get_logger(__name__)


class NodeType(Enum):
    """Types of workflow nodes."""
    START = "start"
    END = "end"
    PROCESS = "process"
    DECISION = "decision"


@dataclass
class WorkflowState:
    """
    State object that flows through the workflow.

    Can contain any data needed by workflow nodes.
    """
    messages: List[str] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)
    current_node: Optional[str] = None
    iteration: int = 0
    max_iterations: int = 10

    def update(self, **kwargs) -> "WorkflowState":
        """Update state with new values."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                self.data[key] = value
        return self

    def add_message(self, message: str) -> None:
        """Add message to state."""
        self.messages.append(message)


class WorkflowNode:
    """
    Node in the workflow graph.

    Each node processes the state and optionally determines the next node.
    """

    def __init__(
        self,
        name: str,
        node_type: NodeType = NodeType.PROCESS,
        process_fn: Optional[Callable[[WorkflowState], WorkflowState]] = None
    ):
        """
        Initialize workflow node.

        Args:
            name: Node name
            node_type: Type of node
            process_fn: Function to process state
        """
        self.name = name
        self.node_type = node_type
        self.process_fn = process_fn or self._default_process

        logger.debug(f"Created workflow node: {name} ({node_type.value})")

    def _default_process(self, state: WorkflowState) -> WorkflowState:
        """Default processing function."""
        return state

    def execute(self, state: WorkflowState) -> WorkflowState:
        """
        Execute the node.

        Args:
            state: Current workflow state

        Returns:
            Updated state
        """
        logger.info(f"Executing node: {self.name}")
        state.current_node = self.name
        return self.process_fn(state)


class ConditionalEdge:
    """
    Conditional edge for routing between nodes.

    Determines next node based on state.
    """

    def __init__(
        self,
        condition_fn: Callable[[WorkflowState], str],
        routes: Dict[str, str]
    ):
        """
        Initialize conditional edge.

        Args:
            condition_fn: Function that returns route key
            routes: Mapping from route keys to node names
        """
        self.condition_fn = condition_fn
        self.routes = routes

    def get_next_node(self, state: WorkflowState) -> Optional[str]:
        """
        Get next node based on state.

        Args:
            state: Current state

        Returns:
            Next node name
        """
        route_key = self.condition_fn(state)
        next_node = self.routes.get(route_key)

        logger.debug(f"Conditional route: {route_key} -> {next_node}")
        return next_node


class StateGraph:
    """
    Graph-based workflow with state management.

    Defines and executes stateful workflows with conditional routing.
    """

    def __init__(self):
        """Initialize state graph."""
        self.nodes: Dict[str, WorkflowNode] = {}
        self.edges: Dict[str, List[str]] = {}
        self.conditional_edges: Dict[str, ConditionalEdge] = {}
        self.start_node: Optional[str] = None
        self.end_nodes: List[str] = []

        logger.info("Initialized StateGraph")

    def add_node(
        self,
        name: str,
        process_fn: Callable[[WorkflowState], WorkflowState],
        node_type: NodeType = NodeType.PROCESS
    ) -> None:
        """
        Add node to graph.

        Args:
            name: Node name
            process_fn: Processing function
            node_type: Type of node
        """
        node = WorkflowNode(name, node_type, process_fn)
        self.nodes[name] = node

        if node_type == NodeType.START:
            self.start_node = name
        elif node_type == NodeType.END:
            self.end_nodes.append(name)

    def add_edge(self, from_node: str, to_node: str) -> None:
        """
        Add edge between nodes.

        Args:
            from_node: Source node
            to_node: Target node
        """
        if from_node not in self.edges:
            self.edges[from_node] = []
        self.edges[from_node].append(to_node)

    def add_conditional_edge(
        self,
        from_node: str,
        condition_fn: Callable[[WorkflowState], str],
        routes: Dict[str, str]
    ) -> None:
        """
        Add conditional edge.

        Args:
            from_node: Source node
            condition_fn: Condition function
            routes: Route mapping
        """
        edge = ConditionalEdge(condition_fn, routes)
        self.conditional_edges[from_node] = edge

    def compile(self) -> "CompiledGraph":
        """
        Compile the graph for execution.

        Returns:
            Compiled graph
        """
        if not self.start_node:
            raise ValueError("Start node not defined")

        logger.info("Compiled workflow graph")
        return CompiledGraph(self)


class CompiledGraph:
    """
    Compiled and executable workflow graph.

    Manages workflow execution and state transitions.
    """

    def __init__(self, graph: StateGraph):
        """
        Initialize compiled graph.

        Args:
            graph: State graph to compile
        """
        self.graph = graph

    def invoke(self, initial_state: Optional[WorkflowState] = None) -> WorkflowState:
        """
        Execute workflow.

        Args:
            initial_state: Initial workflow state

        Returns:
            Final state
        """
        state = initial_state or WorkflowState()

        if not self.graph.start_node:
            raise ValueError("No start node defined")

        current_node = self.graph.start_node

        while current_node:
            # Check iteration limit
            state.iteration += 1
            if state.iteration > state.max_iterations:
                logger.warning("Max iterations reached")
                break

            # Execute current node
            node = self.graph.nodes.get(current_node)
            if not node:
                logger.error(f"Node not found: {current_node}")
                break

            state = node.execute(state)

            # Check if end node
            if current_node in self.graph.end_nodes:
                logger.info("Reached end node")
                break

            # Get next node
            next_node = self._get_next_node(current_node, state)
            current_node = next_node

        logger.info(f"Workflow completed in {state.iteration} iterations")
        return state

    def _get_next_node(self, current_node: str, state: WorkflowState) -> Optional[str]:
        """Get next node based on edges and conditions."""
        # Check conditional edges first
        if current_node in self.graph.conditional_edges:
            return self.graph.conditional_edges[current_node].get_next_node(state)

        # Check regular edges
        if current_node in self.graph.edges:
            edges = self.graph.edges[current_node]
            return edges[0] if edges else None

        return None


# Example: RAG workflow with LangGraph
class RAGWorkflow:
    """
    RAG workflow using LangGraph pattern.

    Demonstrates a complete RAG pipeline as a graph workflow.
    """

    def __init__(self, grok_client: Optional[GrokClient] = None):
        """Initialize RAG workflow."""
        self.grok_client = grok_client or GrokClient()
        self.graph = self._build_graph()

    def _build_graph(self) -> CompiledGraph:
        """Build the RAG workflow graph."""
        graph = StateGraph()

        # Add nodes
        graph.add_node("start", self._start_node, NodeType.START)
        graph.add_node("analyze_query", self._analyze_query)
        graph.add_node("decide_strategy", self._decide_strategy, NodeType.DECISION)
        graph.add_node("simple_retrieval", self._simple_retrieval)
        graph.add_node("complex_retrieval", self._complex_retrieval)
        graph.add_node("generate_answer", self._generate_answer)
        graph.add_node("validate_answer", self._validate_answer)
        graph.add_node("end", self._end_node, NodeType.END)

        # Add edges
        graph.add_edge("start", "analyze_query")
        graph.add_edge("analyze_query", "decide_strategy")

        # Conditional routing based on query complexity
        graph.add_conditional_edge(
            "decide_strategy",
            lambda s: s.data.get("strategy", "simple"),
            {
                "simple": "simple_retrieval",
                "complex": "complex_retrieval"
            }
        )

        graph.add_edge("simple_retrieval", "generate_answer")
        graph.add_edge("complex_retrieval", "generate_answer")
        graph.add_edge("generate_answer", "validate_answer")

        # Conditional validation
        graph.add_conditional_edge(
            "validate_answer",
            lambda s: "end" if s.data.get("valid", True) else "generate_answer",
            {
                "end": "end",
                "retry": "generate_answer"
            }
        )

        return graph.compile()

    def _start_node(self, state: WorkflowState) -> WorkflowState:
        """Start node."""
        logger.info("Starting RAG workflow")
        state.add_message("Workflow started")
        return state

    def _analyze_query(self, state: WorkflowState) -> WorkflowState:
        """Analyze query complexity."""
        query = state.data.get("query", "")

        # Simple heuristic for complexity
        is_complex = len(query.split()) > 15 or "?" in query

        state.update(
            analyzed=True,
            query_length=len(query),
            is_complex=is_complex
        )
        state.add_message(f"Analyzed query: complex={is_complex}")

        return state

    def _decide_strategy(self, state: WorkflowState) -> WorkflowState:
        """Decide retrieval strategy."""
        strategy = "complex" if state.data.get("is_complex") else "simple"
        state.update(strategy=strategy)
        state.add_message(f"Selected strategy: {strategy}")
        return state

    def _simple_retrieval(self, state: WorkflowState) -> WorkflowState:
        """Simple retrieval."""
        state.add_message("Performing simple retrieval")
        state.update(retrieved_docs=["Doc 1", "Doc 2"])
        return state

    def _complex_retrieval(self, state: WorkflowState) -> WorkflowState:
        """Complex retrieval with reranking."""
        state.add_message("Performing complex retrieval with reranking")
        state.update(retrieved_docs=["Doc 1", "Doc 2", "Doc 3"])
        return state

    def _generate_answer(self, state: WorkflowState) -> WorkflowState:
        """Generate answer using Grok."""
        query = state.data.get("query", "")
        docs = state.data.get("retrieved_docs", [])

        prompt = f"Query: {query}\nDocs: {docs}\nAnswer:"

        messages = [Message.user(prompt)]
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=0.7,
            max_tokens=200
        )

        state.update(answer=response.content)
        state.add_message("Generated answer")

        return state

    def _validate_answer(self, state: WorkflowState) -> WorkflowState:
        """Validate answer quality."""
        answer = state.data.get("answer", "")
        is_valid = len(answer) > 10  # Simple validation

        state.update(valid=is_valid)
        state.add_message(f"Validated answer: valid={is_valid}")

        return state

    def _end_node(self, state: WorkflowState) -> WorkflowState:
        """End node."""
        state.add_message("Workflow completed")
        return state

    def run(self, query: str) -> Dict[str, Any]:
        """
        Run RAG workflow.

        Args:
            query: User query

        Returns:
            Workflow results
        """
        initial_state = WorkflowState()
        initial_state.update(query=query)

        final_state = self.graph.invoke(initial_state)

        return {
            "query": query,
            "answer": final_state.data.get("answer", ""),
            "strategy": final_state.data.get("strategy", ""),
            "iterations": final_state.iteration,
            "messages": final_state.messages
        }


# Example usage
def main():
    """Demonstrate LangGraph-style workflow."""
    from logger import setup_logging

    setup_logging(level="INFO")

    # Create workflow
    workflow = RAGWorkflow()

    # Run queries
    queries = [
        "What is RAG?",  # Simple
        "Can you explain in detail how Retrieval-Augmented Generation works and what are its main advantages?"  # Complex
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}\n")

        result = workflow.run(query)

        print(f"Strategy: {result['strategy']}")
        print(f"Answer: {result['answer']}")
        print(f"Iterations: {result['iterations']}")
        print(f"\nWorkflow steps:")
        for msg in result['messages']:
            print(f"  - {msg}")


if __name__ == "__main__":
    main()
