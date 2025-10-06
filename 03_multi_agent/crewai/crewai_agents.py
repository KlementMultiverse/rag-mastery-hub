"""
CrewAI-Style Multi-Agent System with Grok.

This module implements a CrewAI-inspired framework for building
autonomous AI agent teams. Agents have roles, goals, and tools,
and work together to accomplish complex tasks.

Features:
- Role-based agents with specific responsibilities
- Task delegation and execution
- Process orchestration (sequential, hierarchical)
- Tool usage for agents

Use Case: Business automation, complex workflows, team collaboration
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from clients.grok_client import GrokClient, Message
from logger import get_logger

logger = get_logger(__name__)


class ProcessType(Enum):
    """Process execution types."""
    SEQUENTIAL = "sequential"
    HIERARCHICAL = "hierarchical"
    PARALLEL = "parallel"


@dataclass
class Task:
    """
    Represents a task to be executed by an agent.

    Attributes:
        description: Task description
        expected_output: Expected output format
        agent: Agent assigned to this task
        context: Additional context
        tools: Tools available for this task
    """
    description: str
    expected_output: str
    agent: Optional["Agent"] = None
    context: Optional[List["Task"]] = None
    tools: Optional[List[Callable]] = None

    def __post_init__(self):
        if self.context is None:
            self.context = []
        if self.tools is None:
            self.tools = []


@dataclass
class Agent:
    """
    CrewAI-style agent with role, goal, and backstory.

    Attributes:
        role: Agent's role in the team
        goal: Agent's primary goal
        backstory: Agent's background and expertise
        tools: Tools available to the agent
        verbose: Whether to log detailed information
        allow_delegation: Whether agent can delegate tasks
    """
    role: str
    goal: str
    backstory: str
    tools: List[Callable] = field(default_factory=list)
    verbose: bool = True
    allow_delegation: bool = False
    grok_client: Optional[GrokClient] = None

    def __post_init__(self):
        if self.grok_client is None:
            self.grok_client = GrokClient()

        logger.info(f"Created agent: {self.role}")

    def execute_task(self, task: Task, context: Optional[str] = None) -> str:
        """
        Execute a task.

        Args:
            task: Task to execute
            context: Additional context from previous tasks

        Returns:
            Task result
        """
        # Build system prompt
        system_prompt = f"""You are a {self.role}.

Your goal: {self.goal}

Your background: {self.backstory}

Execute tasks professionally and thoroughly according to your role."""

        # Build task prompt
        task_prompt = f"""Task: {task.description}

Expected output: {task.expected_output}"""

        if context:
            task_prompt += f"\n\nContext from previous tasks:\n{context}"

        # Execute
        messages = [
            Message.system(system_prompt),
            Message.user(task_prompt)
        ]

        if self.verbose:
            logger.info(f"Agent {self.role} executing task: {task.description[:50]}...")

        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=0.7
        )

        result = response.content

        if self.verbose:
            logger.info(f"Agent {self.role} completed task")

        return result


class Crew:
    """
    Crew of agents working together.

    Orchestrates agent collaboration and task execution.
    """

    def __init__(
        self,
        agents: List[Agent],
        tasks: List[Task],
        process: ProcessType = ProcessType.SEQUENTIAL,
        verbose: bool = True
    ):
        """
        Initialize crew.

        Args:
            agents: List of agents in the crew
            tasks: List of tasks to execute
            process: Process type for task execution
            verbose: Whether to log detailed information
        """
        self.agents = agents
        self.tasks = tasks
        self.process = process
        self.verbose = verbose

        # Assign agents to tasks if not already assigned
        self._assign_agents()

        logger.info(f"Initialized crew with {len(agents)} agents and {len(tasks)} tasks")

    def _assign_agents(self) -> None:
        """Assign agents to tasks if not already assigned."""
        for task in self.tasks:
            if task.agent is None and self.agents:
                task.agent = self.agents[0]  # Default to first agent

    def kickoff(self) -> Dict[str, Any]:
        """
        Start crew execution.

        Returns:
            Execution results
        """
        logger.info("Crew kickoff initiated")

        if self.process == ProcessType.SEQUENTIAL:
            return self._execute_sequential()
        elif self.process == ProcessType.HIERARCHICAL:
            return self._execute_hierarchical()
        else:
            return self._execute_sequential()

    def _execute_sequential(self) -> Dict[str, Any]:
        """
        Execute tasks sequentially.

        Returns:
            Execution results
        """
        results = {
            "process": "sequential",
            "task_results": []
        }

        context = ""

        for i, task in enumerate(self.tasks, 1):
            if self.verbose:
                logger.info(f"Executing task {i}/{len(self.tasks)}: {task.description[:50]}...")

            # Execute task
            result = task.agent.execute_task(task, context)

            # Store result
            task_result = {
                "task_number": i,
                "description": task.description,
                "agent": task.agent.role,
                "result": result
            }
            results["task_results"].append(task_result)

            # Update context for next task
            context += f"\n\nTask {i} ({task.agent.role}):\n{result[:300]}..."

        # Final output is last task result
        results["final_output"] = results["task_results"][-1]["result"] if results["task_results"] else ""

        logger.info("Sequential execution completed")
        return results

    def _execute_hierarchical(self) -> Dict[str, Any]:
        """
        Execute tasks hierarchically with a manager agent.

        Returns:
            Execution results
        """
        # Create manager agent
        manager = Agent(
            role="Project Manager",
            goal="Coordinate team efforts and ensure quality deliverables",
            backstory="Experienced project manager with strong leadership skills",
            allow_delegation=True
        )

        results = {
            "process": "hierarchical",
            "task_results": []
        }

        # Manager delegates and coordinates
        for i, task in enumerate(self.tasks, 1):
            if self.verbose:
                logger.info(f"Manager delegating task {i}")

            # Manager reviews and delegates
            delegation_prompt = f"""As project manager, delegate this task to the {task.agent.role}:

Task: {task.description}

Provide clear instructions and success criteria."""

            messages = [
                Message.system(f"You are a {manager.role}. {manager.goal}"),
                Message.user(delegation_prompt)
            ]

            delegation = manager.grok_client.chat_completion(messages=messages)

            # Agent executes
            result = task.agent.execute_task(task)

            # Manager reviews
            review_prompt = f"""Review the following task result:

Task: {task.description}
Result: {result}

Approve or request revisions."""

            messages = [
                Message.system(f"You are a {manager.role}. {manager.goal}"),
                Message.user(review_prompt)
            ]

            review = manager.grok_client.chat_completion(messages=messages)

            task_result = {
                "task_number": i,
                "description": task.description,
                "agent": task.agent.role,
                "delegation": delegation.content,
                "result": result,
                "review": review.content
            }
            results["task_results"].append(task_result)

        results["final_output"] = results["task_results"][-1]["result"] if results["task_results"] else ""

        logger.info("Hierarchical execution completed")
        return results


# Example usage
def main():
    """Demonstrate CrewAI-style multi-agent system."""
    from logger import setup_logging

    setup_logging(level="INFO")

    # Define agents
    researcher = Agent(
        role="Senior Researcher",
        goal="Conduct thorough research and provide comprehensive insights",
        backstory="PhD researcher with 10 years of experience in AI and machine learning"
    )

    writer = Agent(
        role="Technical Writer",
        goal="Create clear, concise technical documentation",
        backstory="Technical writer with expertise in AI/ML documentation"
    )

    reviewer = Agent(
        role="Quality Reviewer",
        goal="Ensure accuracy and quality of deliverables",
        backstory="Senior engineer with strong attention to detail"
    )

    # Define tasks
    research_task = Task(
        description="Research the key benefits and challenges of RAG systems",
        expected_output="A comprehensive analysis of RAG systems",
        agent=researcher
    )

    writing_task = Task(
        description="Write a technical guide on implementing RAG systems based on the research",
        expected_output="A clear technical guide with examples",
        agent=writer,
        context=[research_task]
    )

    review_task = Task(
        description="Review the technical guide for accuracy and completeness",
        expected_output="Reviewed guide with feedback",
        agent=reviewer,
        context=[research_task, writing_task]
    )

    # Create crew
    crew = Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, writing_task, review_task],
        process=ProcessType.SEQUENTIAL,
        verbose=True
    )

    # Execute
    print("\nExecuting crew workflow...\n")
    print("="*60)

    results = crew.kickoff()

    # Display results
    print("\nCrew Execution Results:")
    print(f"Process: {results['process']}")
    print(f"\nFinal Output:\n{results['final_output'][:500]}...")


if __name__ == "__main__":
    main()
