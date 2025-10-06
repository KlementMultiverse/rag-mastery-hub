"""
LangChain Multi-Agent System with Grok.

This module implements a multi-agent system using LangChain and Grok API.
Agents collaborate to solve complex tasks through role specialization.

Agents:
- Research Agent: Finds and synthesizes information
- Analysis Agent: Analyzes data and provides insights
- Planning Agent: Creates execution plans
- Coordinator: Orchestrates agent collaboration

Use Case: Complex workflows, multi-step reasoning, collaborative problem-solving
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

from clients.grok_client import GrokClient, Message
from logger import get_logger

logger = get_logger(__name__)


class AgentRole(Enum):
    """Agent roles in the system."""
    RESEARCHER = "researcher"
    ANALYST = "analyst"
    PLANNER = "planner"
    COORDINATOR = "coordinator"


@dataclass
class AgentMessage:
    """Message between agents."""
    sender: str
    receiver: str
    content: str
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseAgent:
    """
    Base agent class.

    All agents inherit from this and implement their specific behavior.
    """

    def __init__(
        self,
        name: str,
        role: AgentRole,
        system_prompt: str,
        grok_client: Optional[GrokClient] = None
    ):
        """
        Initialize agent.

        Args:
            name: Agent name
            role: Agent role
            system_prompt: System prompt defining agent behavior
            grok_client: Grok client instance
        """
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.grok_client = grok_client or GrokClient()
        self.conversation_history: List[Message] = []

        logger.info(f"Initialized agent: {name} ({role.value})")

    def process(self, task: str, context: Optional[str] = None) -> str:
        """
        Process a task.

        Args:
            task: Task description
            context: Optional context

        Returns:
            Agent's response
        """
        # Build prompt
        prompt = task
        if context:
            prompt = f"Context:\n{context}\n\nTask: {task}"

        # Create messages
        messages = [
            Message.system(self.system_prompt),
            Message.user(prompt)
        ]

        # Add conversation history
        messages.extend(self.conversation_history[-4:])  # Last 4 messages

        # Generate response
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=0.7
        )

        # Update history
        self.conversation_history.append(Message.user(prompt))
        self.conversation_history.append(Message.assistant(response.content))

        logger.info(f"Agent {self.name} processed task")
        return response.content

    def reset(self) -> None:
        """Reset conversation history."""
        self.conversation_history = []


class ResearchAgent(BaseAgent):
    """
    Agent specialized in research and information gathering.
    """

    def __init__(self, name: str = "Researcher", grok_client: Optional[GrokClient] = None):
        system_prompt = """You are a research specialist. Your role is to:
- Gather relevant information on topics
- Synthesize information from multiple sources
- Provide comprehensive overviews
- Cite sources and evidence

Be thorough, accurate, and well-sourced in your research."""

        super().__init__(name, AgentRole.RESEARCHER, system_prompt, grok_client)

    def research(self, topic: str, focus: Optional[str] = None) -> str:
        """
        Conduct research on a topic.

        Args:
            topic: Topic to research
            focus: Optional focus area

        Returns:
            Research findings
        """
        task = f"Research the following topic: {topic}"
        if focus:
            task += f"\nFocus specifically on: {focus}"

        return self.process(task)


class AnalysisAgent(BaseAgent):
    """
    Agent specialized in data analysis and insights.
    """

    def __init__(self, name: str = "Analyst", grok_client: Optional[GrokClient] = None):
        system_prompt = """You are a data analyst. Your role is to:
- Analyze information and data
- Identify patterns and trends
- Provide actionable insights
- Make evidence-based recommendations

Be analytical, objective, and insight-driven."""

        super().__init__(name, AgentRole.ANALYST, system_prompt, grok_client)

    def analyze(self, data: str, question: Optional[str] = None) -> str:
        """
        Analyze data.

        Args:
            data: Data to analyze
            question: Optional specific question

        Returns:
            Analysis results
        """
        task = "Analyze the following data and provide insights:"
        if question:
            task += f"\nSpecific question: {question}"

        return self.process(task, context=data)


class PlanningAgent(BaseAgent):
    """
    Agent specialized in planning and strategy.
    """

    def __init__(self, name: str = "Planner", grok_client: Optional[GrokClient] = None):
        system_prompt = """You are a strategic planner. Your role is to:
- Create detailed execution plans
- Break down complex tasks into steps
- Identify dependencies and requirements
- Anticipate challenges and solutions

Be strategic, practical, and comprehensive."""

        super().__init__(name, AgentRole.PLANNER, system_prompt, grok_client)

    def create_plan(self, goal: str, constraints: Optional[str] = None) -> str:
        """
        Create an execution plan.

        Args:
            goal: Goal to achieve
            constraints: Optional constraints

        Returns:
            Execution plan
        """
        task = f"Create a detailed plan to achieve: {goal}"
        if constraints:
            task += f"\nConstraints: {constraints}"

        return self.process(task)


class MultiAgentCoordinator:
    """
    Coordinates multiple agents to solve complex tasks.

    Orchestrates agent collaboration and information flow.
    """

    def __init__(self, grok_client: Optional[GrokClient] = None):
        """Initialize coordinator."""
        self.grok_client = grok_client or GrokClient()
        self.agents: Dict[str, BaseAgent] = {}
        self.message_history: List[AgentMessage] = []

        logger.info("Initialized MultiAgentCoordinator")

    def add_agent(self, agent: BaseAgent) -> None:
        """Add agent to the system."""
        self.agents[agent.name] = agent
        logger.info(f"Added agent: {agent.name}")

    def execute_workflow(
        self,
        task: str,
        workflow_steps: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """
        Execute a multi-agent workflow.

        Args:
            task: Main task description
            workflow_steps: List of steps, each with 'agent' and 'action'

        Returns:
            Dictionary with results from each step
        """
        results = {"task": task, "steps": []}

        context = f"Main task: {task}"

        for i, step in enumerate(workflow_steps, 1):
            agent_name = step.get("agent")
            action = step.get("action")

            agent = self.agents.get(agent_name)
            if not agent:
                logger.warning(f"Agent {agent_name} not found")
                continue

            logger.info(f"Step {i}: {agent_name} - {action}")

            # Execute step
            result = agent.process(action, context=context)

            # Store result
            step_result = {
                "step": i,
                "agent": agent_name,
                "action": action,
                "result": result
            }
            results["steps"].append(step_result)

            # Update context for next step
            context += f"\n\nStep {i} ({agent_name}): {result[:200]}..."

            # Record message
            message = AgentMessage(
                sender=agent_name,
                receiver="coordinator",
                content=result,
                metadata={"step": i, "action": action}
            )
            self.message_history.append(message)

        return results

    def collaborative_solve(self, problem: str) -> str:
        """
        Solve a problem collaboratively using all agents.

        Args:
            problem: Problem to solve

        Returns:
            Final solution
        """
        logger.info(f"Collaborative problem solving: {problem}")

        # Define workflow
        workflow = [
            {"agent": "Researcher", "action": f"Research background on: {problem}"},
            {"agent": "Analyst", "action": "Analyze the research findings and identify key insights"},
            {"agent": "Planner", "action": "Create a solution plan based on the analysis"}
        ]

        # Execute workflow
        results = self.execute_workflow(problem, workflow)

        # Synthesize final answer
        synthesis_prompt = f"""Synthesize the following agent outputs into a coherent solution:

Problem: {problem}

Agent Outputs:
{self._format_results(results)}

Provide a comprehensive final answer:"""

        messages = [Message.user(synthesis_prompt)]
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=0.7
        )

        return response.content

    def _format_results(self, results: Dict[str, Any]) -> str:
        """Format results for synthesis."""
        formatted = []
        for step in results.get("steps", []):
            formatted.append(f"\n{step['agent']}:")
            formatted.append(step['result'][:300] + "...")
        return "\n".join(formatted)


# Example usage
def main():
    """Demonstrate multi-agent system."""
    from logger import setup_logging

    setup_logging(level="INFO")

    # Initialize coordinator
    coordinator = MultiAgentCoordinator()

    # Create agents
    researcher = ResearchAgent()
    analyst = AnalysisAgent()
    planner = PlanningAgent()

    # Add agents to coordinator
    coordinator.add_agent(researcher)
    coordinator.add_agent(analyst)
    coordinator.add_agent(planner)

    # Solve a problem collaboratively
    problem = "How can we implement a production-ready RAG system?"

    print(f"\nProblem: {problem}\n")
    print("="*60)

    solution = coordinator.collaborative_solve(problem)

    print(f"\nFinal Solution:\n{solution}")


if __name__ == "__main__":
    main()
