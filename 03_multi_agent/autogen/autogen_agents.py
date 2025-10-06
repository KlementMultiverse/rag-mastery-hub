"""
AutoGen-Style Multi-Agent System with Grok.

This module implements an AutoGen-inspired multi-agent system using Grok.
Features conversation-based agent collaboration with automatic role assignment.

Features:
- Conversational multi-agent interaction
- User proxy agent for human-in-the-loop
- Assistant agents for specialized tasks
- Group chat for multi-agent collaboration

Use Case: Collaborative coding, complex reasoning, iterative problem solving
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


class AutoGenAgent:
    """
    AutoGen-style conversational agent.

    Agents communicate through natural language messages
    and can request actions from each other.
    """

    def __init__(
        self,
        name: str,
        system_message: str,
        grok_client: Optional[GrokClient] = None,
        max_consecutive_auto_reply: int = 5
    ):
        """
        Initialize AutoGen agent.

        Args:
            name: Agent name
            system_message: System message defining behavior
            grok_client: Grok client
            max_consecutive_auto_reply: Max auto-replies
        """
        self.name = name
        self.system_message = system_message
        self.grok_client = grok_client or GrokClient()
        self.max_consecutive_auto_reply = max_consecutive_auto_reply
        self.conversation: List[Dict[str, str]] = []

        logger.info(f"Initialized AutoGen agent: {name}")

    def send(
        self,
        message: str,
        recipient: Optional["AutoGenAgent"] = None,
        request_reply: bool = True
    ) -> Optional[str]:
        """
        Send message to another agent.

        Args:
            message: Message content
            recipient: Recipient agent
            request_reply: Whether to request a reply

        Returns:
            Reply if request_reply is True
        """
        logger.info(f"{self.name} ’ {recipient.name if recipient else 'None'}: {message[:50]}...")

        if recipient and request_reply:
            return recipient.receive(message, self)

        return None

    def receive(self, message: str, sender: "AutoGenAgent") -> str:
        """
        Receive message from another agent.

        Args:
            message: Message content
            sender: Sender agent

        Returns:
            Reply message
        """
        # Add to conversation history
        self.conversation.append({
            "role": "user",
            "content": f"From {sender.name}: {message}"
        })

        # Generate reply
        reply = self.generate_reply(sender)

        # Add reply to history
        self.conversation.append({
            "role": "assistant",
            "content": reply
        })

        return reply

    def generate_reply(self, sender: Optional["AutoGenAgent"] = None) -> str:
        """
        Generate reply to sender.

        Args:
            sender: Sender agent

        Returns:
            Generated reply
        """
        # Build messages for Grok
        messages = [Message.system(self.system_message)]

        # Add conversation history
        for msg in self.conversation[-10:]:  # Last 10 messages
            if msg["role"] == "user":
                messages.append(Message.user(msg["content"]))
            else:
                messages.append(Message.assistant(msg["content"]))

        # Generate response
        response = self.grok_client.chat_completion(
            messages=messages,
            temperature=0.7
        )

        return response.content

    def reset(self) -> None:
        """Reset conversation history."""
        self.conversation = []


class UserProxyAgent(AutoGenAgent):
    """
    User proxy agent that can execute code and interact with humans.

    Represents the human user in the conversation.
    """

    def __init__(
        self,
        name: str = "UserProxy",
        grok_client: Optional[GrokClient] = None,
        code_execution: bool = False
    ):
        """
        Initialize user proxy agent.

        Args:
            name: Agent name
            grok_client: Grok client
            code_execution: Whether to enable code execution
        """
        system_message = """You are a helpful user proxy that represents the human user.
You can execute code, provide feedback, and coordinate with other agents.
Always prioritize user safety and correctness."""

        super().__init__(name, system_message, grok_client)
        self.code_execution = code_execution

    def execute_code(self, code: str, language: str = "python") -> Dict[str, Any]:
        """
        Execute code (placeholder - for safety, not actually executing).

        Args:
            code: Code to execute
            language: Programming language

        Returns:
            Execution result
        """
        logger.warning("Code execution is disabled for safety")
        return {
            "status": "disabled",
            "message": "Code execution disabled for safety"
        }


class AssistantAgent(AutoGenAgent):
    """
    Assistant agent for specialized tasks.

    Can perform specific roles like coding, research, analysis, etc.
    """

    def __init__(
        self,
        name: str,
        specialty: str,
        grok_client: Optional[GrokClient] = None
    ):
        """
        Initialize assistant agent.

        Args:
            name: Agent name
            specialty: Agent's specialty/role
            grok_client: Grok client
        """
        system_message = f"""You are an AI assistant specialized in {specialty}.
Provide expert help in your domain while collaborating with other agents.
Be precise, helpful, and thorough."""

        super().__init__(name, system_message, grok_client)
        self.specialty = specialty


class GroupChat:
    """
    Group chat for multi-agent collaboration.

    Manages conversation flow between multiple agents.
    """

    def __init__(
        self,
        agents: List[AutoGenAgent],
        max_rounds: int = 10
    ):
        """
        Initialize group chat.

        Args:
            agents: List of participating agents
            max_rounds: Maximum conversation rounds
        """
        self.agents = agents
        self.max_rounds = max_rounds
        self.messages: List[Dict[str, Any]] = []

        logger.info(f"Initialized GroupChat with {len(agents)} agents")

    def run(self, initial_message: str) -> List[Dict[str, Any]]:
        """
        Run group chat.

        Args:
            initial_message: Message to start the conversation

        Returns:
            List of all messages exchanged
        """
        self.messages = []

        # Start with first agent
        current_speaker = self.agents[0]
        message = initial_message

        for round_num in range(self.max_rounds):
            logger.info(f"Round {round_num + 1}/{self.max_rounds}")

            # Record message
            self.messages.append({
                "round": round_num + 1,
                "speaker": current_speaker.name,
                "message": message
            })

            # Check for termination
            if self._should_terminate(message):
                logger.info("Conversation terminated")
                break

            # Select next speaker
            next_speaker = self._select_next_speaker(current_speaker, message)

            if not next_speaker:
                logger.info("No next speaker, ending conversation")
                break

            # Get reply from next speaker
            message = next_speaker.receive(message, current_speaker)
            current_speaker = next_speaker

        return self.messages

    def _should_terminate(self, message: str) -> bool:
        """Check if conversation should terminate."""
        termination_keywords = ["TERMINATE", "FINISHED", "COMPLETE", "DONE"]
        message_upper = message.upper()
        return any(keyword in message_upper for keyword in termination_keywords)

    def _select_next_speaker(
        self,
        current_speaker: AutoGenAgent,
        message: str
    ) -> Optional[AutoGenAgent]:
        """
        Select next speaker based on context.

        Args:
            current_speaker: Current speaker
            message: Current message

        Returns:
            Next agent to speak
        """
        # Simple round-robin for now
        current_index = self.agents.index(current_speaker)
        next_index = (current_index + 1) % len(self.agents)
        return self.agents[next_index]


# Example usage
def main():
    """Demonstrate AutoGen-style multi-agent system."""
    from logger import setup_logging

    setup_logging(level="INFO")

    # Create agents
    user_proxy = UserProxyAgent(name="User")
    coder = AssistantAgent(name="Coder", specialty="Python programming and software engineering")
    reviewer = AssistantAgent(name="Reviewer", specialty="Code review and quality assurance")

    # Create group chat
    group_chat = GroupChat(
        agents=[user_proxy, coder, reviewer],
        max_rounds=6
    )

    # Run conversation
    initial_task = """Create a simple Python function to calculate fibonacci numbers.
Then review it for efficiency and correctness."""

    print(f"\nInitial Task: {initial_task}\n")
    print("="*60)

    messages = group_chat.run(initial_task)

    # Display conversation
    print("\nConversation:")
    for msg in messages:
        print(f"\n[Round {msg['round']}] {msg['speaker']}:")
        print(msg['message'][:200] + "..." if len(msg['message']) > 200 else msg['message'])


if __name__ == "__main__":
    main()
