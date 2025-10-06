"""
Grok API Client for xAI's Grok model.

This module provides a production-ready client for interacting with xAI's Grok API,
including streaming support, error handling, retry logic, and rate limiting.
"""

import time
import json
from typing import Any, Dict, List, Optional, Generator, Union, Callable
from dataclasses import dataclass, asdict
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import GrokConfig
from logger import get_logger

logger = get_logger(__name__)


class GrokAPIError(Exception):
    """Base exception for Grok API errors."""
    pass


class GrokAuthenticationError(GrokAPIError):
    """Raised when authentication fails."""
    pass


class GrokRateLimitError(GrokAPIError):
    """Raised when rate limit is exceeded."""
    pass


class GrokTimeoutError(GrokAPIError):
    """Raised when request times out."""
    pass


class GrokValidationError(GrokAPIError):
    """Raised when request validation fails."""
    pass


@dataclass
class Message:
    """
    Represents a chat message.

    Attributes:
        role: Role of the message sender (system, user, assistant)
        content: Content of the message
    """
    role: str
    content: str

    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary for API request."""
        return {"role": self.role, "content": self.content}

    @classmethod
    def system(cls, content: str) -> "Message":
        """Create a system message."""
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        """Create a user message."""
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str) -> "Message":
        """Create an assistant message."""
        return cls(role="assistant", content=content)


@dataclass
class ChatCompletionRequest:
    """
    Request for chat completion.

    Attributes:
        messages: List of messages in the conversation
        model: Model to use for completion
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        top_p: Nucleus sampling parameter
        stream: Whether to stream the response
        stop: Stop sequences
        frequency_penalty: Frequency penalty
        presence_penalty: Presence penalty
    """
    messages: List[Message]
    model: str = "grok-beta"
    temperature: float = 0.7
    max_tokens: int = 2048
    top_p: float = 0.9
    stream: bool = False
    stop: Optional[List[str]] = None
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API request."""
        data = {
            "messages": [msg.to_dict() for msg in self.messages],
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "stream": self.stream,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
        }
        if self.stop:
            data["stop"] = self.stop
        return data


@dataclass
class ChatCompletionResponse:
    """
    Response from chat completion.

    Attributes:
        id: Unique identifier for the completion
        model: Model used for completion
        content: Generated content
        finish_reason: Reason for completion finish
        usage: Token usage statistics
        raw_response: Raw response from API
    """
    id: str
    model: str
    content: str
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, int]] = None
    raw_response: Optional[Dict[str, Any]] = None

    @classmethod
    def from_api_response(cls, response: Dict[str, Any]) -> "ChatCompletionResponse":
        """Create response object from API response."""
        choices = response.get("choices", [])
        if not choices:
            raise GrokAPIError("No choices in response")

        choice = choices[0]
        message = choice.get("message", {})

        return cls(
            id=response.get("id", ""),
            model=response.get("model", ""),
            content=message.get("content", ""),
            finish_reason=choice.get("finish_reason"),
            usage=response.get("usage"),
            raw_response=response
        )


class GrokClient:
    """
    Production-ready client for Grok API.

    This client provides a robust interface for interacting with xAI's Grok API,
    including automatic retries, rate limiting, streaming support, and
    comprehensive error handling.
    """

    def __init__(
        self,
        config: Optional[GrokConfig] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None
    ):
        """
        Initialize Grok client.

        Args:
            config: GrokConfig object (if None, uses defaults)
            api_key: API key (overrides config)
            base_url: Base URL (overrides config)
            timeout: Request timeout (overrides config)
            max_retries: Maximum retries (overrides config)
            retry_delay: Retry delay (overrides config)
        """
        # Use provided config or create default
        self.config = config or GrokConfig()

        # Override config values if provided
        if api_key:
            self.config.api_key = api_key
        if base_url:
            self.config.base_url = base_url
        if timeout:
            self.config.timeout = timeout
        if max_retries is not None:
            self.config.max_retries = max_retries
        if retry_delay is not None:
            self.config.retry_delay = retry_delay

        # Validate configuration
        self.config.validate()

        # Setup session with retry logic
        self.session = self._create_session()

        logger.info(
            "Initialized Grok client",
            extra={
                "model": self.config.model,
                "base_url": self.config.base_url
            }
        )

    def _create_session(self) -> requests.Session:
        """Create requests session with retry logic."""
        session = requests.Session()

        # Configure retries
        retry_strategy = Retry(
            total=self.config.max_retries,
            backoff_factor=self.config.retry_delay,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST", "GET"]
        )

        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        # Set headers
        session.headers.update({
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        })

        return session

    def _handle_error(self, response: requests.Response) -> None:
        """
        Handle API error responses.

        Args:
            response: HTTP response object

        Raises:
            GrokAuthenticationError: If authentication fails
            GrokRateLimitError: If rate limit exceeded
            GrokValidationError: If request validation fails
            GrokAPIError: For other API errors
        """
        try:
            error_data = response.json()
            error_message = error_data.get("error", {}).get("message", "Unknown error")
        except json.JSONDecodeError:
            error_message = response.text or "Unknown error"

        status_code = response.status_code

        if status_code == 401:
            raise GrokAuthenticationError(f"Authentication failed: {error_message}")
        elif status_code == 429:
            raise GrokRateLimitError(f"Rate limit exceeded: {error_message}")
        elif status_code == 400:
            raise GrokValidationError(f"Validation error: {error_message}")
        else:
            raise GrokAPIError(f"API error ({status_code}): {error_message}")

    def chat_completion(
        self,
        messages: List[Union[Message, Dict[str, str]]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[ChatCompletionResponse, Generator[str, None, None]]:
        """
        Create a chat completion.

        Args:
            messages: List of messages or Message objects
            model: Model to use (default from config)
            temperature: Sampling temperature (default from config)
            max_tokens: Maximum tokens (default from config)
            stream: Whether to stream response
            **kwargs: Additional parameters

        Returns:
            ChatCompletionResponse or Generator for streaming

        Raises:
            GrokAPIError: If API request fails
        """
        # Convert dict messages to Message objects
        message_objects = []
        for msg in messages:
            if isinstance(msg, dict):
                message_objects.append(Message(**msg))
            else:
                message_objects.append(msg)

        # Create request
        request = ChatCompletionRequest(
            messages=message_objects,
            model=model or self.config.model,
            temperature=temperature if temperature is not None else self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
            top_p=kwargs.get("top_p", self.config.top_p),
            stream=stream,
            stop=kwargs.get("stop"),
            frequency_penalty=kwargs.get("frequency_penalty", 0.0),
            presence_penalty=kwargs.get("presence_penalty", 0.0)
        )

        logger.debug(
            "Creating chat completion",
            extra={
                "model": request.model,
                "num_messages": len(request.messages),
                "stream": stream
            }
        )

        if stream:
            return self._stream_completion(request)
        else:
            return self._complete(request)

    def _complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """
        Execute non-streaming completion request.

        Args:
            request: ChatCompletionRequest object

        Returns:
            ChatCompletionResponse

        Raises:
            GrokAPIError: If request fails
            GrokTimeoutError: If request times out
        """
        url = f"{self.config.base_url}/chat/completions"

        try:
            start_time = time.time()

            response = self.session.post(
                url,
                json=request.to_dict(),
                timeout=self.config.timeout
            )

            elapsed_time = time.time() - start_time

            if response.status_code != 200:
                self._handle_error(response)

            response_data = response.json()
            result = ChatCompletionResponse.from_api_response(response_data)

            logger.info(
                "Chat completion successful",
                extra={
                    "model": result.model,
                    "finish_reason": result.finish_reason,
                    "usage": result.usage,
                    "duration_seconds": elapsed_time
                }
            )

            return result

        except requests.Timeout:
            logger.error("Request timeout", extra={"timeout": self.config.timeout})
            raise GrokTimeoutError(f"Request timed out after {self.config.timeout}s")
        except requests.RequestException as e:
            logger.error(f"Request failed: {e}")
            raise GrokAPIError(f"Request failed: {e}")

    def _stream_completion(
        self,
        request: ChatCompletionRequest
    ) -> Generator[str, None, None]:
        """
        Execute streaming completion request.

        Args:
            request: ChatCompletionRequest object

        Yields:
            Content chunks from the streaming response

        Raises:
            GrokAPIError: If request fails
        """
        url = f"{self.config.base_url}/chat/completions"

        try:
            response = self.session.post(
                url,
                json=request.to_dict(),
                stream=True,
                timeout=self.config.timeout
            )

            if response.status_code != 200:
                self._handle_error(response)

            for line in response.iter_lines():
                if not line:
                    continue

                line = line.decode('utf-8')

                if line.startswith('data: '):
                    data = line[6:]

                    if data == '[DONE]':
                        break

                    try:
                        chunk = json.loads(data)
                        choices = chunk.get('choices', [])
                        if choices:
                            delta = choices[0].get('delta', {})
                            content = delta.get('content', '')
                            if content:
                                yield content
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to decode chunk: {data}")
                        continue

        except requests.Timeout:
            raise GrokTimeoutError(f"Stream timed out after {self.config.timeout}s")
        except requests.RequestException as e:
            raise GrokAPIError(f"Stream failed: {e}")

    def simple_chat(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Simple chat interface for single-turn conversations.

        Args:
            prompt: User prompt
            system_message: Optional system message
            **kwargs: Additional parameters

        Returns:
            Generated response text
        """
        messages = []
        if system_message:
            messages.append(Message.system(system_message))
        messages.append(Message.user(prompt))

        response = self.chat_completion(messages, **kwargs)
        return response.content

    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.

        This is a simple estimation. For accurate counts, use the tokenizer API.

        Args:
            text: Text to count tokens for

        Returns:
            Estimated token count
        """
        # Rough estimate: ~4 characters per token
        return len(text) // 4

    def validate_messages(self, messages: List[Message]) -> bool:
        """
        Validate message list.

        Args:
            messages: List of messages to validate

        Returns:
            True if valid

        Raises:
            GrokValidationError: If validation fails
        """
        if not messages:
            raise GrokValidationError("Messages list cannot be empty")

        valid_roles = {"system", "user", "assistant"}
        for msg in messages:
            if msg.role not in valid_roles:
                raise GrokValidationError(f"Invalid role: {msg.role}")
            if not msg.content:
                raise GrokValidationError("Message content cannot be empty")

        return True

    def close(self) -> None:
        """Close the session."""
        self.session.close()
        logger.info("Closed Grok client session")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


if __name__ == "__main__":
    # Example usage
    import os
    from logger import setup_logging

    setup_logging(level="INFO")

    # Initialize client
    client = GrokClient()

    try:
        # Simple chat
        response = client.simple_chat(
            "What is RAG in the context of AI?",
            system_message="You are a helpful AI assistant."
        )
        print(f"\nResponse:\n{response}\n")

        # Chat with conversation history
        messages = [
            Message.system("You are a helpful AI assistant."),
            Message.user("What is Python?"),
            Message.assistant("Python is a high-level programming language."),
            Message.user("What are its main features?")
        ]

        response = client.chat_completion(messages)
        print(f"\nConversation Response:\n{response.content}\n")
        print(f"Usage: {response.usage}\n")

        # Streaming example
        print("\nStreaming Response:")
        messages = [Message.user("Count from 1 to 5")]
        for chunk in client.chat_completion(messages, stream=True):
            print(chunk, end='', flush=True)
        print("\n")

    except GrokAPIError as e:
        print(f"Error: {e}")
    finally:
        client.close()
