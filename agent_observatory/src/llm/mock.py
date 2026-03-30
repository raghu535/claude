"""Mock LLM for testing and demos.

This module provides a mock LLM that returns deterministic responses
without making any API calls. Perfect for:
- Testing your agent without API costs
- Demos and examples
- Development when Ollama isn't available

The mock can be configured with custom responses or use defaults.
"""

from __future__ import annotations

import re
import time
import random
from typing import Optional, List, Dict, Callable, Any

from .base import BaseLLM, LLMConfig, LLMResponse, Message


class MockLLM(BaseLLM):
    """Mock LLM for testing and development.

    Returns predefined responses based on patterns or defaults.
    All calls are still traced and measured, so you can test
    your observability setup.

    Example:
        >>> llm = MockLLM()
        >>> response = llm.generate("Hello!")
        >>> print(response.content)
        "This is a mock response for testing purposes."

    With custom responses:
        >>> llm = MockLLM()
        >>> llm.add_response("weather", "It's sunny today!")
        >>> response = llm.generate("What's the weather?")
        >>> print(response.content)
        "It's sunny today!"

    With response function:
        >>> def my_responder(prompt):
        ...     return f"You said: {prompt}"
        >>> llm = MockLLM(responder=my_responder)
    """

    # Default responses for common patterns
    DEFAULT_RESPONSES = {
        r"hello|hi|hey": "Hello! I'm a mock AI assistant. How can I help you?",
        r"weather": "I'm a mock LLM, so I don't have access to real weather data. In my imaginary world, it's always sunny!",
        r"search|find|look": "I found some mock results for you: Result 1, Result 2, Result 3.",
        r"calculate|math|compute": "The answer is 42 (this is a mock calculation).",
        r"summarize|summary": "Here's a mock summary: The main points are A, B, and C.",
        r"analyze|analysis": "Mock analysis complete: The data shows interesting patterns.",
        r"write|compose|create": "Here's some mock content I've created for you.",
        r"explain|what is|tell me about": "Let me explain: This is a mock explanation of the topic.",
    }

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        responder: Optional[Callable[[str], str]] = None,
        latency_ms: float = 100.0,
        token_ratio: float = 0.25,
    ):
        """Initialize the mock LLM.

        Args:
            config: LLM configuration (model name used in traces)
            responder: Custom function to generate responses
            latency_ms: Simulated latency in milliseconds
            token_ratio: Ratio of completion tokens to prompt tokens
        """
        if config is None:
            config = LLMConfig(model="mock-llm")

        super().__init__(config)

        self._responder = responder
        self._latency_ms = latency_ms
        self._token_ratio = token_ratio
        self._custom_responses: Dict[str, str] = {}
        self._call_history: List[Dict[str, Any]] = []

    def add_response(self, pattern: str, response: str) -> None:
        """Add a custom response pattern.

        Args:
            pattern: Regex pattern to match in prompts
            response: Response to return when pattern matches

        Example:
            >>> llm.add_response(r"capital of (\w+)", "The capital is MockCity.")
        """
        self._custom_responses[pattern] = response

    def set_responder(self, responder: Callable[[str], str]) -> None:
        """Set a custom responder function.

        Args:
            responder: Function that takes prompt and returns response
        """
        self._responder = responder

    def _call_api(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """Generate a mock response.

        Args:
            messages: List of messages
            **kwargs: Generation parameters (ignored)

        Returns:
            Mock LLMResponse
        """
        # Simulate latency
        jitter = random.uniform(0.8, 1.2)
        time.sleep((self._latency_ms * jitter) / 1000)

        # Get the last user message
        prompt = ""
        for msg in reversed(messages):
            if msg.role == "user":
                prompt = msg.content
                break

        # Generate response
        content = self._generate_response(prompt)

        # Calculate mock token counts
        prompt_tokens = sum(len(m.content) // 4 for m in messages)
        completion_tokens = int(prompt_tokens * self._token_ratio)

        # Record the call
        self._call_history.append({
            "prompt": prompt,
            "response": content,
            "messages": [m.to_dict() for m in messages],
        })

        return LLMResponse(
            content=content,
            model=self.config.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason="stop",
            raw_response={"mock": True},
        )

    def _generate_response(self, prompt: str) -> str:
        """Generate response based on prompt.

        Args:
            prompt: User prompt

        Returns:
            Mock response
        """
        # Try custom responder first
        if self._responder:
            return self._responder(prompt)

        prompt_lower = prompt.lower()

        # Try custom patterns
        for pattern, response in self._custom_responses.items():
            if re.search(pattern, prompt_lower, re.IGNORECASE):
                return response

        # Try default patterns
        for pattern, response in self.DEFAULT_RESPONSES.items():
            if re.search(pattern, prompt_lower, re.IGNORECASE):
                return response

        # Default response
        return f"This is a mock response to: '{prompt[:50]}...'" if len(prompt) > 50 else f"This is a mock response to: '{prompt}'"

    def get_call_history(self) -> List[Dict[str, Any]]:
        """Get history of all calls made to this mock.

        Returns:
            List of call records
        """
        return self._call_history.copy()

    def clear_history(self) -> None:
        """Clear the call history."""
        self._call_history.clear()

    def assert_called_with(self, pattern: str) -> bool:
        """Check if the mock was called with a matching prompt.

        Args:
            pattern: Regex pattern to match

        Returns:
            True if a matching call was found
        """
        for call in self._call_history:
            if re.search(pattern, call["prompt"], re.IGNORECASE):
                return True
        return False

    @property
    def call_count(self) -> int:
        """Get the number of calls made."""
        return len(self._call_history)


class ScriptedMockLLM(MockLLM):
    """Mock LLM that returns responses from a script.

    Useful for testing multi-turn conversations or specific sequences.

    Example:
        >>> llm = ScriptedMockLLM([
        ...     "First response",
        ...     "Second response",
        ...     "Third response",
        ... ])
        >>> llm.generate("Q1")  # Returns "First response"
        >>> llm.generate("Q2")  # Returns "Second response"
    """

    def __init__(
        self,
        responses: List[str],
        loop: bool = False,
        **kwargs,
    ):
        """Initialize the scripted mock.

        Args:
            responses: List of responses to return in order
            loop: Whether to loop back to start after exhausting responses
            **kwargs: Passed to MockLLM
        """
        super().__init__(**kwargs)
        self._script = responses
        self._loop = loop
        self._index = 0

    def _generate_response(self, prompt: str) -> str:
        """Get the next scripted response."""
        if not self._script:
            return "No scripted responses available."

        if self._index >= len(self._script):
            if self._loop:
                self._index = 0
            else:
                return self._script[-1]  # Return last response

        response = self._script[self._index]
        self._index += 1
        return response

    def reset(self) -> None:
        """Reset the script to the beginning."""
        self._index = 0


def create_mock_llm(
    latency_ms: float = 100.0,
    responses: Optional[Dict[str, str]] = None,
) -> MockLLM:
    """Create a mock LLM with optional custom responses.

    Args:
        latency_ms: Simulated latency
        responses: Dict mapping patterns to responses

    Returns:
        Configured MockLLM instance
    """
    llm = MockLLM(latency_ms=latency_ms)
    if responses:
        for pattern, response in responses.items():
            llm.add_response(pattern, response)
    return llm
