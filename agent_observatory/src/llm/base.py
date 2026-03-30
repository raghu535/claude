"""Base LLM interface with built-in observability.

This module defines the abstract interface for LLM clients.
All implementations automatically get tracing and metrics.

Key concepts:
- Every LLM call creates a span with model info
- Token usage is tracked as metrics
- Errors are recorded with full context
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, AsyncIterator

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from src.observability.tracer import get_tracer
from src.observability.metrics import get_agent_metrics
from src.observability.logger import get_logger


@dataclass
class Message:
    """A message in a conversation.

    Attributes:
        role: The role of the message sender (system, user, assistant)
        content: The message content
    """
    role: str  # "system", "user", "assistant"
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMResponse:
    """Response from an LLM call.

    Attributes:
        content: The generated text
        model: The model that generated the response
        prompt_tokens: Number of tokens in the prompt
        completion_tokens: Number of tokens in the completion
        total_tokens: Total tokens used
        finish_reason: Why generation stopped (stop, length, etc.)
        raw_response: The raw response from the API (for debugging)
    """
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: Optional[str] = None
    raw_response: Optional[Dict[str, Any]] = None

    @property
    def tokens(self) -> int:
        """Alias for total_tokens."""
        return self.total_tokens


@dataclass
class LLMConfig:
    """Configuration for an LLM client.

    Attributes:
        model: Model name/ID to use
        temperature: Sampling temperature (0.0-2.0)
        max_tokens: Maximum tokens to generate
        top_p: Nucleus sampling probability
        timeout: Request timeout in seconds
        base_url: API base URL (for custom endpoints)
        api_key: API key (if required)
    """
    model: str = "llama3.2"
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: float = 1.0
    timeout: int = 60
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    extra_options: Dict[str, Any] = field(default_factory=dict)


class BaseLLM(ABC):
    """Abstract base class for LLM clients with built-in observability.

    All LLM implementations should inherit from this class to get
    automatic tracing, metrics, and logging for every call.

    The observability is implemented in the base class, so subclasses
    only need to implement the actual API call logic.

    Example:
        >>> class MyLLM(BaseLLM):
        ...     def _call_api(self, messages, **kwargs):
        ...         # Make the actual API call
        ...         return LLMResponse(content="...", model="my-model")
        ...
        >>> llm = MyLLM(LLMConfig(model="my-model"))
        >>> response = llm.generate("Hello!")
        >>> # Automatically creates a span, records metrics, and logs
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        """Initialize the LLM client.

        Args:
            config: LLM configuration
        """
        self.config = config or LLMConfig()
        self._tracer = get_tracer("llm")
        self._metrics = get_agent_metrics("llm")
        self._logger = get_logger("llm")

    @property
    def model(self) -> str:
        """Get the configured model name."""
        return self.config.model

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response from the LLM.

        This is the main entry point for LLM generation. It wraps
        the implementation in observability instrumentation.

        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with the generated content

        Raises:
            Exception: If the LLM call fails
        """
        messages = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=prompt))

        return self.chat(messages, **kwargs)

    def chat(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """Generate a response from a chat conversation.

        Args:
            messages: List of messages in the conversation
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with the generated content
        """
        # Merge kwargs with config
        params = {
            "temperature": kwargs.get("temperature", self.config.temperature),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "top_p": kwargs.get("top_p", self.config.top_p),
        }
        params.update(kwargs)

        # Create a span for this LLM call
        with self._tracer.start_as_current_span(
            "llm.generate",
            kind=SpanKind.CLIENT,
        ) as span:
            # Set span attributes
            span.set_attribute("llm.model", self.model)
            span.set_attribute("llm.temperature", params["temperature"])
            span.set_attribute("llm.max_tokens", params["max_tokens"])
            span.set_attribute("llm.message_count", len(messages))

            # Log the request
            self._logger.debug(
                "LLM request",
                model=self.model,
                message_count=len(messages),
            )

            start_time = time.perf_counter()
            success = True

            try:
                # Call the implementation
                response = self._call_api(messages, **params)

                # Record response attributes
                span.set_attribute("llm.prompt_tokens", response.prompt_tokens)
                span.set_attribute("llm.completion_tokens", response.completion_tokens)
                span.set_attribute("llm.total_tokens", response.total_tokens)
                span.set_attribute("llm.finish_reason", response.finish_reason or "unknown")

                return response

            except Exception as e:
                success = False
                span.record_exception(e)
                self._logger.error(
                    "LLM call failed",
                    model=self.model,
                    error=str(e),
                )
                raise

            finally:
                # Record metrics
                elapsed_ms = (time.perf_counter() - start_time) * 1000

                self._metrics.record_llm_call(
                    model=self.model,
                    latency_ms=elapsed_ms,
                    prompt_tokens=response.prompt_tokens if success else 0,
                    completion_tokens=response.completion_tokens if success else 0,
                    success=success,
                )

                if success:
                    self._logger.info(
                        "LLM response",
                        model=self.model,
                        latency_ms=round(elapsed_ms, 2),
                        tokens=response.total_tokens,
                    )

    @abstractmethod
    def _call_api(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """Make the actual API call. Override in subclasses.

        Args:
            messages: List of messages to send
            **kwargs: Generation parameters

        Returns:
            LLMResponse from the API
        """
        pass

    async def agenerate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """Async version of generate.

        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt
            **kwargs: Additional generation parameters

        Returns:
            LLMResponse with the generated content
        """
        messages = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=prompt))

        return await self.achat(messages, **kwargs)

    async def achat(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """Async version of chat.

        Default implementation calls the sync version.
        Override in subclasses for true async support.
        """
        # Default: run sync version
        # Subclasses should override for true async
        return self.chat(messages, **kwargs)

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream a response from the LLM.

        Override in subclasses for streaming support.
        """
        raise NotImplementedError("Streaming not supported by this LLM")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text.

        Override in subclasses for accurate token counting.
        Default uses a rough approximation (4 chars per token).
        """
        return len(text) // 4
