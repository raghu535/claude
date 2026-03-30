"""Base agent class with built-in observability.

This module defines the abstract base class for all agents.
It provides automatic tracing, metrics, and logging for every
agent action and communication.

Key concepts:
- Each agent action creates a span
- Agent-to-agent communication maintains trace context
- All errors are recorded with full context
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, TypeVar, Generic

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from src.observability.tracer import get_tracer
from src.observability.metrics import get_agent_metrics
from src.observability.logger import get_logger
from src.observability.context import ObservabilityContext, create_context_for_agent
from src.llm.base import BaseLLM


@dataclass
class AgentResult:
    """Result from an agent's execution.

    Attributes:
        success: Whether the agent completed successfully
        output: The agent's output (type depends on agent)
        error: Error message if failed
        metadata: Additional metadata about the execution
    """
    success: bool
    output: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.success


@dataclass
class AgentConfig:
    """Configuration for an agent.

    Attributes:
        name: Agent name (used in traces and logs)
        description: Human-readable description
        max_retries: Maximum retry attempts
        timeout_seconds: Operation timeout
    """
    name: str
    description: str = ""
    max_retries: int = 3
    timeout_seconds: int = 60


T = TypeVar("T")


class BaseAgent(ABC, Generic[T]):
    """Abstract base class for all agents.

    Provides built-in observability for all agent operations:
    - Automatic span creation for run()
    - Metrics for success/failure rates and latency
    - Structured logging with trace correlation
    - Context propagation for multi-agent systems

    Subclasses must implement:
    - _execute(): The agent's core logic

    Example:
        >>> class MyAgent(BaseAgent[str]):
        ...     def _execute(self, input_data: str) -> AgentResult:
        ...         # Process input and return result
        ...         return AgentResult(success=True, output="processed")
        ...
        >>> agent = MyAgent(AgentConfig(name="my-agent"), llm)
        >>> result = agent.run("input data")
    """

    def __init__(
        self,
        config: AgentConfig,
        llm: Optional[BaseLLM] = None,
    ):
        """Initialize the agent.

        Args:
            config: Agent configuration
            llm: Optional LLM for the agent to use
        """
        self.config = config
        self.llm = llm

        self._tracer = get_tracer(f"agent.{config.name}")
        self._metrics = get_agent_metrics(f"agent.{config.name}")
        self._logger = get_logger(f"agent.{config.name}")

    @property
    def name(self) -> str:
        """Get the agent's name."""
        return self.config.name

    def run(
        self,
        input_data: T,
        context: Optional[ObservabilityContext] = None,
    ) -> AgentResult:
        """Run the agent with full observability.

        This is the main entry point for executing an agent.
        It wraps _execute() with tracing, metrics, and logging.

        Args:
            input_data: Input for the agent
            context: Optional observability context from calling agent

        Returns:
            AgentResult with output or error
        """
        # Activate context if provided (for multi-agent tracing)
        context_activation = None
        if context:
            context_activation = context.activate()
            context_activation.__enter__()

        try:
            return self._run_with_observability(input_data)
        finally:
            if context_activation:
                context_activation.__exit__(None, None, None)

    def _run_with_observability(self, input_data: T) -> AgentResult:
        """Run with full observability instrumentation."""
        with self._tracer.start_as_current_span(
            f"{self.name}.run",
            kind=SpanKind.INTERNAL,
        ) as span:
            # Set agent attributes
            span.set_attribute("agent.name", self.name)
            span.set_attribute("agent.type", self.__class__.__name__)

            self._logger.info(
                "Agent starting",
                agent=self.name,
            )

            start_time = time.perf_counter()
            attempt = 0
            last_error = None

            while attempt < self.config.max_retries:
                attempt += 1
                span.set_attribute("agent.attempt", attempt)

                try:
                    result = self._execute(input_data)

                    if result.success:
                        span.set_attribute("agent.success", True)
                        self._record_success(time.perf_counter() - start_time)

                        self._logger.info(
                            "Agent completed",
                            agent=self.name,
                            success=True,
                        )
                        return result
                    else:
                        last_error = result.error
                        self._logger.warning(
                            "Agent attempt failed",
                            agent=self.name,
                            attempt=attempt,
                            error=result.error,
                        )

                except Exception as e:
                    last_error = str(e)
                    span.record_exception(e)
                    self._logger.error(
                        "Agent error",
                        agent=self.name,
                        attempt=attempt,
                        error=str(e),
                    )

            # All retries exhausted
            span.set_attribute("agent.success", False)
            self._record_failure(time.perf_counter() - start_time)

            return AgentResult(
                success=False,
                output=None,
                error=f"Failed after {attempt} attempts: {last_error}",
            )

    def _record_success(self, duration_seconds: float) -> None:
        """Record successful execution metrics."""
        self._metrics.record_request({"agent": self.name, "success": True})
        self._metrics.record_latency(duration_seconds * 1000, {"agent": self.name})

    def _record_failure(self, duration_seconds: float) -> None:
        """Record failed execution metrics."""
        self._metrics.record_request({"agent": self.name, "success": False})
        self._metrics.record_error("agent_failure", {"agent": self.name})
        self._metrics.record_latency(duration_seconds * 1000, {"agent": self.name})

    @abstractmethod
    def _execute(self, input_data: T) -> AgentResult:
        """Execute the agent's core logic. Override in subclasses.

        Args:
            input_data: Input for the agent

        Returns:
            AgentResult with output or error
        """
        pass

    def create_context_for(self, target_agent: str) -> ObservabilityContext:
        """Create an observability context to pass to another agent.

        Use this when delegating work to another agent to maintain
        trace continuity.

        Args:
            target_agent: Name of the target agent

        Returns:
            ObservabilityContext to pass to the target
        """
        return create_context_for_agent(
            target_agent=target_agent,
            source_agent=self.name,
        )

    def call_agent(
        self,
        agent: "BaseAgent",
        input_data: Any,
    ) -> AgentResult:
        """Call another agent with proper context propagation.

        This creates a child span and passes observability context
        to the called agent.

        Args:
            agent: The agent to call
            input_data: Input for the agent

        Returns:
            AgentResult from the called agent
        """
        with self._tracer.start_as_current_span(
            f"call.{agent.name}",
            kind=SpanKind.INTERNAL,
        ) as span:
            span.set_attribute("target.agent", agent.name)
            span.set_attribute("source.agent", self.name)

            # Create context for the target agent
            ctx = self.create_context_for(agent.name)

            # Call the agent with context
            result = agent.run(input_data, context=ctx)

            span.set_attribute("call.success", result.success)
            return result

    def think(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Use the LLM to think/reason about something.

        Convenience method for LLM-based reasoning within an agent.

        Args:
            prompt: The thinking prompt
            system_prompt: Optional system prompt

        Returns:
            The LLM's response text

        Raises:
            ValueError: If no LLM is configured
        """
        if not self.llm:
            raise ValueError(f"Agent {self.name} has no LLM configured")

        with self._tracer.start_as_current_span("agent.think") as span:
            span.set_attribute("prompt_length", len(prompt))

            response = self.llm.generate(prompt, system_prompt=system_prompt)

            span.set_attribute("response_length", len(response.content))
            span.set_attribute("tokens_used", response.total_tokens)

            return response.content
