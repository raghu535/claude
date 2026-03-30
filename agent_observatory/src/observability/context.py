"""Trace context propagation for multi-agent systems.

This module provides utilities for propagating trace context between
agents in a multi-agent system. It enables distributed tracing across
agent boundaries, ensuring all agent actions are linked in a single trace.

Key concepts:
- Context Propagation: Passing trace context between agents
- Baggage: Key-value pairs that travel with the trace (e.g., user_id)
- Links: Connecting causally-related spans from different traces
"""

from __future__ import annotations

from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from contextvars import ContextVar

from opentelemetry import trace, baggage
from opentelemetry.context import Context, attach, detach, get_current
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.baggage.propagation import W3CBaggagePropagator


# Context variable for observability context
_observability_context: ContextVar[Optional["ObservabilityContext"]] = ContextVar(
    "observability_context",
    default=None
)

# Propagators for distributed tracing
_trace_propagator = TraceContextTextMapPropagator()
_baggage_propagator = W3CBaggagePropagator()


@dataclass
class ObservabilityContext:
    """Context object for passing observability data between agents.

    This context carries:
    - Trace context (for distributed tracing)
    - Baggage (custom key-value pairs)
    - Metadata specific to the agent interaction

    Use this when one agent calls another to maintain trace continuity.

    Example:
        >>> # Agent A creates context for Agent B
        >>> ctx = ObservabilityContext.create(
        ...     session_id="sess-123",
        ...     user_id="user-456"
        ... )
        >>>
        >>> # Agent B receives and activates context
        >>> with ctx.activate():
        ...     # All operations here are part of the same trace
        ...     agent_b.process(request)
    """

    # Serialized trace context headers
    trace_headers: Dict[str, str] = field(default_factory=dict)

    # Baggage items (custom context that travels with the trace)
    baggage_items: Dict[str, str] = field(default_factory=dict)

    # Custom metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        include_trace: bool = True,
        **baggage_kwargs: str,
    ) -> "ObservabilityContext":
        """Create a new context capturing the current trace state.

        Args:
            include_trace: If True, include the current trace context
            **baggage_kwargs: Key-value pairs to add as baggage

        Returns:
            ObservabilityContext that can be passed to another agent
        """
        ctx = cls()

        # Capture trace context
        if include_trace:
            carrier: Dict[str, str] = {}
            _trace_propagator.inject(carrier)
            ctx.trace_headers = carrier

        # Add baggage items
        for key, value in baggage_kwargs.items():
            ctx.baggage_items[key] = str(value)
            # Also set in current baggage
            baggage.set_baggage(key, str(value))

        return ctx

    def activate(self) -> "_ContextActivation":
        """Activate this context, making it the current context.

        Returns a context manager that restores the previous context on exit.

        Example:
            >>> with ctx.activate():
            ...     # This code runs with the propagated trace context
            ...     do_work()
        """
        return _ContextActivation(self)

    def get_trace_id(self) -> Optional[str]:
        """Get the trace ID from this context, if present."""
        traceparent = self.trace_headers.get("traceparent", "")
        if traceparent:
            parts = traceparent.split("-")
            if len(parts) >= 2:
                return parts[1]
        return None

    def get_baggage(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Get a baggage item by key."""
        return self.baggage_items.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize context to a dictionary for transport."""
        return {
            "trace_headers": self.trace_headers,
            "baggage_items": self.baggage_items,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObservabilityContext":
        """Deserialize context from a dictionary."""
        return cls(
            trace_headers=data.get("trace_headers", {}),
            baggage_items=data.get("baggage_items", {}),
            metadata=data.get("metadata", {}),
        )


class _ContextActivation:
    """Context manager for activating an ObservabilityContext."""

    def __init__(self, obs_ctx: ObservabilityContext):
        self.obs_ctx = obs_ctx
        self._token: Optional[object] = None
        self._prev_obs_ctx: Optional[ObservabilityContext] = None

    def __enter__(self) -> ObservabilityContext:
        # Save previous observability context
        self._prev_obs_ctx = _observability_context.get()

        # Extract trace context from headers
        ctx = _trace_propagator.extract(self.obs_ctx.trace_headers)

        # Apply baggage items
        for key, value in self.obs_ctx.baggage_items.items():
            ctx = baggage.set_baggage(key, value, ctx)

        # Attach the context
        self._token = attach(ctx)

        # Set as current observability context
        _observability_context.set(self.obs_ctx)

        return self.obs_ctx

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Detach the context
        if self._token is not None:
            detach(self._token)

        # Restore previous observability context
        _observability_context.set(self._prev_obs_ctx)

        return False


def get_current_context() -> Optional[ObservabilityContext]:
    """Get the current observability context, if any.

    Returns:
        The active ObservabilityContext, or None if not set
    """
    return _observability_context.get()


def create_context_for_agent(
    target_agent: str,
    source_agent: str = "unknown",
    **baggage: str,
) -> ObservabilityContext:
    """Create a context for passing to another agent.

    This is a convenience function that creates an ObservabilityContext
    with metadata about the source and target agents.

    Args:
        target_agent: Name/ID of the target agent
        source_agent: Name/ID of the source agent
        **baggage: Additional baggage items

    Returns:
        ObservabilityContext ready for the target agent
    """
    ctx = ObservabilityContext.create(**baggage)
    ctx.metadata["source_agent"] = source_agent
    ctx.metadata["target_agent"] = target_agent
    return ctx


def link_to_parent_span() -> Optional[trace.Link]:
    """Create a link to the current span for use in a new trace.

    Use this when you need to start a new trace but want to
    reference the current span as a causal predecessor.

    Returns:
        A Link to the current span, or None if no span is active
    """
    span = trace.get_current_span()
    ctx = span.get_span_context()

    if ctx.is_valid:
        return trace.Link(ctx)
    return None
