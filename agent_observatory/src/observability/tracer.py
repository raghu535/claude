"""OpenTelemetry tracer configuration and management.

This module provides the core tracing infrastructure using OpenTelemetry.
It handles TracerProvider setup, span creation, and trace context management.

Key concepts:
- TracerProvider: The entry point for creating tracers
- Tracer: Creates spans for individual operations
- Span: Represents a single operation within a trace
- SpanProcessor: Processes spans (e.g., batching, exporting)
"""

from __future__ import annotations

from typing import Optional, Sequence
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider, Span
from opentelemetry.sdk.trace.export import (
    SpanProcessor,
    SpanExporter,
    BatchSpanProcessor,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.semconv.resource import ResourceAttributes
from opentelemetry.trace import Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

# Global tracer provider instance
_tracer_provider: Optional[TracerProvider] = None
_propagator = TraceContextTextMapPropagator()


def init_tracing(
    service_name: str = "agent-observatory",
    service_version: str = "0.1.0",
    exporters: Optional[Sequence[SpanExporter]] = None,
    use_batch_processor: bool = True,
) -> TracerProvider:
    """Initialize the OpenTelemetry tracing system.

    This sets up the global TracerProvider with the specified configuration.
    Must be called before any tracing operations.

    Args:
        service_name: Name of your service (appears in traces)
        service_version: Version of your service
        exporters: List of span exporters (console, Jaeger, etc.)
        use_batch_processor: If True, use BatchSpanProcessor for better performance
                           If False, use SimpleSpanProcessor (good for debugging)

    Returns:
        The configured TracerProvider

    Example:
        >>> from src.exporters.console import ConsoleSpanExporter
        >>> provider = init_tracing(
        ...     service_name="my-agent",
        ...     exporters=[ConsoleSpanExporter()]
        ... )
    """
    global _tracer_provider

    # Create resource with service metadata
    # Resources describe the entity producing telemetry
    resource = Resource.create({
        ResourceAttributes.SERVICE_NAME: service_name,
        ResourceAttributes.SERVICE_VERSION: service_version,
        "deployment.environment": "development",
    })

    # Create the TracerProvider
    _tracer_provider = TracerProvider(resource=resource)

    # Add span processors for each exporter
    if exporters:
        for exporter in exporters:
            if use_batch_processor:
                # BatchSpanProcessor: Batches spans before export (production)
                # - Better performance, less overhead
                # - Spans may be delayed slightly before export
                processor = BatchSpanProcessor(exporter)
            else:
                # SimpleSpanProcessor: Exports spans immediately (debugging)
                # - Higher overhead but immediate visibility
                # - Good for development and debugging
                processor = SimpleSpanProcessor(exporter)
            _tracer_provider.add_span_processor(processor)

    # Set as the global tracer provider
    trace.set_tracer_provider(_tracer_provider)

    return _tracer_provider


def get_tracer(name: str = "agent-observatory") -> trace.Tracer:
    """Get a tracer instance for creating spans.

    Args:
        name: Instrumentation name (typically your module/component name)

    Returns:
        A Tracer instance for creating spans

    Example:
        >>> tracer = get_tracer("my-agent")
        >>> with tracer.start_as_current_span("my-operation") as span:
        ...     span.set_attribute("user.id", "123")
        ...     # do work
    """
    return trace.get_tracer(name)


def shutdown_tracing() -> None:
    """Shutdown the tracing system gracefully.

    This flushes any pending spans and releases resources.
    Should be called when your application is shutting down.
    """
    global _tracer_provider
    if _tracer_provider:
        _tracer_provider.shutdown()
        _tracer_provider = None


@contextmanager
def create_span(
    name: str,
    attributes: Optional[dict] = None,
    kind: trace.SpanKind = trace.SpanKind.INTERNAL,
    tracer_name: str = "agent-observatory",
):
    """Context manager for creating a span with automatic error handling.

    This is a convenience wrapper around the tracer's start_as_current_span
    that adds automatic error recording and status setting.

    Args:
        name: Name of the span (describes the operation)
        attributes: Key-value pairs to attach to the span
        kind: The kind of span (INTERNAL, SERVER, CLIENT, PRODUCER, CONSUMER)
        tracer_name: Name of the tracer to use

    Yields:
        The active span

    Example:
        >>> with create_span("process-request", {"request.id": "abc123"}) as span:
        ...     result = do_processing()
        ...     span.set_attribute("result.size", len(result))
    """
    tracer = get_tracer(tracer_name)

    with tracer.start_as_current_span(name, kind=kind) as span:
        # Set initial attributes
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)

        try:
            yield span
            # Mark as successful if no exception
            span.set_status(Status(StatusCode.OK))
        except Exception as e:
            # Record the exception and mark as error
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR, str(e)))
            raise


def get_current_span() -> Optional[Span]:
    """Get the currently active span, if any.

    Returns:
        The current span, or None if no span is active
    """
    span = trace.get_current_span()
    if span.is_recording():
        return span
    return None


def inject_context(carrier: dict) -> dict:
    """Inject trace context into a carrier dict for propagation.

    Use this when you need to pass trace context to another service
    (e.g., HTTP headers, message queue metadata).

    Args:
        carrier: Dictionary to inject context into

    Returns:
        The carrier dict with trace context added

    Example:
        >>> headers = {}
        >>> inject_context(headers)
        >>> # headers now contains traceparent, tracestate
        >>> requests.get(url, headers=headers)
    """
    _propagator.inject(carrier)
    return carrier


def extract_context(carrier: dict):
    """Extract trace context from a carrier dict.

    Use this when receiving a request from another service
    to continue the trace.

    Args:
        carrier: Dictionary containing trace context

    Returns:
        Extracted context that can be used with trace.use_span()

    Example:
        >>> context = extract_context(request.headers)
        >>> with tracer.start_as_current_span("handle-request", context=context):
        ...     # This span will be a child of the caller's span
    """
    return _propagator.extract(carrier)
