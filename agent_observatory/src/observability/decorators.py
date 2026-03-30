"""Decorators for easy tracing and metrics collection.

This module provides decorators that make it simple to add observability
to any function. Just decorate your functions and get automatic:
- Span creation with timing
- Error recording
- Metrics collection
- Log correlation

These decorators are the easiest way to instrument your agent code.
"""

from __future__ import annotations

import time
import asyncio
import functools
from typing import Optional, Callable, Any, Dict, TypeVar, ParamSpec

from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from .tracer import get_tracer
from .metrics import get_agent_metrics

P = ParamSpec("P")
T = TypeVar("T")


def trace(
    name: Optional[str] = None,
    kind: SpanKind = SpanKind.INTERNAL,
    attributes: Optional[Dict[str, Any]] = None,
    record_args: bool = False,
    record_result: bool = False,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Decorator to automatically create a span for a function.

    This is the primary decorator for adding tracing to your functions.
    It creates a span that tracks the function's execution, including
    timing and any errors.

    Args:
        name: Span name (defaults to function name)
        kind: Span kind (INTERNAL, CLIENT, SERVER, etc.)
        attributes: Static attributes to add to the span
        record_args: If True, record function arguments as span attributes
        record_result: If True, record function result as span attribute

    Returns:
        Decorated function

    Example:
        >>> @trace(name="process-data", attributes={"component": "processor"})
        ... def process_data(data: str) -> str:
        ...     return data.upper()

        >>> @trace(record_args=True, record_result=True)
        ... async def fetch_data(url: str) -> dict:
        ...     # Each call creates a span with url as attribute
        ...     return {"data": "..."}
    """
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        span_name = name or func.__name__
        tracer = get_tracer()

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            with tracer.start_as_current_span(span_name, kind=kind) as span:
                # Add static attributes
                if attributes:
                    for key, value in attributes.items():
                        span.set_attribute(key, value)

                # Record arguments if requested
                if record_args:
                    _record_arguments(span, func, args, kwargs)

                try:
                    result = func(*args, **kwargs)

                    # Record result if requested
                    if record_result and result is not None:
                        _record_result(span, result)

                    span.set_status(Status(StatusCode.OK))
                    return result

                except Exception as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    raise

        @functools.wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            with tracer.start_as_current_span(span_name, kind=kind) as span:
                # Add static attributes
                if attributes:
                    for key, value in attributes.items():
                        span.set_attribute(key, value)

                # Record arguments if requested
                if record_args:
                    _record_arguments(span, func, args, kwargs)

                try:
                    result = await func(*args, **kwargs)

                    # Record result if requested
                    if record_result and result is not None:
                        _record_result(span, result)

                    span.set_status(Status(StatusCode.OK))
                    return result

                except Exception as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    raise

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def measure(
    name: Optional[str] = None,
    record_latency: bool = True,
    count_calls: bool = True,
    count_errors: bool = True,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Decorator to automatically collect metrics for a function.

    This decorator adds metrics collection without creating a new span.
    Use it when you want metrics but the function is already inside a span,
    or when you don't need trace-level detail.

    Args:
        name: Metric name prefix (defaults to function name)
        record_latency: If True, record function latency
        count_calls: If True, increment call counter
        count_errors: If True, increment error counter on exceptions

    Returns:
        Decorated function

    Example:
        >>> @measure(name="database-query")
        ... def query_database(sql: str) -> list:
        ...     # Metrics recorded: database-query.calls, database-query.latency
        ...     return db.execute(sql)
    """
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        metric_name = name or func.__name__
        agent_metrics = get_agent_metrics()

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            start_time = time.perf_counter()
            success = True

            try:
                return func(*args, **kwargs)
            except Exception:
                success = False
                raise
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                attrs = {"function": metric_name}

                if count_calls:
                    agent_metrics.request_counter.add(1, {**attrs, "success": success})

                if record_latency:
                    agent_metrics.latency_histogram.record(elapsed_ms, attrs)

                if count_errors and not success:
                    agent_metrics.error_counter.add(1, attrs)

        @functools.wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            start_time = time.perf_counter()
            success = True

            try:
                return await func(*args, **kwargs)
            except Exception:
                success = False
                raise
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                attrs = {"function": metric_name}

                if count_calls:
                    agent_metrics.request_counter.add(1, {**attrs, "success": success})

                if record_latency:
                    agent_metrics.latency_histogram.record(elapsed_ms, attrs)

                if count_errors and not success:
                    agent_metrics.error_counter.add(1, attrs)

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def trace_and_measure(
    name: Optional[str] = None,
    kind: SpanKind = SpanKind.INTERNAL,
    attributes: Optional[Dict[str, Any]] = None,
    record_args: bool = False,
    record_result: bool = False,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Combined decorator for both tracing and metrics.

    This is a convenience decorator that applies both @trace and @measure.
    Use this for the most comprehensive observability coverage.

    Example:
        >>> @trace_and_measure(name="critical-operation")
        ... def critical_operation(data: str) -> str:
        ...     # Gets both a span AND metrics automatically
        ...     return process(data)
    """
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        # Apply both decorators
        traced = trace(
            name=name,
            kind=kind,
            attributes=attributes,
            record_args=record_args,
            record_result=record_result,
        )(func)
        measured = measure(name=name)(traced)
        return measured

    return decorator


def _record_arguments(span: trace.Span, func: Callable, args: tuple, kwargs: dict) -> None:
    """Record function arguments as span attributes."""
    import inspect

    sig = inspect.signature(func)
    params = list(sig.parameters.keys())

    # Record positional args
    for i, (param, value) in enumerate(zip(params, args)):
        if param != "self":
            _set_safe_attribute(span, f"arg.{param}", value)

    # Record keyword args
    for key, value in kwargs.items():
        _set_safe_attribute(span, f"arg.{key}", value)


def _record_result(span: trace.Span, result: Any) -> None:
    """Record function result as span attribute."""
    _set_safe_attribute(span, "result", result)


def _set_safe_attribute(span: trace.Span, key: str, value: Any) -> None:
    """Set a span attribute, handling non-primitive types safely."""
    if isinstance(value, (str, int, float, bool)):
        span.set_attribute(key, value)
    elif isinstance(value, (list, tuple)):
        # Convert to string if it's a simple list
        if all(isinstance(x, (str, int, float, bool)) for x in value):
            span.set_attribute(key, list(value))
        else:
            span.set_attribute(key, str(value)[:1000])  # Truncate long values
    elif value is None:
        span.set_attribute(key, "null")
    else:
        # For complex objects, use string representation
        span.set_attribute(key, str(value)[:1000])  # Truncate long values
