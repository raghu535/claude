"""Structured logging with trace correlation.

This module provides structured logging that automatically correlates
log entries with OpenTelemetry traces. This enables powerful debugging
by connecting logs to the specific trace/span that produced them.

Key concepts:
- Structured Logging: Logs as structured data (JSON) rather than text
- Trace Correlation: Each log entry includes trace_id and span_id
- Context Propagation: Logs automatically pick up the current trace context
"""

from __future__ import annotations

import sys
import logging
from typing import Optional, Any, Dict
from datetime import datetime, timezone

import structlog
from opentelemetry import trace

# Configure structlog for structured output
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(indent=2),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)


class StructuredLogger:
    """Logger that automatically includes trace context in all log entries.

    This logger wraps structlog to provide trace-correlated logging.
    Every log entry automatically includes:
    - trace_id: The current trace ID
    - span_id: The current span ID
    - service.name: The service name

    Example:
        >>> logger = StructuredLogger("my-agent")
        >>> with tracer.start_as_current_span("my-operation"):
        ...     logger.info("Processing started", user_id="123")
        ...     # Log will include trace_id and span_id
    """

    def __init__(self, name: str, service_name: str = "agent-observatory"):
        """Initialize the logger.

        Args:
            name: Logger name (typically module name)
            service_name: Service name to include in logs
        """
        self.name = name
        self.service_name = service_name
        self._logger = structlog.get_logger(name)

    def _get_trace_context(self) -> Dict[str, str]:
        """Get the current trace context for log correlation."""
        span = trace.get_current_span()
        ctx = span.get_span_context()

        if ctx.is_valid:
            return {
                "trace_id": format(ctx.trace_id, "032x"),
                "span_id": format(ctx.span_id, "016x"),
                "trace_flags": ctx.trace_flags,
            }
        return {}

    def _log(
        self,
        level: str,
        message: str,
        **kwargs: Any,
    ) -> None:
        """Internal logging method that adds trace context."""
        # Build context with trace info
        context = {
            "service.name": self.service_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        context.update(self._get_trace_context())
        context.update(kwargs)

        # Get the appropriate log method
        log_method = getattr(self._logger, level)
        log_method(message, **context)

        # Also add as span event if we're in a span
        span = trace.get_current_span()
        if span.is_recording():
            span.add_event(
                name=f"log.{level}",
                attributes={"message": message, **{k: str(v) for k, v in kwargs.items()}},
            )

    def debug(self, message: str, **kwargs: Any) -> None:
        """Log a debug message."""
        self._log("debug", message, **kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        """Log an info message."""
        self._log("info", message, **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        """Log a warning message."""
        self._log("warning", message, **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        """Log an error message."""
        self._log("error", message, **kwargs)

    def exception(self, message: str, **kwargs: Any) -> None:
        """Log an exception with traceback."""
        self._log("exception", message, **kwargs)

    def bind(self, **kwargs: Any) -> "StructuredLogger":
        """Create a new logger with bound context.

        Bound context is automatically included in all subsequent logs.

        Example:
            >>> logger = StructuredLogger("my-agent")
            >>> request_logger = logger.bind(request_id="abc123")
            >>> request_logger.info("Processing")  # includes request_id
        """
        new_logger = StructuredLogger(self.name, self.service_name)
        new_logger._logger = self._logger.bind(**kwargs)
        return new_logger


def get_logger(name: str, service_name: str = "agent-observatory") -> StructuredLogger:
    """Get a structured logger with trace correlation.

    Args:
        name: Logger name (typically __name__)
        service_name: Service name for log entries

    Returns:
        StructuredLogger instance

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Hello", world=True)
    """
    return StructuredLogger(name, service_name)


def configure_stdlib_logging(level: int = logging.INFO) -> None:
    """Configure the standard library logging for structlog integration.

    Call this once at application startup to ensure stdlib loggers
    also produce structured output.

    Args:
        level: Minimum log level (default: INFO)
    """
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )
