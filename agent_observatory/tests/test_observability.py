"""Tests for the observability module."""

import pytest
from unittest.mock import MagicMock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.observability.tracer import init_tracing, get_tracer, shutdown_tracing, create_span
from src.observability.metrics import init_metrics, get_meter, get_agent_metrics
from src.observability.logger import get_logger, StructuredLogger
from src.observability.decorators import trace, measure, trace_and_measure
from src.observability.context import ObservabilityContext, create_context_for_agent


class TestTracing:
    """Tests for the tracing module."""

    def setup_method(self):
        """Set up test fixtures."""
        # Use a mock exporter for testing
        self.spans = []

        class MockExporter:
            def __init__(self, span_list):
                self.spans = span_list

            def export(self, spans):
                self.spans.extend(spans)
                from opentelemetry.sdk.trace.export import SpanExportResult
                return SpanExportResult.SUCCESS

            def shutdown(self):
                pass

            def force_flush(self, timeout=None):
                return True

    self.exporter = MockExporter(self.spans)

    def teardown_method(self):
        """Clean up after tests."""
        shutdown_tracing()

    def test_init_tracing(self):
        """Test that tracing can be initialized."""
        provider = init_tracing(
            service_name="test-service",
            use_batch_processor=False,
        )
        assert provider is not None

    def test_get_tracer(self):
        """Test that we can get a tracer."""
        init_tracing(service_name="test")
        tracer = get_tracer("test-tracer")
        assert tracer is not None

    def test_create_span_context_manager(self):
        """Test the create_span context manager."""
        init_tracing(service_name="test")

        with create_span("test-span", {"key": "value"}) as span:
            assert span is not None
            span.set_attribute("custom", "attr")

    def test_create_span_with_error(self):
        """Test that errors are recorded in spans."""
        init_tracing(service_name="test")

        with pytest.raises(ValueError):
            with create_span("error-span") as span:
                raise ValueError("Test error")


class TestMetrics:
    """Tests for the metrics module."""

    def test_get_meter(self):
        """Test that we can get a meter."""
        meter = get_meter("test-meter")
        assert meter is not None

    def test_agent_metrics(self):
        """Test the AgentMetrics class."""
        metrics = get_agent_metrics("test-agent")

        # Test that we can record various metrics
        metrics.record_request({"endpoint": "/test"})
        metrics.record_error("test_error")
        metrics.record_latency(100.0)
        metrics.record_llm_call(
            model="test-model",
            latency_ms=500.0,
            prompt_tokens=100,
            completion_tokens=50,
        )
        metrics.record_tool_call(
            tool_name="test-tool",
            latency_ms=50.0,
        )

        # No assertions needed - we're just verifying no errors occur


class TestLogger:
    """Tests for the logger module."""

    def test_get_logger(self):
        """Test that we can get a logger."""
        logger = get_logger("test")
        assert logger is not None
        assert isinstance(logger, StructuredLogger)

    def test_logger_methods(self):
        """Test all logger methods."""
        logger = get_logger("test")

        # These should not raise
        logger.debug("Debug message", key="value")
        logger.info("Info message", key="value")
        logger.warning("Warning message", key="value")
        logger.error("Error message", key="value")

    def test_logger_bind(self):
        """Test logger binding."""
        logger = get_logger("test")
        bound = logger.bind(request_id="123")

        assert bound is not None
        bound.info("Bound message")


class TestDecorators:
    """Tests for the decorator module."""

    def setup_method(self):
        """Set up tracing for decorator tests."""
        init_tracing(service_name="test", use_batch_processor=False)

    def teardown_method(self):
        """Clean up."""
        shutdown_tracing()

    def test_trace_decorator(self):
        """Test the @trace decorator."""
        @trace(name="test-func")
        def my_function(x: int) -> int:
            return x * 2

        result = my_function(5)
        assert result == 10

    def test_trace_decorator_with_args(self):
        """Test @trace with argument recording."""
        @trace(record_args=True, record_result=True)
        def my_function(x: int, y: str) -> str:
            return f"{y}: {x}"

        result = my_function(42, "answer")
        assert result == "answer: 42"

    def test_measure_decorator(self):
        """Test the @measure decorator."""
        @measure(name="measured-func")
        def my_function() -> int:
            return 42

        result = my_function()
        assert result == 42

    def test_trace_and_measure_decorator(self):
        """Test the combined decorator."""
        @trace_and_measure(name="combined-func")
        def my_function(x: int) -> int:
            return x + 1

        result = my_function(10)
        assert result == 11

    def test_async_trace_decorator(self):
        """Test @trace with async functions."""
        @trace(name="async-func")
        async def my_async_function(x: int) -> int:
            return x * 2

        import asyncio
        result = asyncio.run(my_async_function(5))
        assert result == 10


class TestContext:
    """Tests for the context module."""

    def setup_method(self):
        """Set up tracing for context tests."""
        init_tracing(service_name="test", use_batch_processor=False)

    def teardown_method(self):
        """Clean up."""
        shutdown_tracing()

    def test_create_context(self):
        """Test creating an observability context."""
        ctx = ObservabilityContext.create(session_id="123", user_id="456")

        assert ctx is not None
        assert ctx.get_baggage("session_id") == "123"
        assert ctx.get_baggage("user_id") == "456"

    def test_context_activation(self):
        """Test activating a context."""
        ctx = ObservabilityContext.create(key="value")

        with ctx.activate() as active_ctx:
            assert active_ctx is ctx

    def test_create_context_for_agent(self):
        """Test creating context for agent communication."""
        ctx = create_context_for_agent(
            target_agent="agent-b",
            source_agent="agent-a",
            request_id="req-123",
        )

        assert ctx.metadata["source_agent"] == "agent-a"
        assert ctx.metadata["target_agent"] == "agent-b"
        assert ctx.get_baggage("request_id") == "req-123"

    def test_context_serialization(self):
        """Test context to/from dict."""
        original = ObservabilityContext.create(key="value")
        original.metadata["custom"] = "data"

        data = original.to_dict()
        restored = ObservabilityContext.from_dict(data)

        assert restored.baggage_items == original.baggage_items
        assert restored.metadata == original.metadata
