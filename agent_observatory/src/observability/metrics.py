"""OpenTelemetry metrics configuration and custom metric definitions.

This module provides the metrics infrastructure using OpenTelemetry.
It handles MeterProvider setup and defines common metrics for AI agents.

Key concepts:
- MeterProvider: The entry point for creating meters
- Meter: Creates metric instruments
- Counter: Monotonically increasing value (e.g., request count)
- Histogram: Distribution of values (e.g., latency)
- Gauge: Current value that can go up/down (e.g., active connections)
"""

from __future__ import annotations

from typing import Optional, Sequence, Dict, Any
from dataclasses import dataclass, field

from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    MetricExporter,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.semconv.resource import ResourceAttributes

# Global meter provider instance
_meter_provider: Optional[MeterProvider] = None


@dataclass
class AgentMetrics:
    """Collection of metrics for an AI agent.

    This provides pre-defined metrics commonly needed for agent observability.
    Each metric is lazily created on first access.
    """
    meter: metrics.Meter
    _counters: Dict[str, metrics.Counter] = field(default_factory=dict)
    _histograms: Dict[str, metrics.Histogram] = field(default_factory=dict)
    _gauges: Dict[str, metrics.ObservableGauge] = field(default_factory=dict)

    # Request/Response metrics
    @property
    def request_counter(self) -> metrics.Counter:
        """Count of total requests processed."""
        if "requests" not in self._counters:
            self._counters["requests"] = self.meter.create_counter(
                name="agent.requests",
                description="Total number of requests processed",
                unit="1",
            )
        return self._counters["requests"]

    @property
    def error_counter(self) -> metrics.Counter:
        """Count of errors encountered."""
        if "errors" not in self._counters:
            self._counters["errors"] = self.meter.create_counter(
                name="agent.errors",
                description="Total number of errors encountered",
                unit="1",
            )
        return self._counters["errors"]

    @property
    def latency_histogram(self) -> metrics.Histogram:
        """Distribution of request latencies."""
        if "latency" not in self._histograms:
            self._histograms["latency"] = self.meter.create_histogram(
                name="agent.latency",
                description="Request latency distribution",
                unit="ms",
            )
        return self._histograms["latency"]

    # LLM-specific metrics
    @property
    def llm_call_counter(self) -> metrics.Counter:
        """Count of LLM API calls."""
        if "llm_calls" not in self._counters:
            self._counters["llm_calls"] = self.meter.create_counter(
                name="agent.llm.calls",
                description="Total number of LLM API calls",
                unit="1",
            )
        return self._counters["llm_calls"]

    @property
    def llm_latency_histogram(self) -> metrics.Histogram:
        """Distribution of LLM call latencies."""
        if "llm_latency" not in self._histograms:
            self._histograms["llm_latency"] = self.meter.create_histogram(
                name="agent.llm.latency",
                description="LLM API call latency distribution",
                unit="ms",
            )
        return self._histograms["llm_latency"]

    @property
    def token_counter(self) -> metrics.Counter:
        """Count of tokens consumed."""
        if "tokens" not in self._counters:
            self._counters["tokens"] = self.meter.create_counter(
                name="agent.llm.tokens",
                description="Total tokens consumed (prompt + completion)",
                unit="1",
            )
        return self._counters["tokens"]

    @property
    def prompt_token_counter(self) -> metrics.Counter:
        """Count of prompt tokens."""
        if "prompt_tokens" not in self._counters:
            self._counters["prompt_tokens"] = self.meter.create_counter(
                name="agent.llm.tokens.prompt",
                description="Total prompt tokens consumed",
                unit="1",
            )
        return self._counters["prompt_tokens"]

    @property
    def completion_token_counter(self) -> metrics.Counter:
        """Count of completion tokens."""
        if "completion_tokens" not in self._counters:
            self._counters["completion_tokens"] = self.meter.create_counter(
                name="agent.llm.tokens.completion",
                description="Total completion tokens generated",
                unit="1",
            )
        return self._counters["completion_tokens"]

    # Tool-specific metrics
    @property
    def tool_call_counter(self) -> metrics.Counter:
        """Count of tool invocations."""
        if "tool_calls" not in self._counters:
            self._counters["tool_calls"] = self.meter.create_counter(
                name="agent.tool.calls",
                description="Total number of tool invocations",
                unit="1",
            )
        return self._counters["tool_calls"]

    @property
    def tool_latency_histogram(self) -> metrics.Histogram:
        """Distribution of tool call latencies."""
        if "tool_latency" not in self._histograms:
            self._histograms["tool_latency"] = self.meter.create_histogram(
                name="agent.tool.latency",
                description="Tool invocation latency distribution",
                unit="ms",
            )
        return self._histograms["tool_latency"]

    # Convenience methods for recording
    def record_request(self, attributes: Optional[Dict[str, Any]] = None) -> None:
        """Record a request with optional attributes."""
        self.request_counter.add(1, attributes or {})

    def record_error(self, error_type: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        """Record an error with type and optional attributes."""
        attrs = {"error.type": error_type}
        if attributes:
            attrs.update(attributes)
        self.error_counter.add(1, attrs)

    def record_latency(self, latency_ms: float, attributes: Optional[Dict[str, Any]] = None) -> None:
        """Record latency in milliseconds."""
        self.latency_histogram.record(latency_ms, attributes or {})

    def record_llm_call(
        self,
        model: str,
        latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        success: bool = True,
    ) -> None:
        """Record an LLM API call with all relevant metrics."""
        attrs = {"model": model, "success": success}

        self.llm_call_counter.add(1, attrs)
        self.llm_latency_histogram.record(latency_ms, attrs)

        if prompt_tokens > 0:
            self.prompt_token_counter.add(prompt_tokens, attrs)
            self.token_counter.add(prompt_tokens, attrs)

        if completion_tokens > 0:
            self.completion_token_counter.add(completion_tokens, attrs)
            self.token_counter.add(completion_tokens, attrs)

    def record_tool_call(
        self,
        tool_name: str,
        latency_ms: float,
        success: bool = True,
    ) -> None:
        """Record a tool invocation."""
        attrs = {"tool.name": tool_name, "success": success}
        self.tool_call_counter.add(1, attrs)
        self.tool_latency_histogram.record(latency_ms, attrs)


def init_metrics(
    service_name: str = "agent-observatory",
    service_version: str = "0.1.0",
    exporters: Optional[Sequence[MetricExporter]] = None,
    export_interval_ms: int = 10000,
) -> MeterProvider:
    """Initialize the OpenTelemetry metrics system.

    Args:
        service_name: Name of your service
        service_version: Version of your service
        exporters: List of metric exporters
        export_interval_ms: How often to export metrics (in milliseconds)

    Returns:
        The configured MeterProvider
    """
    global _meter_provider

    resource = Resource.create({
        ResourceAttributes.SERVICE_NAME: service_name,
        ResourceAttributes.SERVICE_VERSION: service_version,
    })

    readers = []
    if exporters:
        for exporter in exporters:
            reader = PeriodicExportingMetricReader(
                exporter,
                export_interval_millis=export_interval_ms,
            )
            readers.append(reader)

    _meter_provider = MeterProvider(resource=resource, metric_readers=readers)
    metrics.set_meter_provider(_meter_provider)

    return _meter_provider


def get_meter(name: str = "agent-observatory") -> metrics.Meter:
    """Get a meter instance for creating metrics.

    Args:
        name: Instrumentation name

    Returns:
        A Meter instance
    """
    return metrics.get_meter(name)


def get_agent_metrics(name: str = "agent-observatory") -> AgentMetrics:
    """Get a pre-configured AgentMetrics instance.

    This provides easy access to common agent metrics.

    Args:
        name: Instrumentation name

    Returns:
        AgentMetrics instance with pre-defined metrics
    """
    meter = get_meter(name)
    return AgentMetrics(meter=meter)


def shutdown_metrics() -> None:
    """Shutdown the metrics system gracefully."""
    global _meter_provider
    if _meter_provider:
        _meter_provider.shutdown()
        _meter_provider = None
