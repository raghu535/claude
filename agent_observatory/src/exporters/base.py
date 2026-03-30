"""Base exporter interface and configuration.

This module defines the abstract interface that all exporters must implement.
The plugin architecture allows adding new exporters without modifying core code.

Key concepts:
- SpanExporter: OpenTelemetry interface for exporting trace spans
- MetricExporter: OpenTelemetry interface for exporting metrics
- ExporterConfig: Configuration for exporter behavior
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Type
from enum import Enum

from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.metrics.export import MetricExporter, MetricExportResult


class ExporterType(Enum):
    """Types of data an exporter can handle."""
    TRACES = "traces"
    METRICS = "metrics"
    LOGS = "logs"
    ALL = "all"


@dataclass
class ExporterConfig:
    """Configuration for an exporter.

    This provides a common configuration interface for all exporters.
    Specific exporters may extend this with additional options.

    Attributes:
        name: Unique name for this exporter instance
        enabled: Whether the exporter is active
        exporter_type: What type of data to export
        batch_size: Number of items to batch before export
        timeout_ms: Export timeout in milliseconds
        options: Exporter-specific options
    """
    name: str
    enabled: bool = True
    exporter_type: ExporterType = ExporterType.ALL
    batch_size: int = 100
    timeout_ms: int = 30000
    options: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExporterConfig":
        """Create config from a dictionary (e.g., from YAML)."""
        exporter_type = data.get("exporter_type", "all")
        if isinstance(exporter_type, str):
            exporter_type = ExporterType(exporter_type)

        return cls(
            name=data["name"],
            enabled=data.get("enabled", True),
            exporter_type=exporter_type,
            batch_size=data.get("batch_size", 100),
            timeout_ms=data.get("timeout_ms", 30000),
            options=data.get("options", {}),
        )


class BaseExporter(ABC):
    """Abstract base class for all exporters.

    This defines the interface that exporters must implement.
    It provides both OpenTelemetry compatibility and a simpler
    custom interface for the agent observatory.

    Subclasses must implement:
    - export_spans(): Export trace spans
    - export_metrics(): Export metrics data
    - shutdown(): Clean up resources
    """

    def __init__(self, config: Optional[ExporterConfig] = None):
        """Initialize the exporter.

        Args:
            config: Exporter configuration
        """
        self.config = config or ExporterConfig(name=self.__class__.__name__)

    @property
    def name(self) -> str:
        """Get the exporter name."""
        return self.config.name

    @property
    def enabled(self) -> bool:
        """Check if the exporter is enabled."""
        return self.config.enabled

    @abstractmethod
    def export_spans(self, spans: List[Any]) -> bool:
        """Export a batch of spans.

        Args:
            spans: List of ReadableSpan objects

        Returns:
            True if export succeeded, False otherwise
        """
        pass

    @abstractmethod
    def export_metrics(self, metrics: List[Any]) -> bool:
        """Export a batch of metrics.

        Args:
            metrics: List of metric data points

        Returns:
            True if export succeeded, False otherwise
        """
        pass

    @abstractmethod
    def shutdown(self) -> None:
        """Shutdown the exporter and release resources."""
        pass

    def force_flush(self, timeout_ms: Optional[int] = None) -> bool:
        """Force flush any buffered data.

        Args:
            timeout_ms: Maximum time to wait for flush

        Returns:
            True if flush succeeded
        """
        return True


class SpanExporterAdapter(SpanExporter):
    """Adapter to make BaseExporter work with OpenTelemetry's SpanExporter interface.

    This allows our custom exporters to be used directly with OpenTelemetry's
    BatchSpanProcessor or SimpleSpanProcessor.
    """

    def __init__(self, base_exporter: BaseExporter):
        """Initialize the adapter.

        Args:
            base_exporter: The underlying BaseExporter to delegate to
        """
        self._exporter = base_exporter

    def export(self, spans) -> SpanExportResult:
        """Export spans using the underlying exporter."""
        try:
            success = self._exporter.export_spans(list(spans))
            return SpanExportResult.SUCCESS if success else SpanExportResult.FAILURE
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        """Shutdown the underlying exporter."""
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: Optional[int] = None) -> bool:
        """Force flush the underlying exporter."""
        return self._exporter.force_flush(timeout_millis)


# Registry of available exporter types
_exporter_registry: Dict[str, Type[BaseExporter]] = {}


def register_exporter(name: str, exporter_class: Type[BaseExporter]) -> None:
    """Register an exporter type for use in configuration.

    This allows exporters to be instantiated by name from config files.

    Args:
        name: Name to register the exporter under
        exporter_class: The exporter class

    Example:
        >>> register_exporter("my-exporter", MyCustomExporter)
        >>> # Later, in config.yaml:
        >>> # exporters:
        >>> #   - name: my-exporter
        >>> #     type: my-exporter
    """
    _exporter_registry[name] = exporter_class


def get_exporter_class(name: str) -> Optional[Type[BaseExporter]]:
    """Get an exporter class by registered name.

    Args:
        name: Registered exporter name

    Returns:
        The exporter class, or None if not found
    """
    return _exporter_registry.get(name)


def create_exporter(config: ExporterConfig) -> Optional[BaseExporter]:
    """Create an exporter instance from configuration.

    Args:
        config: Exporter configuration with 'type' in options

    Returns:
        Configured exporter instance, or None if type not found
    """
    exporter_type = config.options.get("type", config.name)
    exporter_class = get_exporter_class(exporter_type)

    if exporter_class:
        return exporter_class(config)
    return None
