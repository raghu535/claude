"""Prometheus metrics exporter.

This exporter exposes metrics in Prometheus format via an HTTP endpoint.
Prometheus can then scrape this endpoint to collect metrics.

Features:
- HTTP endpoint for Prometheus scraping
- Support for all OpenTelemetry metric types
- Custom metric labels/attributes

Prerequisites:
- Prometheus configured to scrape the exposed endpoint
"""

from __future__ import annotations

from typing import Optional, List, Any
import threading

from opentelemetry.sdk.metrics.export import MetricExporter, MetricExportResult
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from prometheus_client import start_http_server, REGISTRY, CollectorRegistry

from .base import BaseExporter, ExporterConfig, register_exporter


class PrometheusExporter(BaseExporter):
    """Export metrics in Prometheus format.

    This exporter starts an HTTP server that exposes metrics in
    Prometheus format. Configure Prometheus to scrape this endpoint.

    Example:
        >>> exporter = PrometheusExporter(ExporterConfig(
        ...     name="prometheus",
        ...     options={
        ...         "port": 8000,
        ...         "host": "0.0.0.0",
        ...     }
        ... ))

    Prometheus config (prometheus.yml):
        scrape_configs:
          - job_name: 'agent-observatory'
            static_configs:
              - targets: ['localhost:8000']
    """

    def __init__(self, config: Optional[ExporterConfig] = None):
        """Initialize the Prometheus exporter.

        Args:
            config: Exporter configuration with options:
                - port: HTTP port to expose metrics (default: 8000)
                - host: Host to bind to (default: 0.0.0.0)
                - prefix: Metric name prefix (default: "agent")
        """
        super().__init__(config)

        self.port = self.config.options.get("port", 8000)
        self.host = self.config.options.get("host", "0.0.0.0")
        self.prefix = self.config.options.get("prefix", "agent")

        self._server_started = False
        self._registry = CollectorRegistry()

    def start_server(self) -> None:
        """Start the Prometheus HTTP server.

        Call this once to start exposing metrics. The server runs
        in a background thread.
        """
        if not self._server_started:
            start_http_server(self.port, addr=self.host, registry=REGISTRY)
            self._server_started = True
            print(f"Prometheus metrics available at http://{self.host}:{self.port}/metrics")

    def export_spans(self, spans: List[Any]) -> bool:
        """Prometheus doesn't export spans.

        Use the Jaeger exporter for traces.
        """
        return True

    def export_metrics(self, metrics: List[Any]) -> bool:
        """Export metrics (handled by OpenTelemetry's Prometheus integration).

        The actual metric exposure is handled by the PrometheusMetricReader
        when integrated with the MeterProvider.
        """
        return True

    def shutdown(self) -> None:
        """Shutdown the exporter.

        Note: The prometheus_client HTTP server doesn't support clean shutdown,
        so this is a no-op. The server will stop when the process exits.
        """
        pass

    def get_metric_reader(self) -> "PrometheusMetricReader":
        """Get a PrometheusMetricReader for use with MeterProvider.

        This is the recommended way to integrate with OpenTelemetry metrics.

        Example:
            >>> from opentelemetry.sdk.metrics import MeterProvider
            >>>
            >>> exporter = PrometheusExporter()
            >>> reader = exporter.get_metric_reader()
            >>> provider = MeterProvider(metric_readers=[reader])
        """
        return PrometheusMetricReader(prefix=self.prefix)


def create_prometheus_metric_reader(
    prefix: str = "agent",
) -> "PrometheusMetricReader":
    """Create a PrometheusMetricReader for the MeterProvider.

    This reader exposes metrics at /metrics endpoint (default port 9464).

    Args:
        prefix: Prefix for all metric names

    Returns:
        PrometheusMetricReader instance

    Example:
        >>> from opentelemetry.sdk.metrics import MeterProvider
        >>>
        >>> reader = create_prometheus_metric_reader(prefix="my_agent")
        >>> provider = MeterProvider(metric_readers=[reader])
    """
    return PrometheusMetricReader(prefix=prefix)


def setup_prometheus_metrics(
    port: int = 8000,
    host: str = "0.0.0.0",
    prefix: str = "agent",
) -> "PrometheusMetricReader":
    """Set up Prometheus metrics with an HTTP server.

    This is a convenience function that:
    1. Creates a PrometheusMetricReader
    2. Starts the HTTP server for scraping

    Args:
        port: Port for the metrics endpoint
        host: Host to bind to
        prefix: Metric name prefix

    Returns:
        PrometheusMetricReader to use with MeterProvider

    Example:
        >>> from opentelemetry.sdk.metrics import MeterProvider
        >>>
        >>> reader = setup_prometheus_metrics(port=9090)
        >>> provider = MeterProvider(metric_readers=[reader])
        >>> # Metrics now available at http://localhost:9090
    """
    # Start a simple HTTP server for the default registry
    start_http_server(port, addr=host)
    print(f"Prometheus metrics server started at http://{host}:{port}")

    return PrometheusMetricReader(prefix=prefix)


# Register the exporter
register_exporter("prometheus", PrometheusExporter)
