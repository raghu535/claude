"""Jaeger exporter using OTLP protocol.

This exporter sends traces to Jaeger using the OpenTelemetry Protocol (OTLP).
Jaeger provides a powerful UI for visualizing and analyzing distributed traces.

Prerequisites:
- Jaeger running with OTLP collector enabled
- Default endpoint: http://localhost:4317 (gRPC) or http://localhost:4318 (HTTP)

Quick start with Docker:
    docker run -d --name jaeger \
      -e COLLECTOR_OTLP_ENABLED=true \
      -p 16686:16686 \
      -p 4317:4317 \
      -p 4318:4318 \
      jaegertracing/all-in-one:latest
"""

from __future__ import annotations

from typing import Optional, List, Any

from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter as GrpcExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as HttpExporter

from .base import BaseExporter, ExporterConfig, register_exporter


class JaegerExporter(BaseExporter):
    """Export traces to Jaeger via OTLP.

    This exporter wraps the OpenTelemetry OTLP exporter to send traces
    to Jaeger's OTLP collector endpoint.

    Example:
        >>> exporter = JaegerExporter(ExporterConfig(
        ...     name="jaeger",
        ...     options={
        ...         "endpoint": "http://localhost:4317",
        ...         "protocol": "grpc",
        ...     }
        ... ))
    """

    def __init__(self, config: Optional[ExporterConfig] = None):
        """Initialize the Jaeger exporter.

        Args:
            config: Exporter configuration with options:
                - endpoint: Jaeger OTLP endpoint (default: http://localhost:4317)
                - protocol: "grpc" or "http" (default: grpc)
                - insecure: Use insecure connection (default: True for localhost)
                - headers: Additional headers for authentication
        """
        super().__init__(config)

        self.endpoint = self.config.options.get("endpoint", "http://localhost:4317")
        self.protocol = self.config.options.get("protocol", "grpc")
        self.insecure = self.config.options.get("insecure", True)
        self.headers = self.config.options.get("headers", {})

        # Create the underlying OTLP exporter
        self._otlp_exporter = self._create_otlp_exporter()

    def _create_otlp_exporter(self) -> SpanExporter:
        """Create the appropriate OTLP exporter based on protocol."""
        if self.protocol == "grpc":
            return GrpcExporter(
                endpoint=self.endpoint,
                insecure=self.insecure,
                headers=self.headers or None,
            )
        else:
            # HTTP protocol
            # HTTP endpoint is typically on port 4318
            endpoint = self.endpoint
            if ":4317" in endpoint:
                endpoint = endpoint.replace(":4317", ":4318")
            if not endpoint.endswith("/v1/traces"):
                endpoint = endpoint.rstrip("/") + "/v1/traces"

            return HttpExporter(
                endpoint=endpoint,
                headers=self.headers or None,
            )

    def export_spans(self, spans: List[Any]) -> bool:
        """Export spans to Jaeger.

        Args:
            spans: List of ReadableSpan objects

        Returns:
            True if export succeeded
        """
        if not spans:
            return True

        try:
            result = self._otlp_exporter.export(spans)
            return result == SpanExportResult.SUCCESS
        except Exception as e:
            print(f"Error exporting to Jaeger: {e}")
            return False

    def export_metrics(self, metrics: List[Any]) -> bool:
        """Export metrics (not supported by this exporter).

        For metrics, use the Prometheus exporter instead.
        """
        # Jaeger is for traces only; metrics should use a different exporter
        return True

    def shutdown(self) -> None:
        """Shutdown the exporter."""
        if self._otlp_exporter:
            self._otlp_exporter.shutdown()

    def force_flush(self, timeout_ms: Optional[int] = None) -> bool:
        """Force flush any buffered spans."""
        if self._otlp_exporter:
            return self._otlp_exporter.force_flush(timeout_ms)
        return True


class JaegerSpanExporter(SpanExporter):
    """OpenTelemetry-compatible span exporter for Jaeger.

    This is the recommended way to export traces to Jaeger.
    It uses OTLP (OpenTelemetry Protocol) for efficient trace export.

    Example:
        >>> from opentelemetry.sdk.trace import TracerProvider
        >>> from opentelemetry.sdk.trace.export import BatchSpanProcessor
        >>>
        >>> provider = TracerProvider()
        >>> provider.add_span_processor(
        ...     BatchSpanProcessor(JaegerSpanExporter())
        ... )

    With custom endpoint:
        >>> exporter = JaegerSpanExporter(
        ...     endpoint="http://jaeger.internal:4317",
        ...     protocol="grpc",
        ... )
    """

    def __init__(
        self,
        endpoint: str = "http://localhost:4317",
        protocol: str = "grpc",
        insecure: bool = True,
        headers: Optional[dict] = None,
    ):
        """Initialize the Jaeger span exporter.

        Args:
            endpoint: Jaeger OTLP endpoint
            protocol: "grpc" or "http"
            insecure: Use insecure connection
            headers: Additional headers (e.g., for auth)
        """
        config = ExporterConfig(
            name="jaeger",
            options={
                "endpoint": endpoint,
                "protocol": protocol,
                "insecure": insecure,
                "headers": headers or {},
            }
        )
        self._exporter = JaegerExporter(config)

    def export(self, spans) -> SpanExportResult:
        """Export spans to Jaeger."""
        success = self._exporter.export_spans(list(spans))
        return SpanExportResult.SUCCESS if success else SpanExportResult.FAILURE

    def shutdown(self) -> None:
        """Shutdown the exporter."""
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: Optional[int] = None) -> bool:
        """Force flush buffered spans."""
        return self._exporter.force_flush(timeout_millis)


def create_jaeger_exporter(
    endpoint: str = "http://localhost:4317",
    protocol: str = "grpc",
) -> SpanExporter:
    """Convenience function to create a Jaeger exporter.

    Args:
        endpoint: Jaeger OTLP endpoint
        protocol: "grpc" or "http"

    Returns:
        Configured SpanExporter for Jaeger
    """
    return JaegerSpanExporter(endpoint=endpoint, protocol=protocol)


# Register the exporter
register_exporter("jaeger", JaegerExporter)
