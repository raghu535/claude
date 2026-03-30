"""JSON file exporter for traces and metrics.

This exporter writes traces and metrics to JSON Lines files,
which can be easily analyzed or imported into other tools.

Features:
- JSON Lines format (one JSON object per line)
- Automatic file rotation by size
- Separate files for traces and metrics
- Human-readable timestamps
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Any, Optional, Dict
from datetime import datetime, timezone
from dataclasses import asdict, is_dataclass

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from .base import BaseExporter, ExporterConfig, register_exporter


class JsonFileExporter(BaseExporter):
    """Export traces and metrics to JSON Lines files.

    Each trace span becomes a single line in the traces file,
    and each metric export becomes a line in the metrics file.

    File format (JSON Lines):
        {"timestamp": "...", "trace_id": "...", "span_id": "...", ...}
        {"timestamp": "...", "trace_id": "...", "span_id": "...", ...}

    Example:
        >>> exporter = JsonFileExporter(ExporterConfig(
        ...     name="file",
        ...     options={
        ...         "output_dir": "./traces",
        ...         "max_file_size_mb": 100,
        ...     }
        ... ))
    """

    def __init__(self, config: Optional[ExporterConfig] = None):
        """Initialize the JSON file exporter.

        Args:
            config: Exporter configuration
        """
        super().__init__(config)

        # Get configuration options
        self.output_dir = Path(self.config.options.get("output_dir", "./observability_data"))
        self.max_file_size_bytes = self.config.options.get("max_file_size_mb", 100) * 1024 * 1024
        self.pretty_print = self.config.options.get("pretty_print", False)

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Current file handles
        self._traces_file: Optional[Path] = None
        self._metrics_file: Optional[Path] = None
        self._trace_file_index = 0
        self._metric_file_index = 0

    def _get_traces_file(self) -> Path:
        """Get the current traces file, rotating if necessary."""
        if self._traces_file is None:
            self._traces_file = self._create_file("traces")

        # Check if rotation needed
        if self._traces_file.exists():
            if self._traces_file.stat().st_size > self.max_file_size_bytes:
                self._trace_file_index += 1
                self._traces_file = self._create_file("traces")

        return self._traces_file

    def _get_metrics_file(self) -> Path:
        """Get the current metrics file, rotating if necessary."""
        if self._metrics_file is None:
            self._metrics_file = self._create_file("metrics")

        # Check if rotation needed
        if self._metrics_file.exists():
            if self._metrics_file.stat().st_size > self.max_file_size_bytes:
                self._metric_file_index += 1
                self._metrics_file = self._create_file("metrics")

        return self._metrics_file

    def _create_file(self, prefix: str) -> Path:
        """Create a new file with timestamp."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        index = self._trace_file_index if prefix == "traces" else self._metric_file_index
        filename = f"{prefix}_{timestamp}_{index:04d}.jsonl"
        return self.output_dir / filename

    def export_spans(self, spans: List[Any]) -> bool:
        """Export spans to a JSON Lines file.

        Args:
            spans: List of ReadableSpan objects

        Returns:
            True if export succeeded
        """
        if not spans:
            return True

        try:
            file_path = self._get_traces_file()

            with open(file_path, "a", encoding="utf-8") as f:
                for span in spans:
                    record = self._span_to_dict(span)
                    if self.pretty_print:
                        json_str = json.dumps(record, indent=2, default=str)
                    else:
                        json_str = json.dumps(record, default=str)
                    f.write(json_str + "\n")

            return True

        except Exception as e:
            print(f"Error exporting spans: {e}")
            return False

    def _span_to_dict(self, span: Any) -> Dict[str, Any]:
        """Convert a span to a dictionary for JSON serialization."""
        # Handle both ReadableSpan and custom span types
        if hasattr(span, "context"):
            trace_id = format(span.context.trace_id, "032x")
            span_id = format(span.context.span_id, "016x")
        else:
            trace_id = "unknown"
            span_id = "unknown"

        parent_span_id = None
        if hasattr(span, "parent") and span.parent:
            parent_span_id = format(span.parent.span_id, "016x")

        # Convert timestamps
        start_time = None
        end_time = None
        duration_ms = None

        if hasattr(span, "start_time") and span.start_time:
            start_time = datetime.fromtimestamp(
                span.start_time / 1e9, tz=timezone.utc
            ).isoformat()

        if hasattr(span, "end_time") and span.end_time:
            end_time = datetime.fromtimestamp(
                span.end_time / 1e9, tz=timezone.utc
            ).isoformat()

        if span.start_time and span.end_time:
            duration_ms = (span.end_time - span.start_time) / 1e6

        # Build record
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "name": getattr(span, "name", "unknown"),
            "kind": str(getattr(span, "kind", "INTERNAL")),
            "start_time": start_time,
            "end_time": end_time,
            "duration_ms": duration_ms,
            "status": {
                "code": str(span.status.status_code) if hasattr(span, "status") else "UNSET",
                "description": span.status.description if hasattr(span, "status") else None,
            },
            "attributes": dict(span.attributes) if hasattr(span, "attributes") and span.attributes else {},
        }

        # Add events
        if hasattr(span, "events") and span.events:
            record["events"] = [
                {
                    "name": event.name,
                    "timestamp": datetime.fromtimestamp(
                        event.timestamp / 1e9, tz=timezone.utc
                    ).isoformat() if event.timestamp else None,
                    "attributes": dict(event.attributes) if event.attributes else {},
                }
                for event in span.events
            ]

        # Add resource info
        if hasattr(span, "resource") and span.resource:
            record["resource"] = dict(span.resource.attributes)

        return record

    def export_metrics(self, metrics: List[Any]) -> bool:
        """Export metrics to a JSON Lines file.

        Args:
            metrics: List of metric data

        Returns:
            True if export succeeded
        """
        if not metrics:
            return True

        try:
            file_path = self._get_metrics_file()

            with open(file_path, "a", encoding="utf-8") as f:
                for metric in metrics:
                    record = self._metric_to_dict(metric)
                    if self.pretty_print:
                        json_str = json.dumps(record, indent=2, default=str)
                    else:
                        json_str = json.dumps(record, default=str)
                    f.write(json_str + "\n")

            return True

        except Exception as e:
            print(f"Error exporting metrics: {e}")
            return False

    def _metric_to_dict(self, metric: Any) -> Dict[str, Any]:
        """Convert a metric to a dictionary for JSON serialization."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "name": getattr(metric, "name", str(type(metric).__name__)),
            "description": getattr(metric, "description", None),
            "unit": getattr(metric, "unit", None),
        }

        # Handle data points
        if hasattr(metric, "data") and hasattr(metric.data, "data_points"):
            record["data_points"] = []
            for dp in metric.data.data_points:
                point = {
                    "attributes": dict(dp.attributes) if dp.attributes else {},
                }

                # Add value based on type
                if hasattr(dp, "value"):
                    point["value"] = dp.value
                if hasattr(dp, "sum"):
                    point["sum"] = dp.sum
                if hasattr(dp, "count"):
                    point["count"] = dp.count
                if hasattr(dp, "min"):
                    point["min"] = dp.min
                if hasattr(dp, "max"):
                    point["max"] = dp.max
                if hasattr(dp, "bucket_counts"):
                    point["bucket_counts"] = list(dp.bucket_counts)
                if hasattr(dp, "explicit_bounds"):
                    point["explicit_bounds"] = list(dp.explicit_bounds)

                record["data_points"].append(point)

        return record

    def shutdown(self) -> None:
        """Shutdown the exporter."""
        # Files are opened/closed per export, so nothing to clean up
        pass

    def get_output_files(self) -> Dict[str, List[Path]]:
        """Get list of all output files created.

        Returns:
            Dictionary with 'traces' and 'metrics' keys containing file lists
        """
        trace_files = sorted(self.output_dir.glob("traces_*.jsonl"))
        metric_files = sorted(self.output_dir.glob("metrics_*.jsonl"))

        return {
            "traces": trace_files,
            "metrics": metric_files,
        }


class JsonFileSpanExporter(SpanExporter):
    """OpenTelemetry-compatible span exporter for JSON file output.

    Example:
        >>> from opentelemetry.sdk.trace import TracerProvider
        >>> from opentelemetry.sdk.trace.export import BatchSpanProcessor
        >>>
        >>> provider = TracerProvider()
        >>> provider.add_span_processor(
        ...     BatchSpanProcessor(JsonFileSpanExporter("./traces"))
        ... )
    """

    def __init__(
        self,
        output_dir: str = "./observability_data",
        max_file_size_mb: int = 100,
        pretty_print: bool = False,
    ):
        """Initialize the JSON file span exporter.

        Args:
            output_dir: Directory to write trace files
            max_file_size_mb: Maximum file size before rotation
            pretty_print: Use pretty-printed JSON (larger files)
        """
        config = ExporterConfig(
            name="json_file",
            options={
                "output_dir": output_dir,
                "max_file_size_mb": max_file_size_mb,
                "pretty_print": pretty_print,
            }
        )
        self._exporter = JsonFileExporter(config)

    def export(self, spans) -> SpanExportResult:
        """Export spans to JSON file."""
        success = self._exporter.export_spans(list(spans))
        return SpanExportResult.SUCCESS if success else SpanExportResult.FAILURE

    def shutdown(self) -> None:
        """Shutdown the exporter."""
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: Optional[int] = None) -> bool:
        """Force flush (files are written immediately)."""
        return True


# Register the exporter
register_exporter("json_file", JsonFileExporter)
