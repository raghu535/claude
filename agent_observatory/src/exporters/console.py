"""Console exporter with rich formatting.

This exporter prints traces and metrics to the console with colorful,
readable formatting using the Rich library. It's ideal for development
and debugging.

Features:
- Color-coded span status (success/error)
- Tree view of nested spans
- Timing information with visual bars
- Attribute display
"""

from __future__ import annotations

import json
from typing import List, Any, Optional
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.tree import Tree
from rich.table import Table
from rich.text import Text
from rich import box

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode

from .base import BaseExporter, ExporterConfig, register_exporter


class ConsoleExporter(BaseExporter):
    """Export traces and metrics to the console with rich formatting.

    This exporter is perfect for development and debugging. It provides
    a visually appealing output that makes it easy to understand the
    structure and timing of your agent's operations.

    Example output:
        ┌─ Trace: abc123... ──────────────────────────────────┐
        │ ✓ orchestrator.process (1.23s)                       │
        │   ├── ✓ researcher.search (0.45s)                    │
        │   ├── ✓ analyst.analyze (0.56s)                      │
        │   └── ✓ writer.compose (0.22s)                       │
        └──────────────────────────────────────────────────────┘
    """

    def __init__(self, config: Optional[ExporterConfig] = None):
        """Initialize the console exporter.

        Args:
            config: Exporter configuration
        """
        super().__init__(config)
        self.console = Console()
        self.show_attributes = self.config.options.get("show_attributes", True)
        self.show_events = self.config.options.get("show_events", True)
        self.compact_mode = self.config.options.get("compact", False)

    def export_spans(self, spans: List[Any]) -> bool:
        """Export spans to the console.

        Args:
            spans: List of ReadableSpan objects

        Returns:
            True (console output always succeeds)
        """
        if not spans:
            return True

        if self.compact_mode:
            self._export_compact(spans)
        else:
            self._export_detailed(spans)

        return True

    def _export_compact(self, spans: List[Any]) -> None:
        """Export spans in compact single-line format."""
        for span in spans:
            status_icon = self._get_status_icon(span)
            duration = self._format_duration(span)
            trace_id = format(span.context.trace_id, "032x")[:8]

            self.console.print(
                f"{status_icon} [{trace_id}] {span.name} ({duration})"
            )

    def _export_detailed(self, spans: List[Any]) -> None:
        """Export spans with full details."""
        # Group spans by trace
        traces: dict = {}
        for span in spans:
            trace_id = format(span.context.trace_id, "032x")
            if trace_id not in traces:
                traces[trace_id] = []
            traces[trace_id].append(span)

        # Display each trace
        for trace_id, trace_spans in traces.items():
            self._display_trace(trace_id, trace_spans)

    def _display_trace(self, trace_id: str, spans: List[Any]) -> None:
        """Display a single trace with its spans."""
        # Build span tree
        tree = Tree(f"[bold blue]Trace:[/bold blue] {trace_id[:16]}...")

        # Sort spans by start time
        sorted_spans = sorted(spans, key=lambda s: s.start_time)

        # Build parent-child relationships
        span_nodes = {}
        root_spans = []

        for span in sorted_spans:
            span_id = format(span.context.span_id, "016x")
            parent_id = format(span.parent.span_id, "016x") if span.parent else None

            if parent_id and parent_id in span_nodes:
                node = span_nodes[parent_id].add(self._format_span(span))
            else:
                node = tree.add(self._format_span(span))
                if not parent_id:
                    root_spans.append(span)

            span_nodes[span_id] = node

            # Add attributes
            if self.show_attributes and span.attributes:
                attrs_node = node.add("[dim]Attributes:[/dim]")
                for key, value in span.attributes.items():
                    attrs_node.add(f"[cyan]{key}[/cyan]: {value}")

            # Add events
            if self.show_events and span.events:
                events_node = node.add("[dim]Events:[/dim]")
                for event in span.events:
                    events_node.add(f"[yellow]{event.name}[/yellow]")

        self.console.print(Panel(tree, box=box.ROUNDED))
        self.console.print()

    def _format_span(self, span: Any) -> Text:
        """Format a span for display."""
        status_icon = self._get_status_icon(span)
        duration = self._format_duration(span)

        text = Text()
        text.append(status_icon + " ")
        text.append(span.name, style="bold")
        text.append(f" ({duration})", style="dim")

        if span.status.status_code == StatusCode.ERROR:
            text.append(" ERROR", style="bold red")

        return text

    def _get_status_icon(self, span: Any) -> str:
        """Get status icon for a span."""
        if span.status.status_code == StatusCode.ERROR:
            return "[red]✗[/red]"
        elif span.status.status_code == StatusCode.OK:
            return "[green]✓[/green]"
        else:
            return "[yellow]○[/yellow]"

    def _format_duration(self, span: Any) -> str:
        """Format span duration for display."""
        if span.end_time and span.start_time:
            duration_ns = span.end_time - span.start_time
            duration_ms = duration_ns / 1_000_000

            if duration_ms < 1:
                return f"{duration_ns / 1000:.0f}μs"
            elif duration_ms < 1000:
                return f"{duration_ms:.0f}ms"
            else:
                return f"{duration_ms / 1000:.2f}s"
        return "?"

    def export_metrics(self, metrics: List[Any]) -> bool:
        """Export metrics to the console.

        Args:
            metrics: List of metric data

        Returns:
            True (console output always succeeds)
        """
        if not metrics:
            return True

        table = Table(title="Metrics", box=box.SIMPLE)
        table.add_column("Name", style="cyan")
        table.add_column("Type", style="blue")
        table.add_column("Value", style="green")
        table.add_column("Attributes", style="dim")

        for metric in metrics:
            self._add_metric_row(table, metric)

        self.console.print(table)
        return True

    def _add_metric_row(self, table: Table, metric: Any) -> None:
        """Add a metric row to the table."""
        # Handle different metric types
        name = getattr(metric, "name", str(metric))
        metric_type = type(metric).__name__

        # Extract value based on type
        if hasattr(metric, "data"):
            for data_point in metric.data.data_points:
                value = getattr(data_point, "value", None)
                if value is None:
                    value = getattr(data_point, "sum", "N/A")
                attrs = dict(data_point.attributes) if data_point.attributes else {}
                table.add_row(name, metric_type, str(value), str(attrs))
        else:
            table.add_row(name, metric_type, "N/A", "")

    def shutdown(self) -> None:
        """Shutdown the exporter."""
        pass  # No cleanup needed for console


class ConsoleSpanExporter(SpanExporter):
    """OpenTelemetry-compatible span exporter for console output.

    This wraps ConsoleExporter to work directly with OpenTelemetry's
    BatchSpanProcessor or SimpleSpanProcessor.

    Example:
        >>> from opentelemetry.sdk.trace import TracerProvider
        >>> from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        >>>
        >>> provider = TracerProvider()
        >>> provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    """

    def __init__(
        self,
        show_attributes: bool = True,
        show_events: bool = True,
        compact: bool = False,
    ):
        """Initialize the console span exporter.

        Args:
            show_attributes: Whether to display span attributes
            show_events: Whether to display span events
            compact: Use compact single-line output
        """
        config = ExporterConfig(
            name="console",
            options={
                "show_attributes": show_attributes,
                "show_events": show_events,
                "compact": compact,
            }
        )
        self._exporter = ConsoleExporter(config)

    def export(self, spans) -> SpanExportResult:
        """Export spans to console."""
        success = self._exporter.export_spans(list(spans))
        return SpanExportResult.SUCCESS if success else SpanExportResult.FAILURE

    def shutdown(self) -> None:
        """Shutdown the exporter."""
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: Optional[int] = None) -> bool:
        """Force flush (no-op for console)."""
        return True


# Register the exporter
register_exporter("console", ConsoleExporter)
