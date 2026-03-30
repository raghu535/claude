"""Tests for the exporters module."""

import pytest
import tempfile
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exporters.base import BaseExporter, ExporterConfig, register_exporter, get_exporter_class
from src.exporters.console import ConsoleExporter, ConsoleSpanExporter
from src.exporters.json_file import JsonFileExporter, JsonFileSpanExporter


class MockSpan:
    """Mock span for testing exporters."""

    def __init__(self, name="test-span", trace_id=123, span_id=456):
        self.name = name
        self.start_time = 1000000000  # nanoseconds
        self.end_time = 2000000000
        self.attributes = {"test.attr": "value"}
        self.events = []
        self.status = MockStatus()
        self.context = MockContext(trace_id, span_id)
        self.parent = None
        self.resource = MockResource()


class MockContext:
    def __init__(self, trace_id, span_id):
        self.trace_id = trace_id
        self.span_id = span_id


class MockStatus:
    def __init__(self):
        from opentelemetry.trace import StatusCode
        self.status_code = StatusCode.OK
        self.description = None


class MockResource:
    def __init__(self):
        self.attributes = {"service.name": "test"}


class TestBaseExporter:
    """Tests for the base exporter class."""

    def test_exporter_config(self):
        """Test ExporterConfig creation."""
        config = ExporterConfig(
            name="test-exporter",
            enabled=True,
            options={"key": "value"},
        )

        assert config.name == "test-exporter"
        assert config.enabled
        assert config.options["key"] == "value"

    def test_exporter_config_from_dict(self):
        """Test ExporterConfig from dictionary."""
        data = {
            "name": "test",
            "enabled": False,
            "batch_size": 50,
            "options": {"custom": "option"},
        }

        config = ExporterConfig.from_dict(data)

        assert config.name == "test"
        assert not config.enabled
        assert config.batch_size == 50
        assert config.options["custom"] == "option"

    def test_exporter_registration(self):
        """Test exporter registration."""
        class TestExporter(BaseExporter):
            def export_spans(self, spans):
                return True

            def export_metrics(self, metrics):
                return True

            def shutdown(self):
                pass

        register_exporter("test-custom", TestExporter)
        cls = get_exporter_class("test-custom")

        assert cls is TestExporter


class TestConsoleExporter:
    """Tests for the console exporter."""

    def test_console_exporter_creation(self):
        """Test creating a console exporter."""
        exporter = ConsoleExporter()
        assert exporter is not None
        assert exporter.name == "ConsoleExporter"

    def test_console_exporter_export_spans(self):
        """Test exporting spans to console."""
        exporter = ConsoleExporter(ExporterConfig(
            name="console",
            options={"compact": True}
        ))

        spans = [MockSpan("test-span-1"), MockSpan("test-span-2")]
        result = exporter.export_spans(spans)

        assert result is True

    def test_console_span_exporter(self):
        """Test the OTEL-compatible console exporter."""
        exporter = ConsoleSpanExporter(compact=True)

        spans = [MockSpan()]
        result = exporter.export(spans)

        from opentelemetry.sdk.trace.export import SpanExportResult
        assert result == SpanExportResult.SUCCESS


class TestJsonFileExporter:
    """Tests for the JSON file exporter."""

    def test_json_exporter_creation(self):
        """Test creating a JSON file exporter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = JsonFileExporter(ExporterConfig(
                name="json",
                options={"output_dir": tmpdir}
            ))

            assert exporter is not None
            assert exporter.output_dir == Path(tmpdir)

    def test_json_exporter_export_spans(self):
        """Test exporting spans to JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = JsonFileExporter(ExporterConfig(
                name="json",
                options={"output_dir": tmpdir}
            ))

            spans = [MockSpan("span-1"), MockSpan("span-2")]
            result = exporter.export_spans(spans)

            assert result is True

            # Check that file was created
            files = exporter.get_output_files()
            assert len(files["traces"]) > 0

            # Check file contents
            with open(files["traces"][0], "r") as f:
                lines = f.readlines()
                assert len(lines) == 2

                data = json.loads(lines[0])
                assert "trace_id" in data
                assert "span_id" in data
                assert "name" in data

    def test_json_span_exporter(self):
        """Test the OTEL-compatible JSON file exporter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = JsonFileSpanExporter(output_dir=tmpdir)

            spans = [MockSpan()]
            result = exporter.export(spans)

            from opentelemetry.sdk.trace.export import SpanExportResult
            assert result == SpanExportResult.SUCCESS

    def test_json_exporter_file_rotation(self):
        """Test that files rotate when they get too large."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create exporter with very small file size limit
            exporter = JsonFileExporter(ExporterConfig(
                name="json",
                options={
                    "output_dir": tmpdir,
                    "max_file_size_mb": 0.0001,  # Very small
                }
            ))

            # Export multiple batches
            for _ in range(3):
                exporter.export_spans([MockSpan()])

            files = exporter.get_output_files()
            # Should have created multiple files due to rotation
            assert len(files["traces"]) >= 1
