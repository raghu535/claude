#!/usr/bin/env python3
"""Simple tracing example - Hello World for observability.

This example demonstrates:
1. Initializing the tracing system
2. Using the @trace decorator
3. Creating nested spans manually
4. Viewing traces in the console

Run this example:
    python examples/simple_trace.py
"""

import time
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.observability.tracer import init_tracing, get_tracer, shutdown_tracing
from src.observability.decorators import trace, trace_and_measure
from src.observability.logger import get_logger
from src.exporters.console import ConsoleSpanExporter


# Initialize tracing with console output
# This is the first step - without this, no traces are recorded!
init_tracing(
    service_name="simple-trace-demo",
    exporters=[ConsoleSpanExporter(show_attributes=True, compact=False)],
    use_batch_processor=False,  # Immediate output for demo
)

# Get a logger (will automatically include trace context)
logger = get_logger("simple-trace")


# Example 1: Using the @trace decorator
# This is the easiest way to add tracing to any function
@trace(name="process-item", record_args=True)
def process_item(item_id: int, value: str) -> str:
    """Process a single item. Automatically traced!"""
    logger.info("Processing item", item_id=item_id)
    time.sleep(0.1)  # Simulate work
    return f"Processed: {value.upper()}"


# Example 2: Combined tracing and metrics
@trace_and_measure(name="expensive-operation")
def expensive_operation(data: list) -> int:
    """An operation that gets both traced AND measured."""
    logger.info("Starting expensive operation", data_size=len(data))
    time.sleep(0.2)  # Simulate work
    return sum(data)


# Example 3: Manual span creation for fine-grained control
def complex_workflow(items: list[str]) -> list[str]:
    """A workflow with manually created nested spans."""
    tracer = get_tracer("workflow")
    results = []

    # Parent span for the entire workflow
    with tracer.start_as_current_span("complex-workflow") as workflow_span:
        workflow_span.set_attribute("item_count", len(items))

        # Child span for validation
        with tracer.start_as_current_span("validate-input"):
            logger.debug("Validating input")
            time.sleep(0.05)

        # Process each item with its own span
        with tracer.start_as_current_span("process-all-items") as batch_span:
            for i, item in enumerate(items):
                with tracer.start_as_current_span(f"process-item-{i}") as item_span:
                    item_span.set_attribute("item.index", i)
                    item_span.set_attribute("item.value", item)

                    result = process_item(i, item)
                    results.append(result)

            batch_span.set_attribute("results_count", len(results))

        # Final aggregation span
        with tracer.start_as_current_span("aggregate-results"):
            logger.info("Aggregating results", count=len(results))
            time.sleep(0.05)

    return results


def main():
    print("=" * 60)
    print("Simple Tracing Example")
    print("=" * 60)
    print("\nThis demo shows traces printed to the console.")
    print("In production, you'd send these to Jaeger or another backend.\n")

    # Run the examples
    print("Running Example 1: @trace decorator...")
    result = process_item(42, "hello world")
    print(f"Result: {result}\n")

    print("Running Example 2: @trace_and_measure decorator...")
    total = expensive_operation([1, 2, 3, 4, 5])
    print(f"Result: {total}\n")

    print("Running Example 3: Complex workflow with nested spans...")
    items = ["apple", "banana", "cherry"]
    results = complex_workflow(items)
    print(f"Results: {results}\n")

    # Give time for traces to be exported
    time.sleep(0.5)

    # Clean shutdown
    shutdown_tracing()

    print("=" * 60)
    print("Done! Notice how spans are nested in the console output.")
    print("Parent spans contain their children, showing the call hierarchy.")
    print("=" * 60)


if __name__ == "__main__":
    main()
