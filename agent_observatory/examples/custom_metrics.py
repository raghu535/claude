#!/usr/bin/env python3
"""Custom metrics example - Adding business-specific metrics.

This example demonstrates:
1. Creating custom metrics for your domain
2. Using counters, histograms, and gauges
3. Adding metric attributes for segmentation
4. Exporting metrics to Prometheus

Run this example:
    python examples/custom_metrics.py

For Prometheus:
    python examples/custom_metrics.py --prometheus
    # Then open http://localhost:8000 in your browser
"""

import sys
import time
import random
import argparse
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.observability.tracer import init_tracing, shutdown_tracing
from src.observability.metrics import init_metrics, get_meter, shutdown_metrics, AgentMetrics
from src.observability.logger import get_logger
from src.exporters.console import ConsoleSpanExporter


def setup_observability(use_prometheus: bool = False, prometheus_port: int = 8000):
    """Set up observability with optional Prometheus export.

    Args:
        use_prometheus: If True, start Prometheus metrics server
        prometheus_port: Port for Prometheus metrics
    """
    # Basic tracing setup
    init_tracing(
        service_name="custom-metrics-demo",
        exporters=[ConsoleSpanExporter(compact=True)],
        use_batch_processor=False,
    )

    # Metrics setup
    if use_prometheus:
        from src.exporters.prometheus import create_prometheus_metric_reader
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry import metrics

        reader = create_prometheus_metric_reader(prefix="agent")
        provider = MeterProvider(metric_readers=[reader])
        metrics.set_meter_provider(provider)

        print(f"Prometheus metrics available at http://localhost:{prometheus_port}/metrics")
    else:
        init_metrics(service_name="custom-metrics-demo")


class TaskMetrics:
    """Custom metrics for a task processing system.

    This shows how to create domain-specific metrics
    beyond the generic AgentMetrics.
    """

    def __init__(self):
        self.meter = get_meter("task-processor")

        # Counter: Total tasks processed by type
        self.tasks_processed = self.meter.create_counter(
            name="tasks.processed",
            description="Total number of tasks processed",
            unit="1",
        )

        # Counter: Task failures by reason
        self.task_failures = self.meter.create_counter(
            name="tasks.failures",
            description="Total number of task failures",
            unit="1",
        )

        # Histogram: Task processing time by priority
        self.task_duration = self.meter.create_histogram(
            name="tasks.duration",
            description="Task processing duration",
            unit="ms",
        )

        # Histogram: Queue wait time
        self.queue_wait_time = self.meter.create_histogram(
            name="tasks.queue_wait",
            description="Time spent waiting in queue",
            unit="ms",
        )

        # Counter: Tokens used by model and task type
        self.tokens_used = self.meter.create_counter(
            name="llm.tokens.used",
            description="LLM tokens consumed",
            unit="1",
        )

    def record_task_completed(
        self,
        task_type: str,
        priority: str,
        duration_ms: float,
        queue_wait_ms: float,
    ):
        """Record a completed task with all relevant metrics."""
        attrs = {"task_type": task_type, "priority": priority}

        self.tasks_processed.add(1, attrs)
        self.task_duration.record(duration_ms, attrs)
        self.queue_wait_time.record(queue_wait_ms, attrs)

    def record_task_failure(
        self,
        task_type: str,
        failure_reason: str,
    ):
        """Record a task failure."""
        self.task_failures.add(1, {
            "task_type": task_type,
            "failure_reason": failure_reason,
        })

    def record_llm_usage(
        self,
        model: str,
        task_type: str,
        prompt_tokens: int,
        completion_tokens: int,
    ):
        """Record LLM token usage."""
        base_attrs = {"model": model, "task_type": task_type}

        self.tokens_used.add(
            prompt_tokens,
            {**base_attrs, "token_type": "prompt"}
        )
        self.tokens_used.add(
            completion_tokens,
            {**base_attrs, "token_type": "completion"}
        )


def simulate_task_processing(metrics: TaskMetrics, num_tasks: int = 20):
    """Simulate task processing to generate metrics.

    Args:
        metrics: TaskMetrics instance
        num_tasks: Number of tasks to simulate
    """
    logger = get_logger("simulator")

    task_types = ["research", "analysis", "writing", "summarization"]
    priorities = ["high", "medium", "low"]
    models = ["llama3.2", "mistral", "codellama"]
    failure_reasons = ["timeout", "rate_limit", "invalid_input", "model_error"]

    print(f"\nSimulating {num_tasks} tasks...")

    for i in range(num_tasks):
        task_type = random.choice(task_types)
        priority = random.choice(priorities)
        model = random.choice(models)

        # Simulate queue wait (higher priority = shorter wait)
        base_wait = {"high": 10, "medium": 50, "low": 100}[priority]
        queue_wait_ms = random.uniform(base_wait * 0.5, base_wait * 1.5)

        # Simulate processing time
        base_duration = {"research": 500, "analysis": 300, "writing": 400, "summarization": 200}[task_type]
        duration_ms = random.uniform(base_duration * 0.5, base_duration * 1.5)

        # 10% chance of failure
        if random.random() < 0.1:
            metrics.record_task_failure(
                task_type=task_type,
                failure_reason=random.choice(failure_reasons),
            )
            logger.warning("Task failed", task_id=i, task_type=task_type)
        else:
            metrics.record_task_completed(
                task_type=task_type,
                priority=priority,
                duration_ms=duration_ms,
                queue_wait_ms=queue_wait_ms,
            )

            # Record LLM usage for successful tasks
            prompt_tokens = random.randint(100, 500)
            completion_tokens = random.randint(50, 300)
            metrics.record_llm_usage(
                model=model,
                task_type=task_type,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

            logger.debug(
                "Task completed",
                task_id=i,
                task_type=task_type,
                duration_ms=round(duration_ms, 1),
            )

        # Small delay between tasks
        time.sleep(0.05)

    print(f"Simulated {num_tasks} tasks with various outcomes.")


def demonstrate_agent_metrics():
    """Demonstrate using the built-in AgentMetrics."""
    print("\n" + "="*60)
    print("Built-in AgentMetrics")
    print("="*60)

    from src.observability.metrics import get_agent_metrics

    metrics = get_agent_metrics("demo-agent")

    # Simulate some agent activity
    for i in range(5):
        # Record a request
        metrics.record_request({"endpoint": f"/api/task/{i}"})

        # Record latency
        latency = random.uniform(100, 500)
        metrics.record_latency(latency, {"endpoint": f"/api/task/{i}"})

        # Record an LLM call
        metrics.record_llm_call(
            model="llama3.2",
            latency_ms=random.uniform(200, 1000),
            prompt_tokens=random.randint(100, 300),
            completion_tokens=random.randint(50, 200),
        )

        # Record a tool call
        metrics.record_tool_call(
            tool_name="search",
            latency_ms=random.uniform(50, 200),
        )

    print("Recorded metrics for 5 simulated agent operations.")
    print("These include: requests, latency, LLM calls, and tool calls.")


def main():
    parser = argparse.ArgumentParser(description="Custom metrics demo")
    parser.add_argument("--prometheus", action="store_true", help="Enable Prometheus export")
    parser.add_argument("--port", type=int, default=8000, help="Prometheus port")
    parser.add_argument("--tasks", type=int, default=20, help="Number of tasks to simulate")
    args = parser.parse_args()

    print("="*60)
    print("Custom Metrics Example")
    print("="*60)
    print("\nThis demo shows how to create and use custom metrics")
    print("for your specific domain/application.\n")

    # Setup
    setup_observability(use_prometheus=args.prometheus, prometheus_port=args.port)

    # Create custom metrics
    task_metrics = TaskMetrics()

    # Demonstrate built-in metrics
    demonstrate_agent_metrics()

    # Simulate task processing
    print("\n" + "="*60)
    print("Custom Task Metrics")
    print("="*60)
    simulate_task_processing(task_metrics, args.tasks)

    # Show summary
    print("\n" + "="*60)
    print("Metrics Summary")
    print("="*60)
    print("\nCustom metrics created:")
    print("  - tasks.processed (counter): Tasks completed by type/priority")
    print("  - tasks.failures (counter): Failed tasks by reason")
    print("  - tasks.duration (histogram): Processing time distribution")
    print("  - tasks.queue_wait (histogram): Queue wait time distribution")
    print("  - llm.tokens.used (counter): Token usage by model/type")

    if args.prometheus:
        print(f"\nView metrics at: http://localhost:{args.port}/metrics")
        print("\nExample Prometheus queries:")
        print("  - rate(tasks_processed_total[5m]) # Tasks per second")
        print("  - histogram_quantile(0.95, tasks_duration_bucket) # p95 latency")
        print("  - sum by (model) (llm_tokens_used_total) # Tokens by model")
        print("\nPress Ctrl+C to stop the server...")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down...")

    # Cleanup
    shutdown_tracing()
    shutdown_metrics()

    print("\nDone!")


if __name__ == "__main__":
    main()
