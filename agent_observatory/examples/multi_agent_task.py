#!/usr/bin/env python3
"""Multi-agent workflow example with full observability.

This example demonstrates:
1. Setting up multiple specialized agents
2. Using the orchestrator to coordinate them
3. Distributed tracing across agent boundaries
4. Context propagation in multi-agent systems

Run this example:
    python examples/multi_agent_task.py

For Jaeger visualization:
    1. Start Jaeger: docker run -d --name jaeger -p 16686:16686 -p 4317:4317 jaegertracing/all-in-one:latest
    2. Run with Jaeger: python examples/multi_agent_task.py --jaeger
    3. View traces: http://localhost:16686
"""

import sys
import time
import argparse
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.observability.tracer import init_tracing, shutdown_tracing
from src.observability.metrics import init_metrics, get_agent_metrics
from src.observability.logger import get_logger, configure_stdlib_logging
from src.exporters.console import ConsoleSpanExporter
from src.exporters.json_file import JsonFileSpanExporter
from src.exporters.jaeger import JaegerSpanExporter

from src.llm.mock import MockLLM, ScriptedMockLLM
from src.agents.orchestrator import OrchestratorAgent, create_orchestrator
from src.agents.researcher import ResearcherAgent, create_researcher
from src.agents.analyst import AnalystAgent, create_analyst
from src.agents.writer import WriterAgent, create_writer


def setup_observability(use_jaeger: bool = False, output_dir: str = "./traces"):
    """Set up the full observability stack.

    Args:
        use_jaeger: If True, export to Jaeger as well as console
        output_dir: Directory for JSON trace files
    """
    exporters = [
        ConsoleSpanExporter(compact=True),  # Compact console output
        JsonFileSpanExporter(output_dir),    # JSON files for analysis
    ]

    if use_jaeger:
        print("Connecting to Jaeger at localhost:4317...")
        exporters.append(JaegerSpanExporter())

    init_tracing(
        service_name="multi-agent-demo",
        service_version="0.1.0",
        exporters=exporters,
        use_batch_processor=False,  # Immediate for demo
    )

    # Configure logging
    configure_stdlib_logging()


def create_agents():
    """Create and configure all agents.

    Returns:
        Tuple of (orchestrator, llm)
    """
    # Create a mock LLM with scripted responses for demo
    # In production, use OllamaLLM for real responses
    llm = MockLLM(latency_ms=50)

    # Add some custom responses
    llm.add_response(r"research", "Found 5 relevant sources about the topic.")
    llm.add_response(r"analyze", "Analysis shows three key patterns: A, B, and C.")
    llm.add_response(r"write|summarize", "Here is a comprehensive summary of the findings...")

    # Create specialized agents
    researcher = create_researcher(llm)
    analyst = create_analyst(llm)
    writer = create_writer(llm)

    # Create orchestrator and register agents
    orchestrator = create_orchestrator(llm)
    orchestrator.register_agent("researcher", researcher)
    orchestrator.register_agent("analyst", analyst)
    orchestrator.register_agent("writer", writer)

    return orchestrator, llm


def run_demo_tasks(orchestrator):
    """Run example tasks through the multi-agent system.

    Args:
        orchestrator: The configured orchestrator agent
    """
    logger = get_logger("demo")

    tasks = [
        "Research and summarize the latest trends in AI observability",
        "Find information about OpenTelemetry and analyze its adoption",
        "Write a brief report on multi-agent system architectures",
    ]

    for i, task in enumerate(tasks):
        print(f"\n{'='*60}")
        print(f"Task {i+1}: {task}")
        print("="*60)

        logger.info("Starting task", task_id=i+1, task=task[:50])

        # Run the task through the orchestrator
        result = orchestrator.run(task)

        if result.success:
            print(f"\nSuccess! Output preview:")
            output = result.output
            if isinstance(output, dict):
                final = output.get("final_output", str(output))
                print(f"  {str(final)[:200]}...")
            else:
                print(f"  {str(output)[:200]}...")
        else:
            print(f"\nFailed: {result.error}")

        logger.info("Task completed", task_id=i+1, success=result.success)

        # Small delay between tasks
        time.sleep(0.2)


def show_metrics():
    """Display collected metrics."""
    print("\n" + "="*60)
    print("Metrics Summary")
    print("="*60)

    metrics = get_agent_metrics("demo")
    print("\nMetrics have been collected throughout the demo.")
    print("In a production setup, these would be scraped by Prometheus")
    print("and visualized in Grafana dashboards.")
    print("\nMetrics collected include:")
    print("  - agent.requests (count per agent)")
    print("  - agent.latency (histogram per agent)")
    print("  - agent.llm.calls (LLM invocation count)")
    print("  - agent.llm.tokens (token usage)")
    print("  - agent.tool.calls (tool invocation count)")


def main():
    parser = argparse.ArgumentParser(description="Multi-agent observability demo")
    parser.add_argument("--jaeger", action="store_true", help="Export to Jaeger")
    parser.add_argument("--output", default="./traces", help="Output directory for traces")
    args = parser.parse_args()

    print("="*60)
    print("Multi-Agent Observability Demo")
    print("="*60)
    print("\nThis demo shows a multi-agent system with full distributed tracing.")
    print("You'll see how the orchestrator coordinates specialized agents")
    print("and how trace context propagates across agent boundaries.\n")

    if args.jaeger:
        print("Jaeger export enabled - view traces at http://localhost:16686")

    print(f"JSON traces will be saved to: {args.output}\n")

    # Set up observability
    setup_observability(use_jaeger=args.jaeger, output_dir=args.output)

    # Create agents
    print("Creating agents...")
    orchestrator, llm = create_agents()
    print(f"  - Orchestrator registered agents: researcher, analyst, writer")
    print(f"  - Using MockLLM (use OllamaLLM for real responses)\n")

    # Run demo tasks
    run_demo_tasks(orchestrator)

    # Show metrics summary
    show_metrics()

    # Give time for async exports
    time.sleep(0.5)

    # Cleanup
    shutdown_tracing()

    print("\n" + "="*60)
    print("Demo complete!")
    print("="*60)
    print("\nKey takeaways:")
    print("1. Each agent operation creates spans that are linked together")
    print("2. The orchestrator's span is the parent of all child agent spans")
    print("3. Context propagation ensures all operations are in one trace")
    print("4. You can see the full call hierarchy in the trace output")

    if args.jaeger:
        print("\nView the full trace visualization at http://localhost:16686")
        print("Select 'multi-agent-demo' service and click 'Find Traces'")


if __name__ == "__main__":
    main()
