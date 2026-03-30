# Agent Observatory

A multi-agent system with comprehensive OpenTelemetry observability - built as a learning project for understanding AI agent observability patterns.

## What You'll Learn

1. **OpenTelemetry Fundamentals**
   - TracerProvider, MeterProvider setup
   - Span creation, attributes, events
   - Context propagation across async boundaries

2. **Three Pillars of Observability**
   - **Traces**: Request flow through multi-agent systems
   - **Metrics**: Latency histograms, error rates, token usage
   - **Logs**: Structured logs correlated with traces

3. **Production Patterns**
   - Pluggable exporter architecture
   - Sampling strategies
   - Graceful shutdown

4. **Multi-Agent Patterns**
   - Orchestrator pattern
   - Context propagation between agents
   - Error handling and retry observability

## Quick Start

### 1. Install Dependencies

```bash
cd agent_observatory
pip install -e .
```

### 2. Run the Simple Trace Example

```bash
python examples/simple_trace.py
```

This shows basic tracing with console output.

### 3. Run the Multi-Agent Example

```bash
python examples/multi_agent_task.py
```

This demonstrates a full multi-agent system with:
- Orchestrator coordinating specialized agents
- Researcher, Analyst, and Writer agents
- Distributed tracing across agent boundaries

### 4. (Optional) View in Jaeger

```bash
# Start Jaeger
docker-compose up -d jaeger

# Run with Jaeger export
python examples/multi_agent_task.py --jaeger

# View traces at http://localhost:16686
```

## Project Structure

```
agent_observatory/
├── src/
│   ├── observability/     # Core observability framework
│   │   ├── tracer.py      # OpenTelemetry tracing
│   │   ├── metrics.py     # Metrics collection
│   │   ├── logger.py      # Structured logging
│   │   ├── decorators.py  # @trace, @measure
│   │   └── context.py     # Context propagation
│   │
│   ├── exporters/         # Pluggable exporters
│   │   ├── console.py     # Rich console output
│   │   ├── json_file.py   # JSON Lines export
│   │   ├── jaeger.py      # OTLP to Jaeger
│   │   └── prometheus.py  # Prometheus metrics
│   │
│   ├── llm/               # LLM abstraction
│   │   ├── ollama.py      # Local Ollama
│   │   └── mock.py        # Mock for testing
│   │
│   ├── agents/            # Multi-agent system
│   │   ├── orchestrator.py
│   │   ├── researcher.py
│   │   ├── analyst.py
│   │   └── writer.py
│   │
│   └── tools/             # Agent tools
│       ├── search.py
│       └── calculator.py
│
├── examples/
│   ├── simple_trace.py    # Basic tracing
│   ├── multi_agent_task.py # Full workflow
│   └── custom_metrics.py  # Domain metrics
│
└── tests/                 # Test suite
```

## Key Concepts

### 1. Using the @trace Decorator

The easiest way to add tracing:

```python
from src.observability.decorators import trace

@trace(name="my-operation", record_args=True)
def process_data(data: str) -> str:
    # This creates a span automatically
    return data.upper()
```

### 2. Manual Span Creation

For fine-grained control:

```python
from src.observability.tracer import get_tracer

tracer = get_tracer("my-module")

with tracer.start_as_current_span("complex-operation") as span:
    span.set_attribute("input.size", len(data))
    result = do_work()
    span.set_attribute("output.size", len(result))
```

### 3. Context Propagation Between Agents

```python
from src.observability.context import create_context_for_agent

# Agent A creates context for Agent B
ctx = create_context_for_agent(
    target_agent="agent-b",
    source_agent="agent-a",
    session_id="123",
)

# Agent B activates the context
with ctx.activate():
    # All operations here are part of the same trace
    agent_b.process(request)
```

### 4. Custom Metrics

```python
from src.observability.metrics import get_meter

meter = get_meter("my-app")

# Create metrics
request_counter = meter.create_counter("requests")
latency_histogram = meter.create_histogram("latency_ms")

# Record values
request_counter.add(1, {"endpoint": "/api/task"})
latency_histogram.record(150.5, {"endpoint": "/api/task"})
```

## Using with Real LLMs

The project uses a MockLLM by default. To use Ollama:

```bash
# Install Ollama: https://ollama.ai
ollama pull llama3.2

# Then in your code:
from src.llm.ollama import OllamaLLM

llm = OllamaLLM()  # Uses llama3.2 by default
response = llm.generate("What is Python?")
```

## Visualization Options

### Console (Default)
- Rich formatted output with colors
- Tree view of nested spans
- Immediate feedback during development

### Jaeger
```bash
docker-compose up -d jaeger
# View at http://localhost:16686
```
- Full trace visualization
- Span timeline view
- Search and filter traces

### Grafana + Prometheus
```bash
docker-compose up -d
# Grafana at http://localhost:3000 (admin/admin)
# Prometheus at http://localhost:9090
```
- Metrics dashboards
- Alerting capabilities
- Long-term storage

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/
```

## Next Steps

1. **Add More Exporters**: Implement exporters for other backends (Honeycomb, Datadog, etc.)
2. **Real Tools**: Replace simulated search with actual APIs
3. **Advanced Agents**: Add more specialized agents
4. **Sampling**: Implement trace sampling for high-volume scenarios
5. **Baggage**: Use baggage for cross-cutting concerns (user_id, tenant_id)

## Resources

- [OpenTelemetry Python Documentation](https://opentelemetry.io/docs/languages/python/)
- [OpenTelemetry Semantic Conventions for GenAI](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- [Jaeger Documentation](https://www.jaegertracing.io/docs/)
- [The original article on AI Agent Observability](https://medium.com/online-inference/mastering-ai-agent-observability)
