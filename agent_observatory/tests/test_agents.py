"""Tests for the agents module."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.observability.tracer import init_tracing, shutdown_tracing
from src.llm.mock import MockLLM, ScriptedMockLLM
from src.agents.base import BaseAgent, AgentConfig, AgentResult
from src.agents.orchestrator import OrchestratorAgent, create_orchestrator
from src.agents.researcher import ResearcherAgent, create_researcher
from src.agents.analyst import AnalystAgent, create_analyst
from src.agents.writer import WriterAgent, create_writer


class TestBaseAgent:
    """Tests for the base agent class."""

    def setup_method(self):
        """Set up tracing for tests."""
        init_tracing(service_name="test-agents", use_batch_processor=False)

    def teardown_method(self):
        """Clean up."""
        shutdown_tracing()

    def test_simple_agent(self):
        """Test creating a simple agent."""
        class SimpleAgent(BaseAgent[str]):
            def _execute(self, input_data: str) -> AgentResult:
                return AgentResult(
                    success=True,
                    output=f"Processed: {input_data}",
                )

        agent = SimpleAgent(AgentConfig(name="simple"))
        result = agent.run("test input")

        assert result.success
        assert "Processed: test input" in result.output

    def test_agent_with_llm(self):
        """Test agent using LLM."""
        llm = MockLLM()

        class LLMAgent(BaseAgent[str]):
            def _execute(self, input_data: str) -> AgentResult:
                response = self.think(input_data)
                return AgentResult(success=True, output=response)

        agent = LLMAgent(AgentConfig(name="llm-agent"), llm)
        result = agent.run("Hello!")

        assert result.success
        assert result.output is not None

    def test_agent_retry_on_failure(self):
        """Test that agents retry on failure."""
        attempt_count = 0

        class FailingAgent(BaseAgent[str]):
            def _execute(self, input_data: str) -> AgentResult:
                nonlocal attempt_count
                attempt_count += 1
                if attempt_count < 2:
                    return AgentResult(success=False, output=None, error="First attempt failed")
                return AgentResult(success=True, output="Success on retry")

        agent = FailingAgent(AgentConfig(name="failing", max_retries=3))
        result = agent.run("test")

        assert result.success
        assert attempt_count == 2


class TestResearcherAgent:
    """Tests for the researcher agent."""

    def setup_method(self):
        """Set up tracing for tests."""
        init_tracing(service_name="test-researcher", use_batch_processor=False)

    def teardown_method(self):
        """Clean up."""
        shutdown_tracing()

    def test_researcher_basic(self):
        """Test basic researcher functionality."""
        researcher = create_researcher()
        result = researcher.run("Find information about Python")

        assert result.success
        assert "query" in result.output
        assert "findings" in result.output

    def test_researcher_with_llm(self):
        """Test researcher with LLM."""
        llm = MockLLM()
        researcher = create_researcher(llm)
        result = researcher.run("Research AI observability")

        assert result.success
        assert len(result.output["findings"]) > 0


class TestAnalystAgent:
    """Tests for the analyst agent."""

    def setup_method(self):
        """Set up tracing for tests."""
        init_tracing(service_name="test-analyst", use_batch_processor=False)

    def teardown_method(self):
        """Clean up."""
        shutdown_tracing()

    def test_analyst_basic(self):
        """Test basic analyst functionality."""
        analyst = create_analyst()
        result = analyst.run({"data": "test data"})

        assert result.success
        assert "analysis" in result.output
        assert "insights" in result.output
        assert "evaluation" in result.output

    def test_analyst_with_context(self):
        """Test analyst with context from other agents."""
        analyst = create_analyst()
        result = analyst.run({
            "task": "Analyze the data",
            "context": {
                "researcher": {
                    "findings": ["Finding 1", "Finding 2"],
                    "query": "test query",
                }
            }
        })

        assert result.success


class TestWriterAgent:
    """Tests for the writer agent."""

    def setup_method(self):
        """Set up tracing for tests."""
        init_tracing(service_name="test-writer", use_batch_processor=False)

    def teardown_method(self):
        """Clean up."""
        shutdown_tracing()

    def test_writer_basic(self):
        """Test basic writer functionality."""
        writer = create_writer()
        result = writer.run("Write a summary")

        assert result.success
        assert "content" in result.output
        assert "word_count" in result.output

    def test_writer_with_context(self):
        """Test writer with context from other agents."""
        llm = MockLLM()
        writer = create_writer(llm)

        result = writer.run({
            "task": "Write a report",
            "context": {
                "researcher": {
                    "findings": ["Key finding 1", "Key finding 2"],
                },
                "analyst": {
                    "insights": ["Insight A", "Insight B"],
                }
            }
        })

        assert result.success
        assert len(result.output["content"]) > 0


class TestOrchestratorAgent:
    """Tests for the orchestrator agent."""

    def setup_method(self):
        """Set up tracing for tests."""
        init_tracing(service_name="test-orchestrator", use_batch_processor=False)

    def teardown_method(self):
        """Clean up."""
        shutdown_tracing()

    def test_orchestrator_basic(self):
        """Test basic orchestrator functionality."""
        orchestrator = create_orchestrator()
        orchestrator.register_agent("researcher", create_researcher())
        orchestrator.register_agent("writer", create_writer())

        result = orchestrator.run("Research and write about Python")

        assert result.success
        assert "outputs" in result.output

    def test_orchestrator_with_all_agents(self):
        """Test orchestrator with all agent types."""
        llm = MockLLM()

        orchestrator = create_orchestrator(llm)
        orchestrator.register_agent("researcher", create_researcher(llm))
        orchestrator.register_agent("analyst", create_analyst(llm))
        orchestrator.register_agent("writer", create_writer(llm))

        result = orchestrator.run("Research, analyze, and summarize AI trends")

        assert result.success
        assert "researcher" in result.output.get("outputs", {})
        assert "analyst" in result.output.get("outputs", {})
        assert "writer" in result.output.get("outputs", {})

    def test_agent_registration(self):
        """Test agent registration."""
        orchestrator = create_orchestrator()

        researcher = create_researcher()
        orchestrator.register_agent("my-researcher", researcher)

        assert orchestrator.get_agent("my-researcher") is researcher
        assert orchestrator.get_agent("nonexistent") is None
