"""Analyst agent for data analysis and evaluation.

This agent processes information, identifies patterns,
and provides analytical insights.

Demonstrates:
- Processing outputs from other agents
- Analytical workflow patterns
- Structured output generation
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any

from opentelemetry import trace

from src.llm.base import BaseLLM
from src.observability.tracer import get_tracer

from .base import BaseAgent, AgentConfig, AgentResult


class AnalystAgent(BaseAgent[Any]):
    """Agent specialized in analysis and evaluation.

    The analyst:
    1. Receives data (raw or from other agents)
    2. Analyzes patterns and relationships
    3. Evaluates quality and relevance
    4. Produces structured insights

    Example:
        >>> analyst = AnalystAgent(llm=llm)
        >>> result = analyst.run(research_data)
        >>> print(result.output["insights"])
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm: Optional[BaseLLM] = None,
    ):
        """Initialize the analyst agent.

        Args:
            config: Agent configuration
            llm: LLM for advanced analysis
        """
        if config is None:
            config = AgentConfig(
                name="analyst",
                description="Analyzes data and provides insights",
            )

        super().__init__(config, llm)
        self._tracer = get_tracer("analyst")

    def _execute(self, input_data: Any) -> AgentResult:
        """Execute analysis on the input data.

        Args:
            input_data: Data to analyze (can be string, dict, or structured data)

        Returns:
            AgentResult with analysis
        """
        # Normalize input
        if isinstance(input_data, dict):
            if "context" in input_data:
                # Input from orchestrator with context from other agents
                data = input_data.get("context", {})
                task = input_data.get("task", "")
            else:
                data = input_data
                task = str(input_data)
        else:
            data = {"raw": input_data}
            task = str(input_data)

        # Analyze the data
        with self._tracer.start_as_current_span("analyst.analyze") as span:
            analysis = self._analyze_data(data)
            span.set_attribute("data_type", type(data).__name__)

        # Generate insights
        with self._tracer.start_as_current_span("analyst.generate_insights") as span:
            insights = self._generate_insights(task, data, analysis)
            span.set_attribute("insight_count", len(insights))

        # Evaluate quality
        with self._tracer.start_as_current_span("analyst.evaluate") as span:
            evaluation = self._evaluate(data, analysis)
            span.set_attribute("quality_score", evaluation.get("score", 0))

        return AgentResult(
            success=True,
            output={
                "task": task,
                "analysis": analysis,
                "insights": insights,
                "evaluation": evaluation,
            },
            metadata={"source": "analyst"},
        )

    def _analyze_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze the input data.

        Args:
            data: Data to analyze

        Returns:
            Analysis results
        """
        analysis = {
            "data_structure": self._analyze_structure(data),
            "key_elements": self._extract_key_elements(data),
            "patterns": self._find_patterns(data),
        }

        self._logger.debug(
            "Analysis completed",
            elements_found=len(analysis["key_elements"]),
        )

        return analysis

    def _analyze_structure(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze the structure of the data.

        Args:
            data: Data to analyze

        Returns:
            Structure analysis
        """
        def get_type_info(v):
            if isinstance(v, dict):
                return {"type": "dict", "keys": list(v.keys())}
            elif isinstance(v, list):
                return {"type": "list", "length": len(v)}
            else:
                return {"type": type(v).__name__}

        return {
            "top_level_keys": list(data.keys()) if isinstance(data, dict) else [],
            "types": {k: get_type_info(v) for k, v in data.items()} if isinstance(data, dict) else {},
        }

    def _extract_key_elements(self, data: Dict[str, Any]) -> List[str]:
        """Extract key elements from the data.

        Args:
            data: Data to analyze

        Returns:
            List of key elements/terms
        """
        elements = []

        def extract_strings(obj, depth=0):
            if depth > 3:
                return
            if isinstance(obj, str):
                # Extract words from string
                words = [w for w in obj.split() if len(w) > 4]
                elements.extend(words[:5])
            elif isinstance(obj, dict):
                for v in obj.values():
                    extract_strings(v, depth + 1)
            elif isinstance(obj, list):
                for item in obj[:5]:
                    extract_strings(item, depth + 1)

        extract_strings(data)
        return list(set(elements))[:10]

    def _find_patterns(self, data: Dict[str, Any]) -> List[str]:
        """Find patterns in the data.

        Args:
            data: Data to analyze

        Returns:
            List of identified patterns
        """
        patterns = []

        # Check for research data from researcher agent
        if "researcher" in data:
            researcher_data = data["researcher"]
            if isinstance(researcher_data, dict):
                if researcher_data.get("findings"):
                    patterns.append("Contains research findings")
                if researcher_data.get("search_results"):
                    patterns.append(f"Contains {len(researcher_data['search_results'])} search results")

        # Check for structured data
        if any(isinstance(v, list) for v in data.values() if isinstance(data, dict)):
            patterns.append("Contains list data")

        if any(isinstance(v, dict) for v in data.values() if isinstance(data, dict)):
            patterns.append("Contains nested structures")

        return patterns or ["General unstructured data"]

    def _generate_insights(
        self,
        task: str,
        data: Dict[str, Any],
        analysis: Dict[str, Any],
    ) -> List[str]:
        """Generate insights from the analysis.

        Args:
            task: Original task
            data: Input data
            analysis: Analysis results

        Returns:
            List of insights
        """
        if self.llm:
            # Use LLM for insight generation
            prompt = f"""Based on this analysis of data for the task "{task}":

Structure: {analysis['data_structure']}
Key Elements: {analysis['key_elements']}
Patterns: {analysis['patterns']}

Generate 3-5 actionable insights."""

            response = self.think(prompt)
            insights = [
                line.strip().lstrip("- •0123456789.")
                for line in response.split("\n")
                if line.strip() and len(line.strip()) > 10
            ][:5]
        else:
            # Generate simple insights
            insights = [
                f"Data contains {len(analysis['key_elements'])} key elements",
                f"Identified patterns: {', '.join(analysis['patterns'][:2])}",
                "Data is structured and suitable for further processing",
            ]

        return insights

    def _evaluate(
        self,
        data: Dict[str, Any],
        analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluate the quality and completeness of the data.

        Args:
            data: Input data
            analysis: Analysis results

        Returns:
            Evaluation results
        """
        # Simple scoring based on data completeness
        score = 0

        if analysis["key_elements"]:
            score += 30

        if analysis["patterns"]:
            score += 30

        if isinstance(data, dict) and len(data) > 0:
            score += 20

        if "findings" in str(data) or "results" in str(data):
            score += 20

        return {
            "score": score,
            "completeness": "high" if score > 70 else "medium" if score > 40 else "low",
            "recommendations": [
                "Consider adding more context" if score < 50 else "Data is sufficient for processing"
            ],
        }


def create_analyst(llm: Optional[BaseLLM] = None) -> AnalystAgent:
    """Create an analyst agent.

    Args:
        llm: Optional LLM for advanced analysis

    Returns:
        Configured AnalystAgent
    """
    return AnalystAgent(llm=llm)
