"""Researcher agent for information gathering.

This agent simulates research activities like web search,
document retrieval, and information extraction.

Demonstrates:
- Tool usage within an agent
- Tracing of external service calls
- Research workflow patterns
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any

from opentelemetry import trace

from src.llm.base import BaseLLM
from src.observability.tracer import get_tracer

from .base import BaseAgent, AgentConfig, AgentResult


class ResearcherAgent(BaseAgent[str]):
    """Agent specialized in research and information gathering.

    The researcher:
    1. Parses the research query
    2. Performs searches (simulated or via tools)
    3. Extracts relevant information
    4. Returns structured findings

    Example:
        >>> researcher = ResearcherAgent(llm=llm)
        >>> result = researcher.run("Find information about Python async")
        >>> print(result.output["findings"])
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm: Optional[BaseLLM] = None,
    ):
        """Initialize the researcher agent.

        Args:
            config: Agent configuration
            llm: LLM for query understanding and synthesis
        """
        if config is None:
            config = AgentConfig(
                name="researcher",
                description="Researches topics and gathers information",
            )

        super().__init__(config, llm)
        self._tracer = get_tracer("researcher")

    def _execute(self, input_data: str) -> AgentResult:
        """Execute research for the given query.

        Args:
            input_data: Research query or topic

        Returns:
            AgentResult with research findings
        """
        # Handle dict input (from orchestrator with context)
        if isinstance(input_data, dict):
            query = input_data.get("task", str(input_data))
        else:
            query = input_data

        # Parse the query
        with self._tracer.start_as_current_span("researcher.parse_query") as span:
            parsed = self._parse_query(query)
            span.set_attribute("query_type", parsed.get("type", "general"))

        # Perform research
        with self._tracer.start_as_current_span("researcher.search") as span:
            search_results = self._perform_search(parsed)
            span.set_attribute("result_count", len(search_results))

        # Synthesize findings
        with self._tracer.start_as_current_span("researcher.synthesize") as span:
            findings = self._synthesize_findings(query, search_results)
            span.set_attribute("finding_count", len(findings))

        return AgentResult(
            success=True,
            output={
                "query": query,
                "parsed_query": parsed,
                "search_results": search_results,
                "findings": findings,
            },
            metadata={"source": "researcher"},
        )

    def _parse_query(self, query: str) -> Dict[str, Any]:
        """Parse and understand the research query.

        Args:
            query: Raw query string

        Returns:
            Parsed query structure
        """
        # Simple keyword extraction
        keywords = [w.lower() for w in query.split() if len(w) > 3]

        # Determine query type
        query_lower = query.lower()
        if any(kw in query_lower for kw in ["how", "why", "what"]):
            query_type = "explanatory"
        elif any(kw in query_lower for kw in ["compare", "difference", "vs"]):
            query_type = "comparative"
        elif any(kw in query_lower for kw in ["list", "examples", "types"]):
            query_type = "enumerative"
        else:
            query_type = "general"

        self._logger.debug(
            "Query parsed",
            query_type=query_type,
            keywords=keywords[:5],
        )

        return {
            "original": query,
            "type": query_type,
            "keywords": keywords,
        }

    def _perform_search(self, parsed_query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform the search (simulated).

        In a real implementation, this would call search APIs or tools.

        Args:
            parsed_query: Parsed query structure

        Returns:
            List of search results
        """
        # Simulate search results
        # In reality, you'd use a search tool here
        keywords = parsed_query.get("keywords", [])
        query = parsed_query.get("original", "")

        results = [
            {
                "title": f"Result 1: Overview of {' '.join(keywords[:2])}",
                "snippet": f"This document provides a comprehensive overview of the topic: {query[:50]}...",
                "relevance": 0.95,
                "source": "simulated_search",
            },
            {
                "title": f"Result 2: Deep dive into {keywords[0] if keywords else 'topic'}",
                "snippet": "An in-depth analysis with examples and best practices.",
                "relevance": 0.87,
                "source": "simulated_search",
            },
            {
                "title": f"Result 3: Practical guide",
                "snippet": "Step-by-step instructions and real-world applications.",
                "relevance": 0.82,
                "source": "simulated_search",
            },
        ]

        self._logger.info(
            "Search completed",
            result_count=len(results),
        )

        return results

    def _synthesize_findings(
        self,
        query: str,
        search_results: List[Dict[str, Any]],
    ) -> List[str]:
        """Synthesize findings from search results.

        If an LLM is available, use it to generate a synthesis.
        Otherwise, extract key points.

        Args:
            query: Original query
            search_results: Search results to synthesize

        Returns:
            List of findings/key points
        """
        if self.llm:
            # Use LLM to synthesize
            prompt = f"""Based on these search results for the query "{query}":

{chr(10).join(f"- {r['title']}: {r['snippet']}" for r in search_results)}

Provide 3-5 key findings as a list."""

            response = self.think(prompt)
            # Simple parsing of response into list
            findings = [
                line.strip().lstrip("- •")
                for line in response.split("\n")
                if line.strip() and not line.strip().startswith("#")
            ][:5]
        else:
            # Simple extraction without LLM
            findings = [
                f"Found information about: {r['title']}"
                for r in search_results
            ]

        return findings


def create_researcher(llm: Optional[BaseLLM] = None) -> ResearcherAgent:
    """Create a researcher agent.

    Args:
        llm: Optional LLM for synthesis

    Returns:
        Configured ResearcherAgent
    """
    return ResearcherAgent(llm=llm)
