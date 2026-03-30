"""Search tool with simulated web search.

This tool demonstrates tracing of external service calls.
In production, you'd replace the simulation with a real search API.
"""

from __future__ import annotations

import time
import random
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

from opentelemetry import trace

from .base import BaseTool, ToolSchema, ToolResult, register_tool


@dataclass
class SearchQuery:
    """Input for the search tool.

    Attributes:
        query: The search query
        max_results: Maximum results to return
        filter_domain: Optional domain filter
    """
    query: str
    max_results: int = 5
    filter_domain: Optional[str] = None


@dataclass
class SearchResult:
    """A single search result.

    Attributes:
        title: Result title
        url: Result URL
        snippet: Text snippet
        score: Relevance score (0-1)
    """
    title: str
    url: str
    snippet: str
    score: float


class SearchTool(BaseTool[SearchQuery, List[SearchResult]]):
    """Simulated search tool with full tracing.

    Demonstrates:
    - Tracing external API calls
    - Handling latency simulation
    - Structured result types

    In production, replace _invoke with real API calls to:
    - Google Custom Search API
    - Bing Search API
    - DuckDuckGo API
    - etc.

    Example:
        >>> tool = SearchTool()
        >>> query = SearchQuery(query="Python async programming")
        >>> result = tool.invoke(query)
        >>> for r in result.output:
        ...     print(f"{r.title}: {r.snippet[:50]}...")
    """

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name="search",
            description="Search the web for information",
            parameters={
                "query": "The search query string",
                "max_results": "Maximum number of results (default: 5)",
                "filter_domain": "Optional domain to filter results",
            },
            returns="List of search results with title, URL, and snippet",
        )

    def _invoke(self, input_data: SearchQuery) -> ToolResult:
        """Perform the search.

        Args:
            input_data: Search query

        Returns:
            ToolResult with list of SearchResult
        """
        # Handle string input
        if isinstance(input_data, str):
            input_data = SearchQuery(query=input_data)

        tracer = trace.get_tracer("search-tool")

        # Simulate API call with span
        with tracer.start_as_current_span("search.api_call") as span:
            span.set_attribute("search.query", input_data.query)
            span.set_attribute("search.max_results", input_data.max_results)

            # Simulate network latency
            latency = random.uniform(0.1, 0.3)
            time.sleep(latency)

            # Generate simulated results
            results = self._generate_results(input_data)

            span.set_attribute("search.result_count", len(results))
            span.set_attribute("search.latency_ms", latency * 1000)

        return ToolResult(
            success=True,
            output=results,
            metadata={
                "query": input_data.query,
                "result_count": len(results),
                "simulated": True,
            },
        )

    def _generate_results(self, query: SearchQuery) -> List[SearchResult]:
        """Generate simulated search results.

        Args:
            query: The search query

        Returns:
            List of simulated results
        """
        keywords = query.query.lower().split()[:3]
        keyword_str = " ".join(keywords)

        templates = [
            {
                "title": f"Complete Guide to {keyword_str.title()}",
                "snippet": f"Learn everything about {keyword_str} with our comprehensive guide. Covers basics to advanced topics.",
            },
            {
                "title": f"{keyword_str.title()} - Official Documentation",
                "snippet": f"Official documentation for {keyword_str}. Installation, configuration, and API reference.",
            },
            {
                "title": f"Best Practices for {keyword_str.title()}",
                "snippet": f"Industry best practices and patterns for working with {keyword_str} in production.",
            },
            {
                "title": f"{keyword_str.title()} Tutorial for Beginners",
                "snippet": f"Step-by-step tutorial to get started with {keyword_str}. Perfect for newcomers.",
            },
            {
                "title": f"Advanced {keyword_str.title()} Techniques",
                "snippet": f"Deep dive into advanced {keyword_str} concepts and techniques for experienced users.",
            },
        ]

        results = []
        for i, template in enumerate(templates[:query.max_results]):
            results.append(SearchResult(
                title=template["title"],
                url=f"https://example.com/{keyword_str.replace(' ', '-')}/{i+1}",
                snippet=template["snippet"],
                score=round(0.95 - (i * 0.1), 2),
            ))

        return results


def create_search_tool() -> SearchTool:
    """Create and register a search tool.

    Returns:
        Configured SearchTool
    """
    tool = SearchTool()
    register_tool(tool)
    return tool
