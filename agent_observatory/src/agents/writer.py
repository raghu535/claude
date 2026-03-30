"""Writer agent for content generation.

This agent generates text content based on inputs from
other agents or direct instructions.

Demonstrates:
- Content generation patterns
- Using context from multiple sources
- Output formatting
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any

from opentelemetry import trace

from src.llm.base import BaseLLM
from src.observability.tracer import get_tracer

from .base import BaseAgent, AgentConfig, AgentResult


class WriterAgent(BaseAgent[Any]):
    """Agent specialized in content creation.

    The writer:
    1. Receives content requirements
    2. Uses context from other agents (if available)
    3. Generates structured content
    4. Formats output appropriately

    Example:
        >>> writer = WriterAgent(llm=llm)
        >>> result = writer.run({
        ...     "task": "Write a summary",
        ...     "context": {"researcher": research_output}
        ... })
        >>> print(result.output["content"])
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm: Optional[BaseLLM] = None,
    ):
        """Initialize the writer agent.

        Args:
            config: Agent configuration
            llm: LLM for content generation
        """
        if config is None:
            config = AgentConfig(
                name="writer",
                description="Generates written content",
            )

        super().__init__(config, llm)
        self._tracer = get_tracer("writer")

    def _execute(self, input_data: Any) -> AgentResult:
        """Execute content generation.

        Args:
            input_data: Writing instructions and context

        Returns:
            AgentResult with generated content
        """
        # Parse input
        if isinstance(input_data, dict):
            task = input_data.get("task", "")
            context = input_data.get("context", {})
        else:
            task = str(input_data)
            context = {}

        # Gather context from other agents
        with self._tracer.start_as_current_span("writer.gather_context") as span:
            gathered = self._gather_context(context)
            span.set_attribute("context_sources", len(gathered))

        # Plan the content
        with self._tracer.start_as_current_span("writer.plan") as span:
            plan = self._plan_content(task, gathered)
            span.set_attribute("section_count", len(plan.get("sections", [])))

        # Generate content
        with self._tracer.start_as_current_span("writer.generate") as span:
            content = self._generate_content(task, gathered, plan)
            span.set_attribute("content_length", len(content))

        # Format output
        with self._tracer.start_as_current_span("writer.format") as span:
            formatted = self._format_content(content, plan)

        return AgentResult(
            success=True,
            output={
                "task": task,
                "content": formatted,
                "plan": plan,
                "word_count": len(formatted.split()),
            },
            metadata={"source": "writer"},
        )

    def _gather_context(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Gather and organize context from various sources.

        Args:
            context: Raw context from other agents

        Returns:
            Organized context
        """
        gathered = {
            "research": [],
            "analysis": [],
            "other": [],
        }

        for source, data in context.items():
            if "researcher" in source.lower():
                if isinstance(data, dict):
                    gathered["research"].append({
                        "source": source,
                        "findings": data.get("findings", []),
                        "query": data.get("query", ""),
                    })
                else:
                    gathered["research"].append({"source": source, "data": data})

            elif "analyst" in source.lower():
                if isinstance(data, dict):
                    gathered["analysis"].append({
                        "source": source,
                        "insights": data.get("insights", []),
                        "evaluation": data.get("evaluation", {}),
                    })
                else:
                    gathered["analysis"].append({"source": source, "data": data})
            else:
                gathered["other"].append({"source": source, "data": data})

        self._logger.debug(
            "Context gathered",
            research_items=len(gathered["research"]),
            analysis_items=len(gathered["analysis"]),
        )

        return gathered

    def _plan_content(
        self,
        task: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Plan the content structure.

        Args:
            task: Writing task
            context: Gathered context

        Returns:
            Content plan
        """
        # Determine content type based on task
        task_lower = task.lower()

        if "summary" in task_lower:
            content_type = "summary"
            sections = ["Overview", "Key Points", "Conclusion"]
        elif "report" in task_lower:
            content_type = "report"
            sections = ["Introduction", "Findings", "Analysis", "Recommendations"]
        elif "article" in task_lower or "write about" in task_lower:
            content_type = "article"
            sections = ["Introduction", "Main Content", "Conclusion"]
        else:
            content_type = "general"
            sections = ["Content"]

        plan = {
            "content_type": content_type,
            "sections": sections,
            "include_research": len(context.get("research", [])) > 0,
            "include_analysis": len(context.get("analysis", [])) > 0,
        }

        return plan

    def _generate_content(
        self,
        task: str,
        context: Dict[str, Any],
        plan: Dict[str, Any],
    ) -> str:
        """Generate the content.

        Args:
            task: Writing task
            context: Gathered context
            plan: Content plan

        Returns:
            Generated content
        """
        if self.llm:
            # Use LLM for generation
            return self._generate_with_llm(task, context, plan)
        else:
            # Generate template-based content
            return self._generate_template(task, context, plan)

    def _generate_with_llm(
        self,
        task: str,
        context: Dict[str, Any],
        plan: Dict[str, Any],
    ) -> str:
        """Generate content using LLM.

        Args:
            task: Writing task
            context: Gathered context
            plan: Content plan

        Returns:
            LLM-generated content
        """
        # Build context string
        context_str = ""
        if context.get("research"):
            findings = []
            for r in context["research"]:
                findings.extend(r.get("findings", []))
            if findings:
                context_str += f"Research findings:\n- " + "\n- ".join(findings[:5]) + "\n\n"

        if context.get("analysis"):
            insights = []
            for a in context["analysis"]:
                insights.extend(a.get("insights", []))
            if insights:
                context_str += f"Analysis insights:\n- " + "\n- ".join(insights[:5]) + "\n\n"

        prompt = f"""Write {plan['content_type']} content for the following task:

Task: {task}

{context_str}

Structure the content with these sections: {', '.join(plan['sections'])}

Write clear, well-organized content."""

        response = self.think(prompt)
        return response

    def _generate_template(
        self,
        task: str,
        context: Dict[str, Any],
        plan: Dict[str, Any],
    ) -> str:
        """Generate template-based content without LLM.

        Args:
            task: Writing task
            context: Gathered context
            plan: Content plan

        Returns:
            Template-based content
        """
        sections = []

        # Introduction
        sections.append(f"# {plan['content_type'].title()}: {task}\n")

        # Research section
        if plan.get("include_research") and context.get("research"):
            sections.append("## Research Findings\n")
            for r in context["research"]:
                for finding in r.get("findings", [])[:3]:
                    sections.append(f"- {finding}")
            sections.append("")

        # Analysis section
        if plan.get("include_analysis") and context.get("analysis"):
            sections.append("## Analysis\n")
            for a in context["analysis"]:
                for insight in a.get("insights", [])[:3]:
                    sections.append(f"- {insight}")
            sections.append("")

        # Conclusion
        sections.append("## Conclusion\n")
        sections.append(f"This {plan['content_type']} was generated based on the provided task and context.")

        return "\n".join(sections)

    def _format_content(self, content: str, plan: Dict[str, Any]) -> str:
        """Format the content for output.

        Args:
            content: Raw content
            plan: Content plan

        Returns:
            Formatted content
        """
        # Basic formatting/cleanup
        formatted = content.strip()

        # Ensure proper line spacing
        formatted = formatted.replace("\n\n\n", "\n\n")

        return formatted


def create_writer(llm: Optional[BaseLLM] = None) -> WriterAgent:
    """Create a writer agent.

    Args:
        llm: Optional LLM for content generation

    Returns:
        Configured WriterAgent
    """
    return WriterAgent(llm=llm)
