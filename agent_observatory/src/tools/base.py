"""Base tool interface with automatic tracing.

Tools are discrete capabilities that agents can use.
Each tool invocation is automatically traced and measured.

Key concepts:
- Tools are self-describing (name, description, schema)
- Every invocation creates a span
- Tool failures are captured with context
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, TypeVar, Generic

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from src.observability.tracer import get_tracer
from src.observability.metrics import get_agent_metrics
from src.observability.logger import get_logger


@dataclass
class ToolResult:
    """Result from a tool invocation.

    Attributes:
        success: Whether the tool executed successfully
        output: The tool's output (type depends on tool)
        error: Error message if failed
        metadata: Additional metadata about the execution
    """
    success: bool
    output: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.success


@dataclass
class ToolSchema:
    """Schema describing a tool's interface.

    Attributes:
        name: Tool name
        description: What the tool does
        parameters: Dict of parameter names to descriptions
        returns: Description of return value
    """
    name: str
    description: str
    parameters: Dict[str, str] = field(default_factory=dict)
    returns: str = ""


T = TypeVar("T")
R = TypeVar("R")


class BaseTool(ABC, Generic[T, R]):
    """Abstract base class for all tools.

    Tools are capabilities that agents can invoke. Each tool
    has automatic observability:
    - Spans for each invocation
    - Latency metrics
    - Error tracking

    Subclasses must implement:
    - schema: Describe the tool
    - _invoke(): The actual tool logic

    Example:
        >>> class MyTool(BaseTool[str, dict]):
        ...     @property
        ...     def schema(self) -> ToolSchema:
        ...         return ToolSchema(
        ...             name="my-tool",
        ...             description="Does something useful",
        ...             parameters={"query": "The query string"},
        ...         )
        ...
        ...     def _invoke(self, input_data: str) -> ToolResult:
        ...         result = do_something(input_data)
        ...         return ToolResult(success=True, output=result)
        ...
        >>> tool = MyTool()
        >>> result = tool.invoke("hello")
    """

    def __init__(self):
        """Initialize the tool with observability."""
        self._tracer = get_tracer(f"tool.{self.name}")
        self._metrics = get_agent_metrics(f"tool.{self.name}")
        self._logger = get_logger(f"tool.{self.name}")

    @property
    @abstractmethod
    def schema(self) -> ToolSchema:
        """Get the tool's schema. Override in subclasses."""
        pass

    @property
    def name(self) -> str:
        """Get the tool's name."""
        return self.schema.name

    @property
    def description(self) -> str:
        """Get the tool's description."""
        return self.schema.description

    def invoke(self, input_data: T) -> ToolResult:
        """Invoke the tool with full observability.

        This wraps _invoke() with tracing, metrics, and logging.

        Args:
            input_data: Input for the tool

        Returns:
            ToolResult with output or error
        """
        with self._tracer.start_as_current_span(
            f"tool.{self.name}",
            kind=SpanKind.INTERNAL,
        ) as span:
            span.set_attribute("tool.name", self.name)

            self._logger.debug(
                "Tool invoked",
                tool=self.name,
            )

            start_time = time.perf_counter()

            try:
                result = self._invoke(input_data)

                span.set_attribute("tool.success", result.success)

                if not result.success:
                    span.set_attribute("tool.error", result.error or "Unknown error")

                return result

            except Exception as e:
                span.record_exception(e)
                self._logger.error(
                    "Tool failed",
                    tool=self.name,
                    error=str(e),
                )

                return ToolResult(
                    success=False,
                    output=None,
                    error=str(e),
                )

            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000

                self._metrics.record_tool_call(
                    tool_name=self.name,
                    latency_ms=elapsed_ms,
                    success=result.success if 'result' in dir() else False,
                )

                self._logger.debug(
                    "Tool completed",
                    tool=self.name,
                    latency_ms=round(elapsed_ms, 2),
                )

    @abstractmethod
    def _invoke(self, input_data: T) -> ToolResult:
        """Execute the tool's logic. Override in subclasses.

        Args:
            input_data: Input for the tool

        Returns:
            ToolResult with output or error
        """
        pass

    async def ainvoke(self, input_data: T) -> ToolResult:
        """Async version of invoke.

        Default implementation calls sync version.
        Override for true async support.
        """
        return self.invoke(input_data)

    def to_dict(self) -> Dict[str, Any]:
        """Convert tool schema to dictionary.

        Useful for serialization or LLM function calling.
        """
        return {
            "name": self.schema.name,
            "description": self.schema.description,
            "parameters": self.schema.parameters,
            "returns": self.schema.returns,
        }


class ToolRegistry:
    """Registry of available tools.

    Use this to manage tools that agents can access.

    Example:
        >>> registry = ToolRegistry()
        >>> registry.register(SearchTool())
        >>> registry.register(CalculatorTool())
        >>>
        >>> tool = registry.get("search")
        >>> result = tool.invoke("query")
    """

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool.

        Args:
            tool: The tool to register
        """
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[BaseTool]:
        """Get a tool by name.

        Args:
            name: Tool name

        Returns:
            The tool, or None if not found
        """
        return self._tools.get(name)

    def list_tools(self) -> list[ToolSchema]:
        """List all registered tools.

        Returns:
            List of tool schemas
        """
        return [tool.schema for tool in self._tools.values()]

    def invoke(self, name: str, input_data: Any) -> ToolResult:
        """Invoke a tool by name.

        Args:
            name: Tool name
            input_data: Input for the tool

        Returns:
            ToolResult from the tool

        Raises:
            ValueError: If tool not found
        """
        tool = self.get(name)
        if not tool:
            return ToolResult(
                success=False,
                output=None,
                error=f"Tool '{name}' not found",
            )
        return tool.invoke(input_data)


# Global registry instance
_global_registry = ToolRegistry()


def register_tool(tool: BaseTool) -> None:
    """Register a tool in the global registry."""
    _global_registry.register(tool)


def get_tool(name: str) -> Optional[BaseTool]:
    """Get a tool from the global registry."""
    return _global_registry.get(name)


def invoke_tool(name: str, input_data: Any) -> ToolResult:
    """Invoke a tool from the global registry."""
    return _global_registry.invoke(name, input_data)
