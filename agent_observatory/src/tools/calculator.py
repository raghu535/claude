"""Calculator tool for mathematical operations.

A simple tool that demonstrates basic tool patterns
and safe expression evaluation.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Optional, Union

from opentelemetry import trace

from .base import BaseTool, ToolSchema, ToolResult, register_tool


@dataclass
class CalculatorInput:
    """Input for the calculator tool.

    Attributes:
        expression: Mathematical expression to evaluate
    """
    expression: str


class CalculatorTool(BaseTool[CalculatorInput, float]):
    """Calculator tool for safe mathematical evaluation.

    Supports:
    - Basic arithmetic: +, -, *, /
    - Exponentiation: **
    - Parentheses for grouping
    - Comparison operators: <, >, ==, !=

    Security: Uses AST parsing for safe evaluation,
    not eval(), to prevent code injection.

    Example:
        >>> calc = CalculatorTool()
        >>> result = calc.invoke(CalculatorInput(expression="2 + 2 * 3"))
        >>> print(result.output)  # 8
    """

    # Allowed operators for safe evaluation
    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
    }

    COMPARISONS = {
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
    }

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name="calculator",
            description="Evaluate mathematical expressions safely",
            parameters={
                "expression": "Mathematical expression (e.g., '2 + 2 * 3')",
            },
            returns="Numerical result of the expression",
        )

    def _invoke(self, input_data: CalculatorInput) -> ToolResult:
        """Evaluate the mathematical expression.

        Args:
            input_data: Calculator input with expression

        Returns:
            ToolResult with numerical output
        """
        # Handle string input
        if isinstance(input_data, str):
            input_data = CalculatorInput(expression=input_data)

        tracer = trace.get_tracer("calculator-tool")

        with tracer.start_as_current_span("calculator.evaluate") as span:
            span.set_attribute("expression", input_data.expression)

            try:
                # Parse and evaluate safely
                result = self._safe_eval(input_data.expression)

                span.set_attribute("result", float(result))

                return ToolResult(
                    success=True,
                    output=result,
                    metadata={"expression": input_data.expression},
                )

            except ValueError as e:
                span.set_attribute("error", str(e))
                return ToolResult(
                    success=False,
                    output=None,
                    error=str(e),
                )

            except Exception as e:
                span.set_attribute("error", str(e))
                return ToolResult(
                    success=False,
                    output=None,
                    error=f"Evaluation failed: {e}",
                )

    def _safe_eval(self, expression: str) -> Union[float, int, bool]:
        """Safely evaluate a mathematical expression.

        Uses AST parsing to prevent code injection.

        Args:
            expression: The expression to evaluate

        Returns:
            The result

        Raises:
            ValueError: If expression is invalid or unsafe
        """
        try:
            tree = ast.parse(expression, mode='eval')
        except SyntaxError as e:
            raise ValueError(f"Invalid expression syntax: {e}")

        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.AST) -> Union[float, int, bool]:
        """Evaluate an AST node recursively.

        Args:
            node: AST node to evaluate

        Returns:
            The result

        Raises:
            ValueError: If node type is not allowed
        """
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant type: {type(node.value)}")

        elif isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op = self.OPERATORS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return op(left, right)

        elif isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            op = self.OPERATORS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return op(operand)

        elif isinstance(node, ast.Compare):
            left = self._eval_node(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                right = self._eval_node(comparator)
                op_func = self.COMPARISONS.get(type(op))
                if op_func is None:
                    raise ValueError(f"Unsupported comparison: {type(op).__name__}")
                if not op_func(left, right):
                    return False
                left = right
            return True

        else:
            raise ValueError(f"Unsupported expression type: {type(node).__name__}")


def create_calculator_tool() -> CalculatorTool:
    """Create and register a calculator tool.

    Returns:
        Configured CalculatorTool
    """
    tool = CalculatorTool()
    register_tool(tool)
    return tool
