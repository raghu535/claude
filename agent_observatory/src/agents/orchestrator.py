"""Orchestrator agent that coordinates other agents.

The orchestrator is the central coordinator in a multi-agent system.
It breaks down tasks, delegates to specialized agents, and combines
their outputs into a final result.

This demonstrates:
- Parent-child span relationships in distributed tracing
- Context propagation between agents
- Multi-agent coordination patterns
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Type

from opentelemetry import trace

from src.llm.base import BaseLLM
from src.observability.tracer import get_tracer

from .base import BaseAgent, AgentConfig, AgentResult


@dataclass
class TaskStep:
    """A step in the task execution plan.

    Attributes:
        agent_name: Name of agent to execute this step
        input_data: Input for the agent
        depends_on: Names of steps this depends on
    """
    agent_name: str
    input_data: Any
    depends_on: List[str] = field(default_factory=list)


@dataclass
class TaskPlan:
    """Plan for executing a complex task.

    Attributes:
        task_description: Original task description
        steps: Ordered list of steps to execute
    """
    task_description: str
    steps: List[TaskStep] = field(default_factory=list)


class OrchestratorAgent(BaseAgent[str]):
    """Orchestrator that coordinates multiple specialized agents.

    The orchestrator:
    1. Receives a high-level task
    2. Plans the execution (which agents, what order)
    3. Delegates to specialized agents
    4. Combines outputs into final result

    All coordination is fully traced - you can see the entire
    multi-agent workflow in your observability dashboard.

    Example:
        >>> orchestrator = OrchestratorAgent(
        ...     config=AgentConfig(name="orchestrator"),
        ...     llm=llm,
        ... )
        >>> orchestrator.register_agent("researcher", researcher_agent)
        >>> orchestrator.register_agent("analyst", analyst_agent)
        >>> orchestrator.register_agent("writer", writer_agent)
        >>>
        >>> result = orchestrator.run("Research and write about AI")
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm: Optional[BaseLLM] = None,
    ):
        """Initialize the orchestrator.

        Args:
            config: Agent configuration
            llm: LLM for planning (optional - can use simple routing)
        """
        if config is None:
            config = AgentConfig(
                name="orchestrator",
                description="Coordinates specialized agents to complete complex tasks",
            )

        super().__init__(config, llm)

        self._agents: Dict[str, BaseAgent] = {}
        self._tracer = get_tracer("orchestrator")

    def register_agent(self, name: str, agent: BaseAgent) -> None:
        """Register a specialized agent.

        Args:
            name: Name to register the agent under
            agent: The agent instance
        """
        self._agents[name] = agent
        self._logger.info(
            "Agent registered",
            agent_name=name,
            agent_type=type(agent).__name__,
        )

    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """Get a registered agent by name.

        Args:
            name: Agent name

        Returns:
            The agent, or None if not found
        """
        return self._agents.get(name)

    def _execute(self, input_data: str) -> AgentResult:
        """Execute the orchestration.

        Args:
            input_data: Task description

        Returns:
            AgentResult with combined output
        """
        # Create execution plan
        with self._tracer.start_as_current_span("orchestrator.plan") as plan_span:
            plan = self._create_plan(input_data)
            plan_span.set_attribute("step_count", len(plan.steps))

        if not plan.steps:
            return AgentResult(
                success=False,
                output=None,
                error="Could not create execution plan",
            )

        # Execute the plan
        with self._tracer.start_as_current_span("orchestrator.execute") as exec_span:
            results = self._execute_plan(plan)
            exec_span.set_attribute("results_count", len(results))

        # Combine results
        with self._tracer.start_as_current_span("orchestrator.combine") as combine_span:
            final_output = self._combine_results(plan, results)
            combine_span.set_attribute("output_length", len(str(final_output)))

        return AgentResult(
            success=True,
            output=final_output,
            metadata={
                "plan": plan,
                "step_results": results,
            }
        )

    def _create_plan(self, task: str) -> TaskPlan:
        """Create an execution plan for the task.

        This can use LLM-based planning or simple rule-based routing.

        Args:
            task: Task description

        Returns:
            TaskPlan with steps
        """
        task_lower = task.lower()

        # Simple rule-based planning for demo
        # In a real system, you might use LLM for complex planning
        steps = []

        # Check for research needs
        if any(kw in task_lower for kw in ["research", "find", "search", "look up"]):
            if "researcher" in self._agents:
                steps.append(TaskStep(
                    agent_name="researcher",
                    input_data=task,
                ))

        # Check for analysis needs
        if any(kw in task_lower for kw in ["analyze", "analysis", "examine", "evaluate"]):
            if "analyst" in self._agents:
                steps.append(TaskStep(
                    agent_name="analyst",
                    input_data=task,
                    depends_on=["researcher"] if "researcher" in [s.agent_name for s in steps] else [],
                ))

        # Check for writing needs
        if any(kw in task_lower for kw in ["write", "create", "compose", "draft", "summarize"]):
            if "writer" in self._agents:
                deps = [s.agent_name for s in steps]
                steps.append(TaskStep(
                    agent_name="writer",
                    input_data=task,
                    depends_on=deps,
                ))

        # If no specific agents matched, try all in sequence
        if not steps:
            for name in self._agents:
                steps.append(TaskStep(agent_name=name, input_data=task))

        self._logger.info(
            "Plan created",
            task=task[:100],
            steps=[s.agent_name for s in steps],
        )

        return TaskPlan(task_description=task, steps=steps)

    def _execute_plan(self, plan: TaskPlan) -> Dict[str, AgentResult]:
        """Execute the steps in the plan.

        Args:
            plan: The execution plan

        Returns:
            Dict mapping agent names to their results
        """
        results: Dict[str, AgentResult] = {}

        for step in plan.steps:
            # Check dependencies
            for dep in step.depends_on:
                if dep in results and not results[dep].success:
                    self._logger.warning(
                        "Skipping step due to failed dependency",
                        step=step.agent_name,
                        failed_dep=dep,
                    )
                    continue

            # Get the agent
            agent = self._agents.get(step.agent_name)
            if not agent:
                self._logger.error(
                    "Agent not found",
                    agent_name=step.agent_name,
                )
                continue

            # Prepare input (include results from dependencies)
            input_data = step.input_data
            if step.depends_on:
                dep_outputs = {
                    dep: results[dep].output
                    for dep in step.depends_on
                    if dep in results and results[dep].success
                }
                if dep_outputs:
                    input_data = {
                        "task": step.input_data,
                        "context": dep_outputs,
                    }

            # Execute the step
            self._logger.info(
                "Executing step",
                agent=step.agent_name,
            )

            result = self.call_agent(agent, input_data)
            results[step.agent_name] = result

            self._logger.info(
                "Step completed",
                agent=step.agent_name,
                success=result.success,
            )

        return results

    def _combine_results(
        self,
        plan: TaskPlan,
        results: Dict[str, AgentResult],
    ) -> Dict[str, Any]:
        """Combine results from all agents.

        Args:
            plan: The execution plan
            results: Results from each agent

        Returns:
            Combined output
        """
        combined = {
            "task": plan.task_description,
            "agents_used": list(results.keys()),
            "outputs": {},
        }

        for agent_name, result in results.items():
            combined["outputs"][agent_name] = {
                "success": result.success,
                "output": result.output,
                "error": result.error,
            }

        # If we have a writer agent, its output is the primary output
        if "writer" in results and results["writer"].success:
            combined["final_output"] = results["writer"].output
        else:
            # Otherwise combine all outputs
            combined["final_output"] = "\n\n".join(
                str(r.output) for r in results.values() if r.success
            )

        return combined


def create_orchestrator(llm: Optional[BaseLLM] = None) -> OrchestratorAgent:
    """Create a basic orchestrator agent.

    Args:
        llm: Optional LLM for planning

    Returns:
        Configured OrchestratorAgent
    """
    return OrchestratorAgent(llm=llm)
