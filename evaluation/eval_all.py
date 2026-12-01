import sys
from pathlib import Path
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    GEval,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.metrics.argument_correctness import ArgumentCorrectnessTemplate
from deepeval.metrics.task_completion import TaskCompletionTemplate
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams
from langchain.messages import AIMessage, ToolMessage

from dataset import dataset
from model import eval_model

SUCCESSFUL_TASK_DESCRIPTION = """
If the username is missing, ask the user to provide it.
For a refund request, identify the customer and the requested purchases, and
check that each purchase is no more than 30 days old and is not in the future.
Refund only the eligible items requested by the user and explain any exclusions.
If the customer cannot be found or no items qualify, explain why no ticket was issued.
Once the necessary information is available, tell the user whether a refund
ticket was issued and its amount, or explain why no refund was issued.
For an information-only request, answer the question without issuing a ticket.
"""


class RefundArgumentCorrectnessTemplate(ArgumentCorrectnessTemplate):
    @staticmethod
    def generate_verdicts(input: str, stringified_tools_called: list[ToolCall]) -> str:
        return f"""
Check each tool's arguments using the user's request and the results of earlier calls.
- get_user_purchase_history takes one argument named "user". Its value is the username provided
  by the customer. A "user not found" result does not make the argument incorrect.
- get_current_date takes no arguments. Empty arguments are correct for this tool.
- calculate_refund_amount takes the username and the eligible requested items. An item qualifies
  if the user purchased it no more than 30 days ago and the purchase date is in the past or today.
- raise_refund_ticket takes only the username and refund amount. Check the amount against the
  eligible purchases and the calculator's result.

Return a JSON object with a "verdicts" list in call order. Each entry must have a "verdict"
of "yes" or "no", and a "reason" if the verdict is "no".

User request: {input}
Tool calls and results: {stringified_tools_called}
"""


class RefundTaskCompletionTemplate(TaskCompletionTemplate):
    @staticmethod
    def generate_verdict(task: str, actual_outcome: str) -> str:
        return TaskCompletionTemplate.generate_verdict(
            task=f"User request: {task}\n\nCompletion rules:\n{SUCCESSFUL_TASK_DESCRIPTION}",
            actual_outcome=actual_outcome,
        )


def build_metrics():
    """Configure the threshold and evaluator model used by each metric."""
    trace_metrics = [
        TaskCompletionMetric(
            threshold=0.8,
            model=eval_model,
            include_reason=True,
            evaluation_template=RefundTaskCompletionTemplate,
        ),
        StepEfficiencyMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
        PlanQualityMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
        PlanAdherenceMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
    ]
    single_turn_metrics = [
        ArgumentCorrectnessMetric(
            threshold=None,
            model=eval_model,
            include_reason=True,
            evaluation_template=RefundArgumentCorrectnessTemplate,
        ),
        ToolCorrectnessMetric(
            threshold=0.9,
            model=eval_model,
            include_reason=True,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
        ),
        GEval(
            name="Answer Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=[
                "Check that the actual output and expected output have the same logical conclusion about the user's request.",
                "For an information-only request, a direct answer is sufficient. Saying that no refund was issued is optional.",
            ],
            threshold=0.8,
            model=eval_model,
            verbose_mode=True,
        ),
    ]
    return trace_metrics, single_turn_metrics


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
    from agent import agent

    trace_metrics, single_turn_metrics = build_metrics()
    cache_config = CacheConfig(use_cache=False, write_cache=False)  # we wanna use fresh scores every time in our eval -> improve -> eval workflow
    display_config = DisplayConfig(inspect_after_run=False)  # turns off that view-interactive-result prompt after each metric for uninterrupted script execution
    test_cases = []

    # Evaluation of the 4 trace metrics
    for golden in dataset.evals_iterator(
        metrics=trace_metrics,
        cache_config=cache_config,
        display_config=display_config,
    ):
        response = agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                "configurable": {"thread_id": str(uuid4())},
                "callbacks": [CallbackHandler()],
            },
        )


        # Match each tool's result to its call before building the test case.
        messages = response["messages"]
        tool_outputs = {
            message.tool_call_id: message.content
            for message in messages
            if isinstance(message, ToolMessage)
        }
        tools_called = []
        for message in messages:
            if not isinstance(message, AIMessage):
                continue
            for tool_call in message.tool_calls:
                call_id = tool_call["id"]
                tools_called.append(
                    ToolCall(
                        name=tool_call["name"],
                        input_parameters=tool_call["args"],
                        output=tool_outputs.get(call_id) if call_id is not None else None,
                    )
                )

        # Reuse the same response as obtained during trace metrics evaluation
        test_cases.append(
            LLMTestCase(
                input=golden.input,
                actual_output=response["structured_response"].response,
                expected_output=golden.expected_output,
                tools_called=tools_called,
                expected_tools=golden.expected_tools,
            )
        )

    evaluate(
        test_cases=test_cases,
        metrics=single_turn_metrics,
        cache_config=cache_config,
        display_config=display_config,
    )
    print(f"\nCompleted all 7 metrics for {len(test_cases)} test cases.")


if __name__ == "__main__":
    main()
