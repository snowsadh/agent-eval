import sys
from pathlib import Path
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import ArgumentCorrectnessMetric
from deepeval.metrics.argument_correctness import ArgumentCorrectnessTemplate
from deepeval.test_case import LLMTestCase, ToolCall
from langchain.messages import AIMessage, ToolMessage

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
from dataset import dataset
from model import eval_model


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


test_cases = []
for golden in dataset.goldens:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config={
            "configurable": {"thread_id": str(uuid4())},
            "callbacks": [CallbackHandler()]
        },
    )

    actual_output = response["structured_response"].response
    messages = response["messages"]
    # A call and its result share the same ID.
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

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        tools_called=tools_called,
    )
    test_cases.append(test_case)

metrics = [ArgumentCorrectnessMetric(
    model=eval_model,
    threshold=None,
    include_reason=True,
    evaluation_template=RefundArgumentCorrectnessTemplate,
)]

evaluate(
    test_cases=test_cases,
    metrics=metrics,
    cache_config=CacheConfig(use_cache=False, write_cache=False),
    display_config=DisplayConfig(inspect_after_run=False),
)
