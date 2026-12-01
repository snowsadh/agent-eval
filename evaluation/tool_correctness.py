import sys
from pathlib import Path
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams
from langchain.messages import AIMessage

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
from dataset import dataset
from model import eval_model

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
    tools_called = []
    for message in response["messages"]:
        if not isinstance(message, AIMessage):
            continue
        for tool_call in message.tool_calls:
            tools_called.append(
                ToolCall(
                    name=tool_call["name"],
                    input_parameters=tool_call["args"],
                )
            )

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        tools_called=tools_called,
        expected_tools=golden.expected_tools,
    )
    test_cases.append(test_case)

metrics = [ToolCorrectnessMetric(
    model=eval_model,
    threshold=0.9,
    include_reason=True,
    evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
)]

evaluate(
    test_cases=test_cases,
    metrics=metrics,
    cache_config=CacheConfig(use_cache=False, write_cache=False),
    display_config=DisplayConfig(inspect_after_run=False),
)
