import sys
from pathlib import Path
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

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
    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output,
    )
    test_cases.append(test_case)

metrics = [GEval(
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
    model=eval_model,
    threshold=0.8,
    verbose_mode=True,
)]

evaluate(
    test_cases=test_cases,
    metrics=metrics,
    cache_config=CacheConfig(use_cache=False, write_cache=False),
    display_config=DisplayConfig(inspect_after_run=False),
)
