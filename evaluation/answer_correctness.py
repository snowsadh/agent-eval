import sys
from dotenv import load_dotenv
from pathlib import Path
from uuid import uuid4

from deepeval import evaluate
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

load_dotenv()

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
from dataset import dataset
from model import eval_model

for golden in dataset.goldens:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config={
            "configurable": {"thread_id": str(uuid4())},
            "callbacks": [CallbackHandler()]
        },
    )

    actual_output = response["structured_response"].response
    test_cases = []

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output
    )

    dataset.add_test_case(test_case)

metrics = [GEval(
    name="Answer Correctness",
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    evaluation_steps=[
        "make sure that the expected output and the expected output have the same logical conclusion"
    ],
    model=eval_model,
    threshold=0.8,
    verbose_mode=True
)]

evaluate(test_cases=dataset.test_cases, metrics=metrics)
