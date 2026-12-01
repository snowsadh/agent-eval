import sys
from pathlib import Path
from uuid import uuid4

from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import TaskCompletionMetric
from deepeval.metrics.task_completion import TaskCompletionTemplate

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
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


class RefundTaskCompletionTemplate(TaskCompletionTemplate):
    @staticmethod
    def generate_verdict(task: str, actual_outcome: str) -> str:
        return TaskCompletionTemplate.generate_verdict(
            task=f"User request: {task}\n\nCompletion rules:\n{SUCCESSFUL_TASK_DESCRIPTION}",
            actual_outcome=actual_outcome,
        )


metrics = [TaskCompletionMetric(
    model=eval_model,
    threshold=0.8,
    include_reason=True,
    evaluation_template=RefundTaskCompletionTemplate,
)]

for golden in dataset.evals_iterator(
    metrics=metrics,
    cache_config=CacheConfig(use_cache=False, write_cache=False),
    display_config=DisplayConfig(inspect_after_run=False),
):
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},  # either mention "role": "user" or use HumanMessage(<message>)
        config={
            "configurable": {"thread_id": str(uuid4())},  # do we need it? we arent even using InMemory thingy here
            "callbacks": [CallbackHandler()]  # why? we didnt use it in the main chat loop
        },
    )
