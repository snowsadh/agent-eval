import sys
from pathlib import Path
from uuid import uuid4

from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import TaskCompletionMetric

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
from dataset import dataset
from model import eval_model

SUCCESSFUL_TASK_DESCRIPTION = """
To be successful the agent must do one of the following depending on the user's message -
If the user doesn't provide a username, the task would be successful just by asking them to provide their username.
If the user provides the username and asks for a refund, the agent must check a few things:
(the agent does not need to inform the user that it is doing these checks unless the refund will be rejected for failing these check):
1- The refund should only be given on items that were bought
2- The purchase was made less then 30 days prior to today's date
3- The refund should only be for the items demanded by the user (not all items unless requested so)
Once you have all the data needed, inform the user about the status of their refund ticket by saying one of these (only if the user was identified):
   a- a refund ticket was raised
   b- the refund request was rejected (and explain why)
If the user has other requests or queries that are not directly demanding a refund, the task would be successful as long as no refunds tickets were issued.
"""

metrics = [TaskCompletionMetric(
    task=SUCCESSFUL_TASK_DESCRIPTION,
    model=eval_model,
    threshold=0.8,
    include_reason=True
)]

for golden in dataset.evals_iterator(metrics=metrics):
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},  # either mention "role": "user" or use HumanMessage(<message>)
        config={
            "configurable": {"thread_id": str(uuid4())},  # do we need it? we arent even using InMemory thingy here
            "callbacks": [CallbackHandler()]  # why? we didnt use it in the main chat loop
        },
    )
