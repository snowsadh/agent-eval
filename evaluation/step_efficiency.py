import sys
from pathlib import Path
from uuid import uuid4

from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import StepEfficiencyMetric

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
from dataset import dataset
from model import eval_model

metrics = [StepEfficiencyMetric(
    model=eval_model,
    threshold=0.8,
    include_reason=True
)]

for golden in dataset.evals_iterator(
    metrics=metrics,
    cache_config=CacheConfig(use_cache=False, write_cache=False),
    display_config=DisplayConfig(inspect_after_run=False),
):
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config={
            "configurable": {"thread_id": str(uuid4())},
            "callbacks": [CallbackHandler()]
        },
    )
