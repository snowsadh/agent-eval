# Evaluating a refund agent

I wrote a Python agent that looks up purchases, applies a 30-day refund policy, and raises simulated tickets. I used DeepEval to check what the agent told the customer, which tools it chose, and what values it passed to them.

Across seven hand-written test cases, average **Task Completion rose from 0.82 to 0.96**. All seven cases cleared the completion threshold in the revised run, up from five in the baseline.

## Results

| Metric | Before | After |
| :--- | ---: | ---: |
| Task Completion | 0.82 | **0.96** |
| Step Efficiency | 0.79 | 0.89 |
| Plan Quality | 0.39 | 0.57 |
| Plan Adherence | 0.86 | 0.79 |
| Argument Correctness | 0.54 | **1.00** |
| Tool Correctness | 1.00 | 1.00 |
| Answer Correctness | 0.99 | 1.00 |

The table shows DeepEval’s reported averages. At a passing score of 0.80 per case, Step Efficiency went from four passes to six. Plan Quality passed on one case in each run, and Plan Adherence fell from five passes to four.

### Original DeepEval output

<p align="center"><strong>Baseline</strong></p>

<p align="center">
  <a href="docs/results/baseline-trace.png">
    <img src="docs/results/baseline-trace.png" width="600" alt="Baseline scores for task completion, step efficiency, plan quality, and plan adherence">
  </a>
  <br>
  <a href="docs/results/baseline-tool-and-answer.png">
    <img src="docs/results/baseline-tool-and-answer.png" width="600" alt="Baseline scores for argument, tool, and answer correctness">
  </a>
</p>

<p align="center"><strong>Revised</strong></p>

<p align="center">
  <a href="docs/results/revised-trace.png">
    <img src="docs/results/revised-trace.png" width="600" alt="Revised scores for task completion, step efficiency, plan quality, and plan adherence">
  </a>
  <br>
  <a href="docs/results/revised-tool-and-answer.png">
    <img src="docs/results/revised-tool-and-answer.png" width="600" alt="Revised scores for argument, tool, and answer correctness">
  </a>
</p>

## What I changed

Tool Correctness was already at 1.00 when Argument Correctness came back at 0.54. I looked at what DeepEval had to work with. The argument judge saw the tool names and inputs. To check a ticket amount, it also needed the calculator’s result. I paired each call with its result and gave the judge the actual parameter names and refund rules. I also configured Tool Correctness to compare tool inputs against the ones specified in each test case. [Evaluation runner](evaluation/eval_all.py)

I rewrote the agent’s instructions so a purchase-history question can end after the lookup. For a refund, the prompt now tells the agent to check the date only after it finds a matching purchase and to send only eligible items to the calculator. [Agent prompt](agent/prompts.py)

I updated Task Completion to judge what the customer asked for alongside the refund policy, and Answer Correctness to accept a direct purchase-history reply. I kept the same seven test cases and model setting. The before-and-after scores cover the combined changes to the agent prompt and the evaluation. [Test cases](evaluation/dataset.py)

## How the evaluation works

The runner gives each request one fresh conversation with the LangChain agent. DeepEval scores completion, efficiency, and planning from the **trace**, a record of the agent’s steps and tool calls. The runner reuses the same calls and final reply for the three correctness checks. [Evaluation runner](evaluation/eval_all.py)

The agent and the DeepEval judge both use OpenAI’s `gpt-6-luna`. The runner asks for fresh scores each time, and the simulated clock stays fixed at November 28, 2026 so purchase eligibility stays consistent. [Refund tools](agent/tools.py)

### A $45 partial refund

One test asks for a refund on a backpack and a water bottle. In a recorded run, the agent found both purchases and checked their dates. It sent only the backpack to the calculator and used the returned amount to raise a simulated $45 ticket.

```text
get_user_purchase_history(
    user="user126",
)
get_current_date()
calculate_refund_amount(
    user="user126",
    items=[{"name": "backpack"}],
)
raise_refund_ticket(
    user="user126", refund_amount=45,
)
```

> Your refund ticket covers the backpack for $45. The water_bottle was purchased on July 25, 2026, more than 30 days ago, so it isn’t eligible for a refund.

## Project structure

```text
agent-eval/
├── agent/          # Refund agent
│   ├── agent.py    # Interactive demo
│   ├── data.py
│   ├── models.py
│   ├── objects.py
│   ├── prompts.py  # Refund policy
│   └── tools.py    # Simulated tools
├── evaluation/     # DeepEval suite
│   ├── dataset.py  # Seven cases
│   ├── eval_all.py # Combined runner
│   ├── model.py    # Judge settings
│   ├── answer_correctness.py
│   ├── argument_correctness.py
│   ├── plan_adherence.py
│   ├── plan_quality.py
│   ├── step_efficiency.py
│   ├── task_completion.py
│   └── tool_correctness.py
├── docs/results/   # Score screenshots
├── .env.example    # OpenAI key
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```

## Run locally

From a fresh checkout, use `uv`, the Python project runner, to install the locked dependencies and copy the environment template. Add an OpenAI key with access to `gpt-6-luna` as `OPENAI_API_KEY` in `.env`.

```bash
uv sync --locked
cp .env.example .env
```

Run all seven metrics.

```bash
uv run python evaluation/eval_all.py
```

Try the interactive agent.

```bash
uv run python agent/agent.py
```
