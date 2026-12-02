# Evaluating a refund agent

I built a Python agent that checks purchases against a 30-day refund policy and opens simulated tickets. I used DeepEval to inspect how the agent reached each decision, then changed when it calls tools and what the evaluator sees when it grades them.

The average **Task Completion score rose from 0.82 to 0.96** on the test cases I wrote.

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

I ran both versions on the same test cases with the same model settings. The scores reflect changes to both the agent’s instructions and the grading rules.

## What I changed

DeepEval gave the first run **1.00 for Tool Correctness** and **0.54 for Argument Correctness**. I checked what the judge was getting. It could see the amount sent to the ticket tool and needed the calculator’s result to verify it. I matched calls to their results using the identifier they share. Then I rewrote the grading prompt to check the refund rules and the inputs each tool expects. [Argument evaluation](evaluation/argument_correctness.py)

I made the stopping points explicit in the agent’s prompt. If a customer asks what they bought, one lookup is enough. For a refund, the agent checks the date after finding a matching purchase, sends only eligible items to the calculator, and uses the returned amount on the ticket. [Agent prompt](agent/prompts.py)

I gave the Task Completion judge the customer’s request alongside the refund policy. I also updated Answer Correctness so a purchase list counts as a complete reply when that’s what the customer asked for. [Scoring rules](evaluation/eval_all.py)

## How the evaluation works

I wrote cases for full and partial refunds, purchases outside the refund window, unknown usernames, and purchase-history questions. Each case specifies the expected outcome, the tools to call, and the inputs those tools should receive. [Test cases](evaluation/dataset.py)

Each case starts a fresh conversation with the LangChain agent. DeepEval records the agent’s steps and tool calls in a **trace** to score planning, efficiency, and task completion. The checks for tool choice, inputs, and answer correctness use the calls and reply from that same conversation. [Evaluation runner](evaluation/eval_all.py)

The agent and the judge both use OpenAI’s `gpt-6-luna`. DeepEval scores each run from scratch. I set the date tool to return November 28, 2026 every time so the refund window stays the same across runs. [Refund tools](agent/tools.py)

### A $45 partial refund

In one recorded run, the customer asked for a refund on a backpack and a water bottle. The agent found both in the purchase history. Only the backpack qualified, so it sent just that item to the calculator and used the returned $45 total to open a simulated ticket.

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

## Original DeepEval output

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
│   ├── dataset.py  # Test cases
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
├── .env.example    # Key template
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```

## Run locally

From the project root, install the Python dependencies with `uv` and copy the `.env` template.

```bash
uv sync --locked
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env` to an OpenAI key with access to `gpt-6-luna`. Then run the evaluation.

```bash
uv run python evaluation/eval_all.py
```

To chat with the agent in your terminal, run the demo.

```bash
uv run python agent/agent.py
```
