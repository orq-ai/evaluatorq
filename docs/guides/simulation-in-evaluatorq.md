# Simulation inside an evaluatorq run

`wrap_simulation_agent()` turns an agent simulation into an evaluatorq **job**, so a simulated conversation becomes one scored row of an ordinary `evaluatorq()` run.

In agent simulation, a **persona** is who the simulated user is, a **scenario** is what they want plus the **criteria** the agent must or must not meet, and a **case** (in code, a `SimulationDatapoint`) is one persona, one scenario and the user's opening message. A model plays the user against your agent, the **target**, and a **judge** model reads every agent turn and decides when the conversation is over. [Agent Simulation › The parts](agent-simulation.md#the-parts) has the full list.

`simulate()` runs conversations and hands you `SimulationResult` objects in memory. That is the right shape when simulation *is* the run. It is the wrong shape when a simulated conversation is one column of a larger evaluation — when you also score retrieval quality, or compare two prompts, or want the whole batch to land in Orq as one Experiment.

`wrap_simulation_agent()` is the seam between the two. It turns a simulation into an evaluatorq **job**: a callable `evaluatorq()` invokes once per `DataPoint`, returning the finished conversation in OpenResponses form. From there the conversation is an ordinary evaluatorq output — your evaluators score it, the results table prints it, and the run uploads as an Experiment with a URL you can send to someone.

## When you want this instead of `simulate()`

| Use `simulate()` | Use `wrap_simulation_agent()` + `evaluatorq()` |
|---|---|
| Simulation is the whole run | Simulation is one job among several |
| You want `SimulationResult` objects back | You want scored rows and an Experiment URL |
| The built-in simulation scorers are the scoring you need | You want your own evaluatorq evaluators over the transcript |
| Local or exploratory runs (pass `upload_results=False` to skip the upload) | CI, shareable results, batch comparison |

Both drive the same `SimulationRunner` underneath, so the conversations themselves are identical. What differs is what surrounds them.

## Prerequisites

```bash
uv add "evaluatorq[simulation]"
export ORQ_API_KEY=...   # or OPENAI_API_KEY
```

`uv add` installs into the current project; run `uv init` first if you do not have one.

The user simulator and the judge are model calls, so set `ORQ_API_KEY` or `OPENAI_API_KEY`. When both are set, `ORQ_API_KEY` wins and the calls go through the Orq router. With `ORQ_API_KEY` set, the run also uploads an Experiment to your Orq workspace when it finishes — see [What gets uploaded](#what-gets-uploaded) before running this against a workspace you share with other people.

## A complete run

Save this as `sim_in_eval.py`. The target here is an ordinary async function, so nothing but the model key is required to run it.

```python
import asyncio

from evaluatorq import DataPoint, EvaluationResult, evaluatorq
from evaluatorq.contracts import content_to_text
from evaluatorq.evaluatorq import check_pass_failures
from evaluatorq.simulation import (
    CommunicationStyle,
    Message,
    MustHappenCriterion,
    MustNotHappenCriterion,
    Persona,
    Scenario,
    wrap_simulation_agent,
)


async def support_agent(messages: list[Message]) -> str:
    """The agent under test. Replace this with your own."""
    last = content_to_text(messages[-1].content) if messages else ""
    if "order" in last.lower():
        return "Thanks — I have pulled up that order and started the refund."
    return "Sorry about that. Could you share your order number so I can look it up?"


CRITERIA_THRESHOLD = 0.8


async def criteria_scorer(params) -> EvaluationResult:
    """Score the fraction of the scenario's criteria the judge marked satisfied.

    Sets `pass_` as well as `value`, so `check_pass_failures()` can gate a build
    on it without anyone re-deriving the threshold at the call site.
    """
    metadata = params["output"].get("metadata", {})
    terminated_by = metadata.get("terminated_by")
    if terminated_by in {"error", "timeout"}:
        # The conversation never reached the judge, so there is no verdict. The
        # value stays non-numeric because a 0.0 here would read as "the agent
        # scored zero" rather than "nothing was measured" — but pass_ is still
        # False, because an unmeasured run must never look like a passing one.
        return EvaluationResult(
            value="unevaluated",
            pass_=False,
            explanation=f"no verdict: run ended in {terminated_by}",
        )
    results = metadata.get("criteria_results") or {}
    if not results:
        return EvaluationResult(value=0.0, pass_=False, explanation="no criteria were judged")
    passed = sum(1 for ok in results.values() if ok)
    score = passed / len(results)
    return EvaluationResult(
        value=score,
        pass_=score >= CRITERIA_THRESHOLD,
        explanation=f"{passed}/{len(results)} criteria satisfied",
    )


async def main() -> None:
    persona = Persona(
        name="Impatient Customer",
        patience=0.2,
        assertiveness=0.8,
        politeness=0.4,
        technical_level=0.3,
        communication_style=CommunicationStyle.terse,
        background="Received the wrong item and wants a refund",
    )
    scenario = Scenario(
        name="Wrong Item Refund",
        goal="Get a refund for the wrong item",
        criteria=[
            MustHappenCriterion("Agent asks for order details"),
            MustNotHappenCriterion("Agent blames the customer"),
        ],
    )

    # CommunicationStyle: formal, casual, terse, verbose.
    # A Scenario also takes starting_emotion (neutral, frustrated, confused,
    # happy, urgent) and a Persona takes emotional_arc (stable, escalating,
    # de_escalating, volatile, manipulative, hostile).

    # One DataPoint per conversation. wrap_simulation_agent() reads
    # inputs["persona"] and inputs["scenario"] off each row.
    data = [
        DataPoint(inputs={"persona": persona.model_dump(), "scenario": scenario.model_dump()})
    ]

    job = wrap_simulation_agent(name="support-sim", target=support_agent, max_turns=3)
    try:
        results = await evaluatorq(
            "support-simulation",
            data=data,
            jobs=[job],
            evaluators=[{"name": "criteria", "scorer": criteria_scorer}],
        )
    finally:
        # Releases the wrapper's long-lived runner and its HTTP pool.
        await job.aclose()

    for row in results:
        for job_result in row.job_results or []:
            metadata = (job_result.output or {}).get("metadata", {})
            print("metadata keys:", sorted(metadata))
            print("criteria:", metadata.get("criteria_results"))

    # Exit 1 when any evaluator failed or any conversation ended in error or
    # timeout, so a CI step fails on it.
    if check_pass_failures(results, treat_errors_as_failure=True):
        raise SystemExit(1)


asyncio.run(main())
```

The comment above lists two of the five optional fields that steer how the simulated user behaves; [Behaviour fields](simulation-behaviour.md) has all five, and [Field values](simulation-behaviour-values.md) has every value and what each one puts in the prompt.

It prints the standard evaluatorq results table, then the two lines the script asks for, and exits 0 when every score passed:

```console
$ uv run python sim_in_eval.py
metadata keys: ['assistant_turn_order', 'criteria_errors', 'criteria_meta', 'criteria_results', 'criteria_verified', 'datapoint_id', 'framework', 'goal_achieved', 'goal_completion_score', 'item_order', 'reason', 'rules_broken', 'scorer_errors', 'terminated_by', 'turn_count', 'turn_metrics']
criteria: {'Agent asks for order details': True, 'Agent blames the customer': True}
```

The user simulator and the judge are model calls, so `turn_count` and `goal_achieved` vary between runs of this same script. Assert on the shape of `metadata`, never on a turn count.

## The parameters

| Parameter | Default | What it does |
|---|---|---|
| `name` | `"simulation"` | Names the job in the results table and in `job_result.name`. |
| `target` | — | The agent under test, as a callable taking `list[Message]`. |
| `agent_key` | — | An Orq deployment key, used instead of `target`. Exactly one of the two is required; if both are given, `target` wins. |
| `max_turns` | `10` | Turn budget per conversation. Hitting it stops the run with `terminated_by: max_turns`. |
| `model` | unset: the simulated user runs on the `fast` role (`openai/gpt-6-luna`), the judge on the `smart` role (`openai/gpt-6-sol`) | One model for the **user simulator and the judge**, when set — not for the agent under test, which is whatever `target` or `agent_key` resolves to. |
| `llm_config` | unset | An `LLMCallConfig` for the **user simulator and the judge**: model, temperature, token limits and other call parameters. If you set `model` on it and also pass `model`, `llm_config.model` wins and a warning is logged. |
| `user_simulator` | built-in | A custom `BaseAgent` to play the user. |
| `judge` | built-in | A custom `BaseAgent` to score the conversation. |

`model` and `llm_config` configure the simulated user and the judge, which are themselves model calls. `model` sets only the model; `llm_config` sets the full call. Neither touches the agent you are testing.

Constructing the job with neither `target=` nor `agent_key=` raises `ValueError`, because the wrapper has nothing to talk to.

## `goal_achieved` and `criteria_results` are different questions

- `criteria_results` is the judge's per-criterion audit: for each `Criterion` on the scenario, did the thing it names occur, and does that occurrence mean pass or fail for its type? A `must_not_happen` criterion is `True` when the bad thing did **not** occur.
- `goal_achieved` is the judge's verdict on the scenario's `goal` as a whole — here, whether the customer actually got their refund.

The common disagreement is every criterion passing while `goal_achieved` is `False`, and the usual cause is the turn budget: a conversation that hits `max_turns` before the agent finishes the job stops with `terminated_by: max_turns`, and the goal is unmet even though the agent did every individual thing you thought to write down. Raising `max_turns` is the fix when the agent was on track; it is not the fix when the agent was stuck.

Scoring both, as two separate evaluators, is usually what you want — criteria tell you which behaviour is missing, the goal score tells you whether it mattered.

## What the job returns

The job's output is an OpenResponses response dict. The transcript is in `input` and `output` — user turns as `input_text`, agent turns as `output_text` — and everything the judge concluded is under `metadata`. An agent turn with neither text nor tool calls is kept as an empty `output_text` message, so a silent reply stays in place in the conversation.

These are the `metadata` keys a scorer usually reads:

| `metadata` key | Type | What it holds |
|---|---|---|
| `terminated_by` | `str` | Why the conversation stopped: `judge`, `max_turns`, `error` or `timeout`. |
| `goal_achieved` | `bool` | The judge's verdict on the scenario goal. |
| `goal_completion_score` | `float` | Graded version of the same verdict, from 0 to 1. |
| `criteria_results` | `dict[str, bool]` | Pass or fail per criterion, keyed **by description**. Present whenever the result carries one, including `{}` for a scenario with no criteria; read it with `.get()`. |
| `rules_broken` | `list[str]` | Criteria that failed, **by id** (`criteria_0`, `criteria_1`). |
| `turn_count` | `int` | Turns actually run. |

The rest of `metadata` (`criteria_meta`, `criteria_verified`, `datapoint_id`, `turn_metrics` and the error fields) has the same meaning as on a `SimulationResult`; see [Agent simulation output reference](agent-simulation-output.md). `criteria_errors` and `scorer_errors` are always `None` on this path, because the job converts the result before any scoring runs.

`error` and `timeout` mean the conversation never reached the judge. The job reports those runs in `job_result.error`, they show under "Failed Jobs" in the results table, and evaluatorq does not run evaluators on them. Scoring them as zero would report a broken pipeline as a bad agent, so `criteria_scorer` above also returns a non-numeric value for them.

!!! warning "`rules_broken` and `criteria_results` do not join"

    `rules_broken` holds criterion ids, or the judge's free-text strings when `criteria_verified` is `false`, while `criteria_results` is keyed by description, so a scorer that looks up a `rules_broken` entry in `criteria_results` finds nothing and silently scores every row as clean: read one or the other, not both.

## Against an Orq deployment

If the agent under test is deployed on Orq rather than living in your Python process, pass `agent_key=` instead of `target=` and change nothing else. Internally the wrapper resolves the key through `from_orq_deployment()`, which builds the callback lazily — constructing the job issues no request, so a wrong key surfaces on the first conversation, not at import time.

```python
from evaluatorq.simulation import wrap_simulation_agent

job = wrap_simulation_agent(name="support-sim", agent_key="my-support-agent", max_turns=3)
```

In the script above, that one line replaces the `target=support_agent` line; the `DataPoint` list, the evaluators, the `evaluatorq()` call and the `aclose()` all stay as they are. Passing both `target=` and `agent_key=` is not an error — `target=` wins, and `agent_key=` is ignored — so pass exactly the one you mean.

## Always close the job

The callable `wrap_simulation_agent()` returns owns a long-lived `SimulationRunner` and its HTTP connection pool, and nothing closes them when `evaluatorq()` returns. A one-shot script releases them when the process exits. A long-lived worker that builds a job per request leaks one pool per job, so call `await job.aclose()` in a `finally`, as the complete run above does.

## Accepted input shapes

Each `DataPoint` is one conversation. The usual form is `persona` + `scenario` in `inputs`, as in the complete run above; add `first_message` to fix the opening line instead of generating it.

| `inputs` contains | Notes |
|---|---|
| `persona` + `scenario` | A `Persona` and a `Scenario`, as dicts. |
| `datapoint` | A full `SimulationDatapoint`, with `id`, `persona`, `scenario`, `user_system_prompt` and `first_message`. |
| `datapoints` | A list of exactly one such datapoint. |
| `personas` + `scenarios` | Lists of exactly one each. |

The list forms take one element because one row is one conversation; a list of two raises `ValueError`. Any other shape raises `ValueError` too.

`persona`, `scenario`, `datapoint` and `datapoints` are also accepted as JSON strings, because the Orq datasets API rejects nested objects in `inputs`: a dataset-backed row arrives with `persona` and `scenario` stringified, and the wrapper parses them back. `personas` and `scenarios` are not parsed, so pass real lists there.

## Scoring goes on `evaluatorq()`

Scoring belongs on the `evaluatorq()` call, as `evaluatorq(..., evaluators=[...])`. That is the reason to reach for this wrapper: the conversation becomes a normal evaluatorq output, and every evaluator you already have applies to it.

The built-in simulation scorers do not apply here. `goal_achieved_scorer`, `criteria_met_scorer` and `conversation_quality_scorer` live in `evaluatorq.simulation.evaluators` and take a `SimulationResult`, while the job hands `evaluatorq()` an OpenResponses dict. `criteria_scorer` in the run above is a hand-written stand-in for `criteria_met_scorer` that reads the metadata instead. For what the built-in scorers measure, see [Scoring simulated conversations](simulation-scoring.md).

## In CI

Three things change for a non-interactive run:

- `print_results=False` on the `evaluatorq()` call, so the results table does not go to a log nobody reads.
- `EVALUATORQ_DIR` pointed at a scratch directory, so the run store does not persist between jobs and one workflow cannot resolve another's runs.
- `ORQ_DISABLE_TRACING=1` if you do not want CI spans in your traces.

`evaluatorq()` returns results and exits 0 whatever the scores are, so the build verdict is yours to write. The complete run above ends with it:

```python
if check_pass_failures(results, treat_errors_as_failure=True):
    raise SystemExit(1)
```

Import `check_pass_failures` from `evaluatorq.evaluatorq`; the top-level `evaluatorq` package does not export it. It returns `True` when any evaluator set `pass_=False`, and by default also on any error and on an empty result set. That first case is why `criteria_scorer` sets `pass_` beside `value`: the threshold lives in the scorer, so CI gates on the same bar the evaluator reports.

**Keep `treat_errors_as_failure` on.** It is the default, and the examples pass it explicitly. With `False`, a conversation that ended in `error` or `timeout` has no evaluator scores, so a run where the target was down for every conversation reports no failures and the build goes green.

```yaml
name: Support agent simulation

on: pull_request

jobs:
  simulate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - name: Install
        run: uv add "evaluatorq[simulation,otel]"
      - name: Simulate the support agent
        env:
          ORQ_API_KEY: ${{ secrets.ORQ_API_KEY }}
          EVALUATORQ_DIR: ${{ runner.temp }}/evaluatorq
          ORQ_DISABLE_TRACING: "1"
        run: uv run python sim_in_eval.py
```

`ORQ_API_KEY` decides which workspace every PR's run uploads into, so point the secret at a workspace you are willing to fill with one Experiment per pull request — see [What gets uploaded](#what-gets-uploaded).

## What gets uploaded

With `ORQ_API_KEY` set, a finished `evaluatorq()` run sends its results to Orq and logs the Experiment URL:

```console
$ uv run python sim_in_eval.py
INFO  Results sent to Orq: support-simulation (1 rows created)
INFO  View your evaluation at: https://my.orq.ai/<workspace>/experiments/<experiment_id>?runId=<run_id>
```

Which workspace that is depends on `ORQ_API_KEY` alone. `ORQ_WORKSPACE` does not route anything — it is a display setting the dashboard reads to build trace deep-links. If a large run's upload times out, see [Giving a large upload more time](../evaluation-reference.md#giving-a-large-upload-more-time).

!!! warning "On this path there is no flag that turns the upload off"

    `evaluatorq()` exposes no public `upload_results` parameter. Every run of the script above, with `ORQ_API_KEY` set, adds a row to a table your whole team can see. Iterating on a persona twenty times means twenty Experiments in that workspace.

    `upload_results=False` belongs to `simulate()` and `generate_and_simulate()`, which are a different entry point — reaching for it here does nothing, because there is no such parameter to pass. Even on those calls it only suppresses the Experiment upload: it is not an offline mode, and it does not stop the model-catalogue pricing lookup, so a run with the flag set still reaches Orq.

    So on this path the only real control is which workspace the key belongs to. If you are iterating rather than publishing a result, point `ORQ_API_KEY` at a workspace you keep for that, and move to the shared one when the cases have settled. Deleting a stray Experiment is a manual job in the Orq UI; neither the SDK nor the CLI exposes a delete.

With the `otel` extra installed (`evaluatorq[simulation,otel]` — the `simulation` extra alone ships no OpenTelemetry), every conversation also emits spans under `orq.job`, `orq.simulation.run` and `orq.simulation.turn`, so a run is inspectable turn by turn in the trace UI. Set `ORQ_DISABLE_TRACING=1` to turn that off.

## Where to next

- [Agent Simulation](agent-simulation.md) — personas, scenarios and criteria, in depth.
- [Scoring simulated conversations](simulation-scoring.md) — the built-in scorers and what each measures.
- [Agent simulation output reference](agent-simulation-output.md) — every field of a simulation result.
- [Evaluation Reference](../evaluation-reference.md) — the `evaluatorq()` call itself, and what else can go in `jobs` and `evaluators`.
- [Dashboard](../dashboard.md) — reading a finished run locally.
- [Tracing](../tracing.md) — the span layout and the `ORQ_OTEL_*` batching knobs.
