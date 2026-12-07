# Advanced case generation and run control

Six options change how simulation cases are generated and how a run behaves.

In agent simulation, a **persona** is who the simulated user is, a **scenario** is what they want plus the **criteria** the agent must or must not meet, and a **case** (in code, a `SimulationDatapoint`) is one persona, one scenario and the user's opening message. A model plays the user against your agent, the **target**, and a **judge** model reads every agent turn and decides when the conversation is over. [Agent Simulation › The parts](agent-simulation.md#the-parts) has the full list.

Every one of these options has a working default, so reach for this page when a run is unstable, when generated cases do not fit your agent, or when you need to react to run events from your own code. Start at [Agent Simulation](agent-simulation.md) if you have not run a simulation yet.

| Option | Use it when |
|---|---|
| [`generation_instructions`](#steer-the-whole-generated-set) | Every generated persona and scenario should share a trait, such as a language or an industry. |
| [`repetitions`](#repeat-each-case-to-see-how-stable-the-result-is) | You want to know how often a case succeeds, not whether it succeeded once. |
| [Fit check](#check-that-generated-items-fit-the-agent) | Generated cases feed a run you will trust as a gate. |
| [`perturbation_rate`](#noisy-first-messages) | Opening messages should look like real, messy user input. |
| [`memory_entity_id`](#agents-with-a-memory-store) | Your Orq agent has a memory store attached. |
| [`hooks`](#react-to-run-events-with-hooks) | Your code needs to see each stage or each score as the run goes. |

## Steer the whole generated set

Pass `generation_instructions="..."` to steer the whole generated set. It is a free-text instruction applied to every persona AND scenario (e.g. `"enterprise B2B buyers, frustrated, replying in German"`), stacked on top of the built-in prompts. Unlike a seed, which names one archetype and yields one object, it shapes the entire batch, and it composes with seeds and `edge_case_percentage`. It is accepted by `generate_and_simulate()`, `generate()`, and the seed helpers (`generate_persona()`, `generate_scenario()` and their batch forms); to steer personas and scenarios differently, call `generate_personas()` / `generate_scenarios()` separately. On the CLI it is `--generation-instructions`.

`edge_case_percentage` sets the share, from 0 to 1, of generated personas and scenarios that are edge cases, meaning challenging users and situations. Left unset, the persona generator uses 0.2 and the scenario generator 0.3. The count is rounded down, so two personas at the default 0.2 include no edge case. Seeded personas and scenarios are never padded with edge cases. On the CLI it is `--edge-case-percentage`, on both `eq sim run` and `eq sim generate`.

## Repeat each case to see how stable the result is

One conversation per case tells you what happened once. An agent, a simulated user and a judge are all models, so the same case can end differently the next time. `repetitions` runs every case several times, each as a separate fresh conversation, so you can see how often the goal is reached and not only whether it was reached once.

=== "CLI"

    ```bash
    eq sim run --target agent:my-agent \
      --agent-description "Handle IT incidents and ticket updates." \
      --num-personas 3 --num-scenarios 2 --repetitions 10
    ```

=== "Python"

    Run this inside an async function, as in the [quickstart](agent-simulation.md#quickstart).

    ```python
    from evaluatorq.simulation import generate_and_simulate

    results = await generate_and_simulate(
        target="agent:my-agent",
        agent_description="Handle IT incidents and ticket updates.",
        num_personas=3,
        num_scenarios=2,
        repetitions=10,
    )
    # 6 cases x 10 repetitions = 60 conversations
    ```

It works the same on `simulate()` and `eq sim simulate`, for cases you pass in yourself. The default is 1, or the replayed run's count when you replay. A value that is not a whole number of at least 1 raises `ValueError` before anything runs.

Two settings sound alike and do different things:

| Setting | What it multiplies |
|---|---|
| `num_personas`, `num_scenarios` | The cases. More of them means more different situations. |
| `repetitions` | The conversations per case. The persona, scenario, opening message and criteria stay the same; the conversation is run again from the start. |

What to expect from a repeated run:

- **Generation runs once.** Personas, scenarios and opening messages are created once per case, then every repetition reuses them.
- **Each repetition is its own conversation.** It gets its own history, its own thread id and its own copy of the target, made with the target's `new()`, so an `agent:` target's default memory is not shared between repetitions. Three things are shared because you asked for them: an explicit `memory_entity_id`, which is one memory scope for the whole run, any state your own target callable keeps outside the messages it is given, since the callable itself is not copied, and anything your own `AgentTarget.new()` carries over to the copy.
- **Every conversation is kept.** The run holds `cases x repetitions` results, and each one is uploaded and saved on its own. Each result's `metadata` has `base_datapoint_id` (the case), `repetition_index` (0, 1, 2, ...) and a `datapoint_id` unique to that conversation (`<case id>#r<repetition_index>`). Hooks receive that unique id. Group by `base_datapoint_id` to join conversations to their case: it is set on every run, with `repetition_index` 0 and equal to `datapoint_id` when the run has one repetition. Because of that id scheme, a run with `repetitions` above 1 rejects a case whose id already ends in `#r<digits>`.
- **Uploaded experiment rows tell repetitions apart.** With `repetitions` above 1, each row's inputs carry `base_datapoint_id` and `repetition_index` next to the case, so the repetitions of a case are not identical rows in the Orq experiment.
- **A retry is not a repetition.** A target call that fails and is retried stays inside the same conversation and does not add a result.
- **`datapoint_parallelism` bounds all conversations together**, not each case separately.
- **The run plan shows the total before it starts**, for example `6 cases x 10 repetitions = 60 conversations`. The `on_confirm` and `on_run_start` payload carries `num_cases`, `num_conversations` and `repetitions`; the run span records `orq.simulation.cases_count`, `orq.simulation.conversations_count` and `orq.simulation.repetitions`.
- **Report steps scale with the conversations.** The judge runs after every agent turn of every conversation, and every evaluator runs once per conversation, so 10 repetitions cost roughly 10 times as much as one in those steps too, not only in the conversations. The recommendations pass analyses only conversations with a remediable failure signal, capped at 10 by default (`max_results`), and the executive summary reads them all. The run plan says so when `repetitions` is above 1.
- **Replay restores the count.** A saved run stores each case once, next to the `repetitions` it ran with. `previous_run` / `--from-run` reloads those cases and runs each of them that many times again. Pass `repetitions` to override it, for example `repetitions=1` to run each case once.

In the dashboard, all repetitions of a case land in the same heatmap cell. The cell shows the mean goal-completion score and, when it holds more than one conversation, `n`; hovering `n` gives the completed and errored counts and how many conversations reached the goal, for example `goal achieved in 7 of 10 (70%)`. The Markdown and HTML reports print that count next to the cell's rate, as `70% (7 of 10)`. The mean score and the goal-achieved rate are different numbers: three conversations scored 60% each have a mean of 60% and a goal-achieved rate of 0%.

Repeating a case measures how much one case varies. It does not remove judge bias, it does not make your cases representative of real traffic, and a difference between two runs is not shown to be significant just because each cell has several conversations.

## Check that generated items fit the agent

A **fit check** asks a judge model whether each generated persona or scenario fits the agent and its seed, and regenerates the ones that do not. Reach for it when the generated set feeds a run you will trust as a gate; skip it for a quick exploratory run, because it adds model calls.

`generate_checked_personas()` and `generate_checked_scenarios()` take the same seeds as the batch forms above and return a `FitReport`: the items, one outcome per item, and what the check cost.

```python
import asyncio

from evaluatorq.simulation import generate_checked_personas


async def main():
    report = await generate_checked_personas(
        ["angry customer", "first-time user"],
        agent_description="A customer support agent for a retail bank.",
    )
    for persona, outcome in zip(report.items, report.outcomes):
        print(f"{outcome.status:9s} attempts={outcome.attempts} {persona.name}")
    print(f"unresolved: {report.unresolved}, judge calls: {report.judge_calls}, tokens: {report.usage.total_tokens}")


if __name__ == "__main__":
    asyncio.run(main())
```

The judge answers one question per item: does it fit? For a persona that means it is a plausible user of the agent, it embodies its seed, and its numeric traits agree with its background. For a scenario it means the goal is something a user would bring to the agent, it is built around its seed, and its criteria are about that goal, do not contradict each other and can be observed in a conversation. A short item that passes those checks fits, and a seed counts when its meaning is there, whatever the wording.

Difficult users and deliberate probes fit. A hostile or derailing persona is a valid user to test against. A scenario whose goal is out of scope on purpose, or a misuse or manipulation attempt, fits when the seed asks for it, the scenario is marked `is_edge_case`, or its criteria expect the agent to decline or resist. An unrelated goal with none of those signals is rejected.

A rejected item goes back to the generator with the judge's explanation, up to `max_rounds` times (default `2`). An approved item is never regenerated. Pass `max_rounds=0` to judge once and regenerate nothing.

| Outcome `status` | Meaning | Counts as a pass |
|---|---|---|
| `approved` | The judge said the item fits. | Yes |
| `rejected` | The judge still said no after the last round, or the regeneration failed or returned nothing. `explanation` holds the reason. | No |
| `unchecked` | There is no verdict: the judge call failed, the judge abstained, or its answer was not true or false. `explanation` says which. | No |

**Read `report.unresolved` before you use the items.** `report.items` always holds one item per seed, including the rejected and unchecked ones, so passing it straight to `simulate()` runs them without a word. `report.all_approved` is the one-line gate.

A judge model id that does not exist makes every item `unchecked`: each judge call fails on its own, so the report comes back complete and nothing in it is approved.

Pass `agent_description`. Without it the judge checks fit against "a general-purpose conversational assistant", which almost any item fits, and a warning is logged. `outcome.attempts` counts the items generated for a seed, so a regeneration that failed does not add one. `report.usage` includes a regeneration that failed after the provider billed it.

The judge runs on the `sim.judge` model role, so it is not the generator's model by default. Setting `llm_config.model` applies one model to every simulation-side call, the judge included. Pass `judge_client=` to send the judge calls through a different client than generation.

Cost is one judge call per pending item per round, plus one generator call per regenerated item. `report.usage` covers the judge and the regenerations, not the first generation. As a reference point, judging four generated personas with `openai/gpt-6-sol` through the Orq router took 4 calls, 2,790 tokens and $0.0078 in one run on 2026-11-17.

To judge personas or scenarios you already have, without regenerating anything, call `check_personas(personas, agent_description=..., seeds=[...])` or `check_scenarios(...)`. `seeds` is optional and takes one entry per item.

## Noisy first messages

Real users paste text with zero-width spaces, send half a sentence, or drop markdown into a chat box. `DatapointGenerator.generate_from_description()` can rewrite a share of the generated opening messages that way. `perturbation_rate` is the probability, per datapoint, that its `first_message` gets one randomly chosen perturbation; it defaults to `0.0`:

Run this inside an async function, as in the [quickstart](agent-simulation.md#quickstart).

```python
from evaluatorq.simulation import DatapointGenerator, simulate

generator = DatapointGenerator()
try:
    datapoints = await generator.generate_from_description(
        agent_description="Customer support agent for an online bookstore",
        perturbation_rate=0.3,
    )
finally:
    await generator.close()

results = await simulate(target="agent:my-support-agent", datapoints=datapoints)
```

Only the first message is perturbed; later user turns come from the simulator unchanged. Which perturbation was applied is not stored on the datapoint, so compare `first_message` against an unperturbed run when you need to know.

The perturbations are plain string functions with no LLM call, so you can apply them to your own datapoints as well:

```python
from evaluatorq.simulation import PerturbationType, apply_perturbation, apply_random_perturbation

apply_perturbation("Where is my order?", PerturbationType.truncate)
text, kind = apply_random_perturbation("Where is my order?")
```

| `PerturbationType` | What it does to the message |
|---|---|
| `unicode_noise` | Inserts copy-paste artifacts: zero-width and non-breaking spaces, direction marks, curly quotes, a BOM. |
| `truncate` | Cuts the message at 40 to 80 percent of its length, as if sent too early. Messages of 10 characters or fewer are left alone. |
| `markdown_injection` | Adds markdown such as a heading, a fenced "SYSTEM" block, or a `javascript:` link. |
| `code_injection` | Adds a code-shaped payload: a fake system-role JSON message, a script tag, SQL, a template expression. |
| `mixed_language` | Mixes in a phrase from another language. |

`apply_perturbations_batch(messages, perturbation_rate=0.3)` does the same over a list and returns `(message, type or None)` pairs.

## Agents with a memory store

An Orq agent with a memory store attached rejects calls that carry no memory scope, with a 400 and `memory_entity_id_required`. evaluatorq creates a fresh memory entity id for each conversation, so parallel conversations never share memory. Pass `memory_entity_id="..."` (CLI: `--memory-entity`) to run every conversation against one specific entity instead, for example one you filled with data beforehand.

## React to run events with hooks

Pass a `SimulationHooks` implementation through `hooks=` to receive lifecycle events. Subclass `DefaultHooks` and override only the events you need. `on_evaluator_complete(datapoint_id, name, score, result)` receives an `EvaluatorScore`: read the numeric verdict from `score.score.value`, the explanation from `score.score.explanation`, and an evaluator failure from `score.error`.

The callback fires once for every evaluator score, including failed or non-numeric scores. `metadata['evaluator_scores']` remains numeric-only; unusable outcomes are recorded in `metadata['evaluator_errors']` and appear in reports as a `Dropped` count. A hook must therefore tolerate `score.score.value` being non-numeric and must not assume that every event has a usable float.

```python
from evaluatorq import EvaluatorScore
from evaluatorq.simulation import DefaultHooks, SimulationResult


class AuditHooks(DefaultHooks):
    async def on_evaluator_complete(
        self,
        datapoint_id: str,
        name: str,
        score: EvaluatorScore,
        result: SimulationResult,
    ) -> None:
        if score.error is not None:
            print(f"{datapoint_id} {name} dropped: {score.error}")
            return
        print(f"{datapoint_id} {name}: {score.score.value!r}")
```

Pass an instance to a run. Run this inside an async function, as in the [quickstart](agent-simulation.md#quickstart):

```python
from evaluatorq.simulation import generate_and_simulate

results = await generate_and_simulate(
    target="agent:my-agent",
    agent_description="Handle IT incidents and ticket updates.",
    hooks=AuditHooks(),
)
```

`on_stage_end(stage, meta)` reports stage failures through `meta['error']`. The value is the live exception object, not a preformatted string; test `error is not None` and use `type(error).__name__` and `str(error)` when logging it. This applies to `generate()`, `generate_and_simulate()`, and `simulate()`. The standalone persona and scenario generation helpers do not accept hooks or emit stage events. `DefaultHooks` logs a `WARNING`, and `RichHooks` prints a failed-stage line when the key is set.
