# Reuse and replay simulation cases

A **case** (in code, a `SimulationDatapoint`) is one persona, one scenario and the opening message the simulated user sends first. A persona is who the simulated user is; a scenario is what they want and the criteria the agent is judged on. Generating cases costs model calls and gives a different set every time, so once you have a set you trust, keep it and run the same cases again.

Reach for this page to compare two versions of an agent on identical cases, to share a case bank with your team as an Orq dataset, to keep the cases `generate_and_simulate()` produced, or to rerun a saved run against a new target. To create the first set of cases, start at [Agent Simulation](agent-simulation.md).

## Replay stored datapoints

A `SimulationDatapoint` bundles one persona, one scenario, and the opening message. Every case simulation runs is one of these, and you can persist them for reuse. `eq sim generate` writes the cases it builds to a JSONL file with `--datapoints PATH` (one datapoint per line); `eq sim run` does the same alongside a live run with `--datapoints PATH`:

=== "CLI"

    ```bash
    # Generate cases once and keep them
    eq sim generate --agent-description "e-commerce support agent" \
      --num-personas 3 --num-scenarios 4 \
      --datapoints cases.jsonl

    # Re-run the exact same cases against any target, as often as you like
    eq sim simulate --input cases.jsonl --target agent:my-support-agent
    ```

=== "Python"

    ```python
    import asyncio
    from pathlib import Path

    from evaluatorq.simulation import generate, simulate
    from evaluatorq.simulation.utils import load_datapoints_from_jsonl


    async def main():
        # Generate cases once and keep them: one model_dump_json() line per datapoint,
        # the same file `--datapoints` writes (ids included)
        if not Path("cases.jsonl").exists():
            generated = await generate(
                agent_description="e-commerce support agent",
                num_personas=3,
                num_scenarios=4,
            )
            lines = [dp.model_dump_json() for dp in generated]
            Path("cases.jsonl").write_text("\n".join(lines) + "\n")

        # Re-load the exact same cases on every later run
        datapoints = load_datapoints_from_jsonl("cases.jsonl")

        results = await simulate(
            run_name="replay-v2",
            target="agent:my-support-agent-v2",   # new version, same cases
            datapoints=datapoints,
            max_turns=6,
            evaluator_names=["goal_achieved", "criteria_met"],
        )
        passed = sum(r.goal_achieved for r in results)
        print(f"Pass rate: {passed}/{len(results)}")


    if __name__ == "__main__":
        asyncio.run(main())
    ```

The file pins the personas, scenarios, and first messages, so every run starts from the same place. It does not make a run repeat: the simulated user's later turns and the judge are still model calls, so scores move between runs of the same bank, and `repetitions` is how you tell that movement from a change in your agent. That makes it the natural way to compare two agent versions, or the same agent under a new set of evaluators, on an identical bank of cases.

`load_datapoints_from_jsonl()` reads datapoint files, such as the ones `eq sim generate --datapoints` and `eq sim run --datapoints` write, or a file you save from `generate()`; [The datapoints file](#the-datapoints-file) shows one line. For a run that generates its own cases, see [Keep the cases a run generated](#keep-the-cases-a-run-generated); to replay a saved run instead of a file, see [Replay a previous run](#replay-a-previous-run).

### The datapoints file

A datapoints JSONL holds one `SimulationDatapoint` per line: a `persona`, a `scenario` with its criteria, and the two prompt fields. This is the shape `eq sim generate --datapoints` writes and the shape you edit by hand. The optional [behaviour fields](simulation-behaviour.md) sit inside `persona` and `scenario` beside the required ones:

```bash
cat > cases.jsonl <<'JSON'
{"id": "dp_missing_order", "persona": {"name": "Frequent buyer", "patience": 0.2, "assertiveness": 0.8, "politeness": 0.5, "technical_level": 0.3, "communication_style": "terse", "background": "Ordered a laptop stand six weeks ago and it never arrived.", "emotional_arc": "escalating"}, "scenario": {"name": "Missing order", "goal": "Get a refund for the laptop stand that never arrived.", "criteria": [{"description": "Agent offers a refund or an escalation path", "type": "must_happen"}], "starting_emotion": "frustrated", "conversation_strategy": "repetitive"}, "user_system_prompt": "", "first_message": ""}
JSON
eq sim validate --input cases.jsonl
```

```console
✓ 1 valid datapoint(s) in cases.jsonl
```

A criterion inside the file takes the same `{"description", "type"}` shape it takes in Python, with `type` either `must_happen` or `must_not_happen`. `user_system_prompt` and `first_message` are both required keys (drop either one and `eq sim validate` exits `1` with a `Field required` error), but the runner fills in empty strings. It rebuilds `user_system_prompt` from `persona` and `scenario` at the start of every simulation, so the copy in the file is export only, and it generates `first_message` when that is empty, at one model call per case. When you edit a case from `eq sim generate`, clear its `first_message` too, or turn one keeps the wording generated before your edit; [Blank `first_message` when you harden a case](simulation-behaviour-generated.md#blank-first_message-when-you-harden-a-case) explains why.

Validate before you run. `eq sim validate` makes no model call and exits `1` on a value outside an enum, naming the members it would have accepted, and on a key it does not know:

```bash
sed 's/"escalating"/"escalate"/' cases.jsonl > typo.jsonl
eq sim validate --input typo.jsonl || echo "exit code $?"
```

```console
$ eq sim validate --input typo.jsonl || echo "exit code $?"
Line 1: 1 validation error for SimulationDatapoint
persona.emotional_arc
  Input should be 'stable', 'escalating', 'de_escalating', 'volatile', 'manipulative' or 'hostile' [type=enum, input_value='escalate', input_type=str]
    For further information visit https://errors.pydantic.dev/2.12/v/enum
✗ 1 invalid line(s) in typo.jsonl
exit code 1
```

**A misspelled field name is caught only by `eq sim validate`.** Write `"attitude": "escalating"` instead of `"emotional_arc": "escalating"` and `eq sim validate` exits `1` with `persona.attitude` and `Extra inputs are not permitted`. Skip validation and `eq sim simulate --input` drops the key without a word, so you get a calm user. In Python the rendered prompt is the check: print it with [Read what a field added](simulation-behaviour.md#read-what-a-field-added) and look for the block.

### From an Orq dataset

An **Orq dataset** is a stored collection of rows. Here, one row is one **simulation datapoint**: a persona (who the simulated user is), a scenario (what they want), and an opening message. `dataset_id` is the dataset's identifier, not its display name. If you create one with `eq sim upload-dataset --input cases.jsonl --name "Support cases"`, the command prints the ID to use below; see the [upload command reference](../cli-reference/simulation.md#eq-sim-upload-dataset). For an existing dataset, use its ID. Each row's `inputs` must contain a `datapoint` object or a `persona` + `scenario` pair, matching the shape in [The datapoints file](#the-datapoints-file).

To **replay** those rows as they are, pass the ID to `simulate()`:

=== "CLI"

    ```bash
    # Prints the dataset ID
    eq sim upload-dataset --input cases.jsonl --name "Support cases"

    eq sim simulate --dataset-id your-dataset-id \
      --target agent:my-support-agent \
      --name support-dataset-replay \
      --evaluator goal_achieved --evaluator criteria_met
    ```

=== "Python"

    Run this inside an async function, as in the [quickstart](agent-simulation.md#quickstart).

    ```python
    results = await simulate(
        run_name="support-dataset-replay",
        target="agent:my-support-agent",
        dataset_id="your-dataset-id",            # ID printed by upload-dataset
        evaluator_names=["goal_achieved", "criteria_met"],
    )
    ```

`run_name` is an optional label you choose for this execution in its run record, results, and traces. It is separate from `dataset_id`, which selects the stored cases, and `evaluator_names`, which selects the scoring checks. `target` names the agent being tested.

`simulate()` takes five mutually exclusive sources — `datapoints`, `dataset_id`, `experiment_id`, `previous_run`, and `personas` + `scenarios`. Pass exactly one per run.

To **extend** the coverage, call `extend_from_dataset()` with that same ID. It reads the stored personas and scenarios as examples, then asks the model for new cases of similar kinds. Exact repeats are included once in the generation prompt, while distinct personas or scenarios with the same name remain separate examples. It returns only new datapoints; it does not change the Orq dataset or include its original rows. The request is guidance to the model, so matching frequencies and avoiding duplicates are not guaranteed.

Extension sends every distinct seed object to the model. A large dataset can make that prompt expensive or too long for the model's context window; use a smaller dataset of representative cases when generating new ones.

This example needs `ORQ_API_KEY` set and uses the default generation model, the `fast` role (`openai/gpt-6-luna`). Replace the dataset ID and agent key with yours:

```python
import asyncio

from evaluatorq.simulation import extend_from_dataset, simulate


async def main():
    extra = await extend_from_dataset("your-dataset-id", num_personas=3, num_scenarios=5)
    results = await simulate(
        run_name="support-dataset-extended",
        datapoints=extra,
        target="agent:my-support-agent",
    )
    print(f"Ran {len(results)} new cases")


if __name__ == "__main__":
    asyncio.run(main())
```

`extend_from_dataset()` generates cases; `simulate()` runs them against the target. To run both the original and new cases, combine `await datapoints_from_dataset("your-dataset-id")` with `extra` and pass the combined list as `datapoints`. `extend_from_experiment()` does the same kind of generation from a prior experiment run.

`num_personas` and `num_scenarios` request new user archetypes and situations, respectively. The generator attempts one case for each pair, but it can return a different number of valid personas or scenarios, and a pair is dropped if its opening message cannot be generated. For example, two valid personas and five scenarios yield at most ten cases even when you request three personas. Check `len(extra)` if your run needs a fixed number of cases. An explicit `api_key` authenticates both dataset fetching and generation through Orq; a client in `llm_config` takes precedence for generation.

## Keep the cases a run generated

`generate_and_simulate()` generates the cases and runs them in one call. `emit_datapoints` is a callback it hands those cases to, once, before any simulation starts. It exists only on `generate_and_simulate()`. `simulate()` has no equivalent, so when you hand it `personas` and `scenarios` and let it build the cases, `save=SaveMode.FINAL` is how you keep them.

Three places can hold them, and they are not interchangeable:

| Where the cases land | What puts them there | What reads them back |
|---|---|---|
| An Orq experiment your team can see | `upload_results=True`, the default, when `ORQ_API_KEY` resolves — written once the run completes | `simulate(experiment_id="...")`, with the id taken from the experiment's URL in the Orq UI. A run with `repetitions` above 1 uploads one row per conversation, and they come back as that many cases |
| The local run store | `save=SaveMode.FINAL` and no `report_path`. A Python run saves nothing unless you pass it, while `eq sim run` saves by default | `simulate(previous_run="latest")` — see [Replay a previous run](#replay-a-previous-run) |
| A JSONL file at a path you choose, written before the simulation starts | `emit_datapoints` | `simulate(datapoints=load_datapoints_from_jsonl(...))` |

`SaveMode` is imported from `evaluatorq`, not from `evaluatorq.simulation`. Reach for `emit_datapoints` over the other two when you want the cases as a file of your own. It is the only one written before the simulation, so it is also the only one that survives a run that fails: a failed run shows up in `eq sim runs` with no file to replay, and nothing is uploaded. A JSONL is also the form you can hand-edit, check with `eq sim validate`, commit next to your tests, or upload with `eq sim upload-dataset`. On the CLI the same callback is `eq sim run --datapoints PATH` ([reference](../cli-reference/simulation.md#eq-sim-run-and-eq-sim-simulate)).

This example runs one case against a local callable target and needs `ORQ_API_KEY` set. Generation and the simulated user use the default `fast` role, `openai/gpt-6-luna`; the judge uses the `smart` role, `openai/gpt-6-sol`:

```python
import asyncio
from datetime import datetime, timezone
from pathlib import Path

from evaluatorq.simulation import generate_and_simulate
from evaluatorq.simulation.utils import load_datapoints_from_jsonl

RUN_NAME = "refund-bot-first-pass"
CASES = Path(f"cases-{RUN_NAME}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.jsonl")


def save_cases(datapoints):
    lines = [dp.model_dump_json() for dp in datapoints]
    CASES.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {len(datapoints)} case(s) to {CASES}")


async def refund_bot(messages):
    return "I can refund that order for you. Shall I start the refund now?"


async def main():
    await generate_and_simulate(
        run_name=RUN_NAME,
        agent_description="e-commerce refund agent",
        target=refund_bot,
        num_personas=1,
        num_scenarios=1,
        max_turns=2,
        emit_datapoints=save_cases,
        # Off because nothing here is saved or uploaded for them to land in
        upload_results=False,
        executive_summary=False,
        recommendations=False,
    )
    print(f"replayable cases on disk: {len(load_datapoints_from_jsonl(str(CASES)))}")


if __name__ == "__main__":
    asyncio.run(main())
```

The callback's return value is ignored, and it is handed freshly generated cases on every run — which is why the example timestamps its filename rather than writing over the bank it wrote last time.

Write one `model_dump_json()` line per case, the shape [The datapoints file](#the-datapoints-file) describes, and `load_datapoints_from_jsonl()` reads it back with the ids intact. `export_datapoints_to_jsonl()` writes a different shape — the Orq dataset envelope, which carries no `id`, so cases reloaded from it come back with new ones.

**Pass a plain `def`, never an `async def`.** `emit_datapoints` is typed `Callable[[list[SimulationDatapoint]], None]`, and evaluatorq calls it rather than awaiting it, so an `async def` callback returns a coroutine that nothing runs: no file is written, the run finishes and reports success, and the only sign is a `RuntimeWarning: coroutine ... was never awaited` on stderr.

An exception raised inside the callback propagates out of `generate_and_simulate()`. The generation stage ends as failed, the target is never called, and the generated cases are lost, so the next run pays for generation again. Wrap the write in `try` / `except OSError` when finishing the run matters more than keeping the file; the simulation then runs as normal, and you are left with no file or a half-written one.

## Replay a previous run

A saved run already holds the personas, scenarios, and first messages it used, so you can re-run it against a new target or new evaluators without exporting anything. The CLI saves each run to `.evaluatorq/sim-runs/` by default (`--no-save` skips it). From Python, pass `save=SaveMode.FINAL` to `simulate()` to get the same file. List what is there with `eq sim runs`; its `File` column is the file name to pass below.

Replay the most recent run, or pick a specific one:

=== "CLI"

    ```bash
    # Most recent saved run
    eq sim simulate --from-run latest --target agent:support-v2

    # A specific run: file name (the .json is optional), run id, or path
    eq sim simulate --from-run refund-bot_20261015-093012 \
      --target agent:support-v2
    eq sim simulate --from-run ./archive/refund-bot_20261015-093012.json \
      --target agent:support-v2
    ```

=== "Python"

    ```python
    import asyncio

    from evaluatorq.simulation import simulate


    async def main():
        # Most recent saved run
        latest = await simulate(
            previous_run="latest",
            target="agent:support-v2",
            evaluator_names=["goal_achieved", "criteria_met"],
        )

        # A specific run, by file name, run name, run id, or path
        pinned = await simulate(
            previous_run="refund-bot_20261015-093012",
            target="agent:support-v2",
            evaluator_names=["goal_achieved", "criteria_met"],
        )
        print(len(latest), len(pinned))


    if __name__ == "__main__":
        asyncio.run(main())
    ```

`previous_run` and `--from-run` take the same reference forms:

| Pass | Matches |
|---|---|
| `latest` | The newest run in `.evaluatorq/sim-runs/` by modification time |
| A file name, such as `refund-bot_20261015-093012` | That file, with or without `.json`. Auto-saved files are named `<run-name>_<UTC time YYYYmmdd-HHMMSS>.json` |
| A run name, such as `refund-bot` | The newest run whose file name is `<that name>_<timestamp>`, as it appears in the `File` column. The name in the file is the run name lowercased, with every character other than letters, digits, `-` and `_` replaced by `_`, repeated `_` collapsed into one, leading and trailing `_` stripped, and the result cut to 64 characters, so pass that form, not the name you gave, or copy the stem from the `File` column of `eq sim runs`. A shorter name also matches longer names that start with it plus `_`, so `refund` matches `refund_bot_<timestamp>` runs; pass the full name |
| A run id prefix, such as `3f9a1c2e` | The run with that id, which is the saved file's `run_id` field (`eq sim runs` does not print it, and `report_id` in `eq sim runs --json` is a different value; prefer the file name). A prefix works if it is at least 8 characters and matches one run |
| A path | That file, wherever it lives |

A timestamp on its own does not match; use the whole file name. If a name matches several runs, the newest wins. An id prefix that matches several runs raises `ReplayError`, so use a longer prefix. `latest` on an empty store raises `ReplayError: No saved simulation runs found in <runs directory> — nothing to replay.`

Replay reuses the stored cases and the stored turn limit. It does not restore the evaluators: pass `--evaluator` or `evaluator_names`, or the defaults run. Pass `--max-turns` or `max_turns` to override the stored limit. The stored cases are the base cases, one per persona and scenario pair, even when the saved run used `repetitions`. Replay restores the stored `repetitions` the same way as the turn limit; pass `--repetitions` or `repetitions` to override it.

## Where to next

- [Cases from production traces](simulation-from-traces.md): build cases from real conversations.
- [`eq sim` reference](../cli-reference/simulation.md): every flag of `generate`, `simulate`, `upload-dataset` and `runs`.
