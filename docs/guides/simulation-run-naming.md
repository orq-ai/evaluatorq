# Naming a simulation run and where it lands

A simulation run carries a **name**, an optional **description**, and a **destination** — a local JSON file, an Experiment in your Orq workspace, or both. The name is not a label: it decides which Experiment the results are added to.

Reach for this page when runs arrive in Orq under names nobody chose, when you want them filed under a particular Orq project, when an upload disappeared without an error, or when a call raised `ValueError` naming two keywords before it ran anything. Nothing here is required to make a run succeed. Leaving `run_name` unset is the one default that costs you later, and the rest are conveniences.

**The examples on this page upload to your Orq workspace.** Every `simulate()` call below makes live user-simulator and judge calls, and with `ORQ_API_KEY` set each one creates or joins a real Experiment. Add `upload_results=False` to any of them to keep the run local.

| Keyword | What it sets | Default when unset | CLI form |
|---|---|---|---|
| `run_name` | the run's name, and so the Experiment it joins | the local file is named `sim`; the uploaded Experiment is named `simulation-<YYYYmmdd-HHMMSS>-<8 hex>`, both UTC | `--name` |
| `experiment_description` | the uploaded Experiment's description | no description | config key only |
| `orq_folder_path` | the `"<project>/<folder>"` the Experiment is filed under | the workspace root | config key only |
| `upload_results` | whether to upload at all | `True`, so a run uploads whenever `ORQ_API_KEY` is set | config key only |
| `save` | whether the run is written locally | `SaveMode.NONE` from Python; the CLI saves by default | `--save` |
| `report_path` | where the full `SimulationRun` JSON goes, instead of the run store | the run store, under `save=SaveMode.FINAL` | `--report` |

Three of the six have no command-line flag of their own — `experiment_description`, `orq_folder_path` and `upload_results`. On the CLI they are `--config` keys, under exactly these names. An unknown key is rejected before the run starts, and the schema command lists every accepted one:

```bash
eq sim schema --command simulate | grep -E '"(run_name|experiment_description|orq_folder_path|upload_results)"'
```

`save` and `report_path` decide the local side only; what the saved file contains is the [output reference](agent-simulation-output.md#where-the-output-lands). **`report_path` on its own writes nothing.** It is read only when `save` is set, so `simulate(report_path="out.json")` with the default `SaveMode.NONE` produces no file and no warning — pass both.

## `run_name` picks the Experiment, it does not only label it

Two runs that share a `run_name` land in the **same** Orq Experiment, as two runs inside it. The experiment id in the logged URL is identical and only `runId` changes. One Experiment holding a run per attempt is what lets the Orq UI put them beside each other, so this is the mechanism behind comparing a prompt change against last week: keep the name, change the agent.

This example runs the same case twice under one name and reads the Experiment URL back out of each saved run file:

```python
import asyncio
import json

from evaluatorq import SaveMode
from evaluatorq.simulation import (
    CommunicationStyle,
    Message,
    Persona,
    Scenario,
    get_sim_runs_dir,
    simulate,
)

PERSONA = Persona(
    name="Dana",
    patience=0.6,
    assertiveness=0.5,
    politeness=0.7,
    technical_level=0.4,
    communication_style=CommunicationStyle.terse,
    background="Shopper waiting on a refund for a cancelled order.",
)
SCENARIO = Scenario(name="Refund status", goal="Find out when the refund lands.")


async def support_agent(messages: list[Message]) -> str:
    """The agent under test. Replace this with your own."""
    return "Your refund is approved and should land in three business days."


async def main() -> None:
    for _ in range(2):
        await simulate(
            run_name="refund-status-sim",
            experiment_description="Refund flow, after the prompt change",
            target=support_agent,
            personas=[PERSONA],
            scenarios=[SCENARIO],
            max_turns=1,
            save=SaveMode.FINAL,
            # Skip the summary and recommendation LLM calls; neither affects naming.
            executive_summary=False,
            recommendations=False,
        )
    # get_sim_runs_dir() is .evaluatorq/sim-runs/, or sim-runs/ under EVALUATORQ_DIR.
    for path in sorted(get_sim_runs_dir().glob("*.json")):
        saved = json.loads(path.read_text())
        print(path.name, "->", saved["experiment_url"])


asyncio.run(main())
```

```console
refund-status-sim_20261221-072826.json -> https://my.orq.ai/<workspace>/experiments/01MABR0VEAT0D1AA6CG0SKBWH4?runId=01MABR0VEAT0D1AA6CFP9N64Q7
refund-status-sim_20261221-072830.json -> https://my.orq.ai/<workspace>/experiments/01MABR0VEAT0D1AA6CG0SKBWH4?runId=01MABR0ZY284ZFK6WE0FHDSKVJ
```

Two local files, one experiment id, two run ids.

The local file is `<slug>_<YYYYmmdd-HHMMSS>.json`, where the slug is `run_name` lower-cased with every character outside `a-z`, `0-9`, `-` and `_` replaced by `_`, cut to 64, and the timestamp is UTC. **The Experiment keeps the name you passed, unslugged**, so `run_name="Refund Status Sim"` uploads as `Refund Status Sim` and saves as `refund_status_sim_<timestamp>.json` — pass a name that is already slug-safe if you want the two sides to read alike. Two runs that finish in the same second get `_001` before the `.json`, so the run store never collapses them; `report_path` does, because it writes the path you gave verbatim and overwrites what is there.

**A name is resolved across the whole workspace, not inside your project.** A `run_name` a colleague already used joins *their* Experiment, so pick names nobody else would choose for a different agent. Where that Experiment sits in a project your key cannot reach, the platform refuses the upload — the next section covers how a refused upload looks and how to detect it.

The run's own `run_id` field is **not** the `runId` in that URL: it is a client-minted uuid hex that groups the conversation traces, while the platform's run id only ever appears inside `experiment_url`. There is no separate `experiment_id` field either, so a script that wants the Experiment id parses it out of the URL.

`experiment_description` is metadata and nothing branches on it: it becomes the Experiment's description in the Orq UI, is ignored entirely when `upload_results=False`, and never reaches the local file.

## An unnamed run gets two unrelated names

The local file and the uploaded Experiment fall back to different values, so an unnamed run is filed twice under two names that do not match each other:

```python
import asyncio

from evaluatorq import SaveMode
from evaluatorq.simulation import (
    CommunicationStyle,
    Message,
    Persona,
    Scenario,
    get_sim_runs_dir,
    simulate,
)

PERSONA = Persona(
    name="Dana",
    patience=0.6,
    assertiveness=0.5,
    politeness=0.7,
    technical_level=0.4,
    communication_style=CommunicationStyle.terse,
    background="Shopper waiting on a refund for a cancelled order.",
)
SCENARIO = Scenario(name="Refund status", goal="Find out when the refund lands.")


async def support_agent(messages: list[Message]) -> str:
    return "Your refund is approved and should land in three business days."


async def main() -> None:
    await simulate(
        target=support_agent,
        personas=[PERSONA],
        scenarios=[SCENARIO],
        max_turns=1,
        save=SaveMode.FINAL,
        executive_summary=False,
        recommendations=False,
    )
    # Scoped to the unnamed run, so earlier runs in the store do not show up.
    for path in sorted(get_sim_runs_dir().glob("sim_*.json")):
        print("saved:", path.name)


asyncio.run(main())
```

```console
saved: sim_20261221-072838.json
```

The file comes out as `sim_<YYYYmmdd-HHMMSS>.json` while the Experiment is named `simulation-<YYYYmmdd-HHMMSS>-<8 hex>`. Nothing warns, `eq sim runs` lists every such file under `sim`, and because each unnamed run gets a fresh timestamp-and-hex name, none of them share an Experiment — so they are never offered as name matches in the dashboard's [run comparison](../dashboard.md#sim-compare) and cannot be told apart in a list.

**The CLI has the same split**, and exposes it harder: `eq sim simulate --help` documents the identical `sim` and `simulation-<timestamp>-<id>` fallbacks, and `--save` defaults on, so a CLI run without `--name` writes the mismatched pair to disk where a Python run without `save=` would have written nothing. Pass `--name` and both sides agree.

Renaming afterwards does not adopt the orphans. The name picks the Experiment at upload time, so re-running under the right name starts a fresh one and the earlier rows stay where they landed.

## Put the Experiment in a project and folder

`orq_folder_path` files the uploaded Experiment under a project instead of at the workspace root. It takes `"<project>/<folder>"`, or a project on its own — the folder half is optional, and a folder that does not exist yet is created. Nothing validates the path locally; it is passed straight to the platform, so the platform's answer is the only answer.

The project has to be one your `ORQ_API_KEY` can reach, and the key alone decides that. List the ones it can before you spend a run on a guess:

```python
from evaluatorq.common.orq_client import resolve_orq_client

for project in resolve_orq_client().projects.list().data:
    print(project.name, "|", project.key)
```

Pass the project's `name`, the form every example here uses. A misspelled **keyword** is caught before any model call — `simulate()` raises `TypeError: ... Did you mean 'orq_folder_path'?` and `--config` rejects the payload with `unknown key(s)` — but a misspelled **project** is not, which is what the rest of this section is about.

**A refused upload does not fail the run.** The platform rejects the path, evaluatorq logs a `WARNING`, and the call returns its results and exits `0`. The run file still gets written, with `experiment_url` set to `None` — and that field, not the log, is how a script or a CI job detects it:

```python
import asyncio
import json

from evaluatorq import SaveMode
from evaluatorq.simulation import (
    CommunicationStyle,
    Message,
    Persona,
    Scenario,
    get_sim_runs_dir,
    simulate,
)

PERSONA = Persona(
    name="Dana",
    patience=0.6,
    assertiveness=0.5,
    politeness=0.7,
    technical_level=0.4,
    communication_style=CommunicationStyle.terse,
    background="Shopper waiting on a refund for a cancelled order.",
)
SCENARIO = Scenario(name="Refund status", goal="Find out when the refund lands.")


async def support_agent(messages: list[Message]) -> str:
    return "Your refund is approved and should land in three business days."


async def main() -> None:
    results = await simulate(
        run_name="refund-status-sim-scoped",
        # No such project for this key, which is the point.
        orq_folder_path="Example Project/Simulations",
        target=support_agent,
        personas=[PERSONA],
        scenarios=[SCENARIO],
        max_turns=1,
        save=SaveMode.FINAL,
        executive_summary=False,
        recommendations=False,
    )
    print("returned:", len(results), "result(s)")
    saved = json.loads(sorted(get_sim_runs_dir().glob("refund-status-sim-scoped*.json"))[-1].read_text())
    print("experiment_url:", saved["experiment_url"])


asyncio.run(main())
```

The rejection names the path it refused, and the saved run shows the upload never happened:

```console
2026-12-21 07:43:10.547 +00:00 | WARNING  | evaluatorq.send_results:send_results_to_orq:209 - Could not send results to Orq platform (400 Bad Request): {"code":3,"message":"path \"Example Project/Simulations\" targets a project outside this API key's scope","details":[... reason OPTIMIZATION_EXPERIMENTS_PATH_OUTSIDE_KEY_SCOPE ...]}
returned: 1 result(s)
experiment_url: None
```

`experiment_url is None` is the check worth asserting on, and in CI it is the only one: `eq sim simulate -q` suppresses both the success line and the warning, so a job that greps the log for either finds nothing whether the upload landed or not. It is also the same answer whatever went wrong — a path outside the key's scope, a credential the platform refused, or `upload_results=False`. Reading the log tells you which, and the log carries a third case this check does not distinguish either: when the platform registers fewer rows than were sent, the upload succeeds and a separate `WARNING` names both counts, so `experiment_url` is set and rows are still missing from the Explorer.

To keep a run off the platform deliberately, pass `upload_results=False` — [Common mistakes](agent-simulation.md#common-mistakes) covers what that does and does not suppress.

## Five keywords have two accepted spellings

Each of these options answers to an older name as well as its current one. Both spellings work and neither is removed:

| Current name | Also accepted | What it sets |
|---|---|---|
| `run_name` | `evaluation_name` | the run's name, and so the Experiment it joins |
| `experiment_description` | `evaluation_description` | the uploaded Experiment's description |
| `orq_folder_path` | `orq_results_path` | the `"<project>/<folder>"` the Experiment is filed under |
| `raise_on_execution_failure` | `exit_on_failure` | whether an errored or timed-out conversation fails the run. `True` by default, raising `SimulationDroppedError` |
| `report_path` | `report` | the path the full `SimulationRun` JSON is written to |

Prefer the current name: it is the spelling `SimulationRun` records and the one the [`--config` reference](../cli-reference/simulation.md) uses.

**Supplying both spellings of one option with values that differ raises `ValueError` before any conversation starts.** Matching values are accepted. In Python the check compares the values exactly as given, so a `str` and a `Path` naming the same file count as different:

```python
import asyncio
from pathlib import Path

from evaluatorq.simulation import Message, simulate


async def agent(messages: list[Message]) -> str:
    return "hello"


async def main() -> None:
    conflicts = [
        {"evaluation_name": "nov-run", "run_name": "dec-run"},
        {"evaluation_description": "old", "experiment_description": "new"},
        {"orq_results_path": "A/One", "orq_folder_path": "B/Two"},
        {"exit_on_failure": True, "raise_on_execution_failure": False},
        # Same file, two types — still a conflict in Python.
        {"report": "out.json", "report_path": Path("out.json")},
    ]
    for kwargs in conflicts:
        try:
            await simulate(target=agent, **kwargs)
        except ValueError as exc:
            print(exc)


asyncio.run(main())
```

```console
run_name and evaluation_name must match when both are supplied
evaluation_description and experiment_description must match when both are supplied
orq_results_path and orq_folder_path must match when both are supplied
exit_on_failure and raise_on_execution_failure must match when both are supplied
report and report_path must match when both are supplied
```

A `--config` file is rejected for the same conflicts, with one difference: `report` and `report_path` are both typed as paths there, so `"out.json"` and `Path("out.json")` arrive as one value and the last pair cannot conflict through a config file at all.

## Where to next

- [Agent simulation output reference](agent-simulation-output.md#where-the-output-lands) — what the saved `SimulationRun` file contains and how to read it.
- [Reuse and replay cases](simulation-replay.md) — `previous_run=` reads the files `save=SaveMode.FINAL` writes.
- [Behaviour fields on generated cases](simulation-behaviour-generated.md) — what the generators put in a case before you name the run that uses it.
- [CLI reference: `eq sim`](../cli-reference/simulation.md) — every flag, and the `--config` keys that have no flag.
