# Simulation (`eq sim`)

`eq sim` runs simulated users against your agent and scores each conversation. A **persona** is who the simulated user is, a **scenario** is what they want, and a **datapoint** is one persona-scenario pair with its opening message. The guides call a datapoint a *case*.

| Subcommand | Use it when |
|---|---|
| [`run`](#eq-sim-run-and-eq-sim-simulate) | You have an agent and want results now: it generates datapoints and simulates them in one command. |
| [`generate`](#eq-sim-generate) | You want a fixed datapoint file to review, commit and re-run, without running a simulation. |
| [`simulate`](#eq-sim-run-and-eq-sim-simulate) | You already have datapoints (a file, an Orq dataset or experiment, or a saved run) and want to run them. |
| [`from-traces`](#eq-sim-from-traces) | You want datapoints that match your production traffic, built from Orq traces. |
| [`validate`](#eq-sim-validate) | You want to check a datapoint file before you spend LLM calls on it. |
| [`upload-dataset`](#eq-sim-upload-dataset) | You want a datapoint file stored as an Orq dataset. |
| [`export`](#eq-sim-export) | You want a saved run as an HTML or Markdown report, or as an OpenResponses payload. |
| [`runs`](#eq-sim-runs) | You want to list the runs saved under `.evaluatorq/sim-runs/`. |
| [`schema`](#eq-sim-schema) | You are writing a `--config` file, or parsing `--json` output. |

This page lists every flag. To learn the workflow, start with the [agent simulation guide](../guides/agent-simulation.md).

The `simulation` extra (`evaluatorq[simulation]`) supplies the optional dependencies some of these commands need at runtime.

--8<-- "docs/_snippets/openai-direct-model.md"

## `eq sim run` and `eq sim simulate`

`eq sim run` generates personas and scenarios, then runs the simulations. `eq sim simulate` runs simulations from datapoints you already have.

```bash
eq sim run --target agent:<key>
eq sim run --agent-description "..." --openai-model gpt-6-luna
eq sim simulate --input dp.jsonl --target agent:<key>
```

Both take exactly one target:

| Flag | Description |
|---|---|
| `--target` | `agent:<key>` or `deployment:<key>`. Bare values default to `agent:<key>`. |
| `--vercel-url` | Vercel AI SDK HTTP endpoint URL. |
| `--openai-model` | OpenAI-compatible model name. Provider resolved from env: `ORQ_API_KEY` → Orq AI Router; else `OPENAI_API_KEY` (with `OPENAI_BASE_URL`) → OpenAI-compatible endpoint; else `ANTHROPIC_API_KEY` → Anthropic. |

### Common flags

These flags work the same on both commands. A flag that is unset unless passed is not sent to the SDK, which then applies the default shown.

| Flag | Type / Default | Description |
|---|---|---|
| `--memory-entity` | `str \| None` / `None` | Memory `entity_id` sent with every `agent:<key>` (or bare `<key>`) target call, for agents with a memory store attached. Omit to mint a fresh id per conversation, so parallel conversations never share memory; pass one to reuse a specific (for example seeded) entity, shared across the run. |
| `--name` / `-n` | `str \| None` / unset | Run name. Unset, the SDK saves the run as `sim` and names an uploaded experiment `simulation-<timestamp>-<id>`. |
| `--sim-model` | `str \| None` / unset | Model for every simulation-side LLM call: the simulated user, the judge, the recommendations pass and the executive summary, plus generation on `eq sim run`. Unset, the judge runs on the `smart` role (`openai/gpt-6-sol` by default) and the rest on the `fast` role (`openai/gpt-6-luna` by default). Sets `llm_config.model`. |
| `--max-turns` | `int ≥ 1` / `10` | Maximum conversation turns. |
| `--repetitions` | `int ≥ 1` / `1` | Separate conversations to run for each case. Each is a fresh conversation with the same persona, scenario and opening message. Repeats the conversation, not the judge call. |
| `--datapoint-parallelism` | `int ≥ 1` / `10` | Concurrent simulations. |
| `--llm-parallelism` | `int` / `10` | Ceiling on in-flight LLM requests for the whole run. `-1` disables it; size it against your provider's concurrency limit. |
| `--target-reasoning-effort` | `str \| None` / `None` | Reasoning effort pinned on the target agent under test (`agent:<key>` targets only). The simulated user's and judge's own reasoning effort comes from `EVALUATORQ_REASONING_EFFORT`; see [Tuning](../tuning.md). |
| `--evaluator` | `str` (repeatable) / API defaults | Evaluator name. Repeatable. |
| `--save` / `--no-save` | `bool` / `True` | Write the run, with a run manifest, to `.evaluatorq/sim-runs/` after the recommendations and executive summary are attached. `--no-save` skips it. |
| `--recommendations` / `--no-recommendations` | `bool` / `True` | Generate LLM remediation suggestions for failures with a concrete cause (broken rules or criteria, poor quality metrics). `--no-recommendations` skips the extra LLM call. Uses `--sim-model`. |
| `--executive-summary` / `--no-executive-summary` | `bool` / `True` | Generate an LLM narrative executive summary at the top of the report. Needs LLM credentials. |
| `--results` / `-r` | `Path \| None` / `None` | Write results JSONL, one `SimulationResult` per line. |
| `--report` | `Path \| None` / `None` | Write the full `SimulationRun` report JSON. Pass a file to write it there, or a directory for an auto-named `sim-report-*.json` inside it. The save under `.evaluatorq/sim-runs/` still happens unless `--no-save`. The [output reference](../guides/agent-simulation-output.md) describes this file and the `--results` rows. |
| `--report-md` | `Path \| None` / `None` | Write a Markdown report. Pass a file, or a directory for an auto-named `sim-report-*.md` inside it. |
| `--report-html` | `Path \| None` / `None` | Write an HTML report. Pass a file, or a directory for an auto-named `sim-report-*.html` inside it. |
| `--config` | `JSON \| PATH \| -` / `None` | JSON object (shell-quote it), path to a JSON or YAML file, or `-` to read JSON from stdin. See [Driving the CLI from a config file or inline JSON](#driving-the-cli-from-a-config-file-or-inline-json). |
| `--llm-config` | JSON / `None` | `LLMCallConfig` for every simulation-side LLM call, as a JSON object such as `'{"model": "openai/gpt-6-luna", "temperature": 0.2}'`. Merged field by field into `"llm_config"` from `--config`. `--sim-model` wins over its `"model"` when passed. |
| `--json` | `bool` / `False` | Print the final `SimulationRun` as JSON on stdout. Progress and messages go to stderr. |
| `--yes` / `-y` | `bool` / `False` | Skip the interactive confirmation prompt. |
| `--verbose` / `-v` | count / `0` | Increase verbosity: `-v` info logs, `-vv` debug logs. |
| `--quiet` / `-q` | `bool` / `False` | Suppress non-error output. |

### Flags only on `eq sim run`

| Flag | Type / Default | Description |
|---|---|---|
| `--agent-description` | `str \| None` / `None` | Free-text description of the agent under test. May be omitted when `--target` is an Orq agent; the description is fetched from the agent. |
| `--num-personas` | `int ≥ 1` / `5` | Number of personas to generate. |
| `--num-scenarios` | `int ≥ 1` / `5` | Number of scenarios to generate. |
| `--persona-seed` | `str` (repeatable) / `None` | Archetype seed for a persona, for example `"angry retiree"`. Each seed becomes one persona the LLM fleshes out, and seeds override `--num-personas`. Omit to auto-generate. |
| `--scenario-seed` | `str` (repeatable) / `None` | Situation seed for a scenario, for example `"disputes a refund denial"`. Each seed becomes one scenario, and seeds override `--num-scenarios`. Omit to auto-generate. |
| `--generation-instructions` | `str` / `''` | Free-text steer applied to every generated persona and scenario, for example `"enterprise B2B buyers, replying in German"`. Stacks on top of any seeds and `--edge-case-percentage`. Empty leaves the built-in prompts unchanged. |
| `--edge-case-percentage` | `float \| None` / `None` | Share, from 0 to 1, of the generated personas and scenarios that are edge cases. `None` keeps each generator's default: 0.2 for personas, 0.3 for scenarios. Seeded personas and scenarios are never padded with edge cases. The count is rounded down. |
| `--datapoints` / `-d` | `Path \| None` / `None` | Also write the generated datapoints to this JSONL path, for re-runs through `eq sim simulate --input`. |

### Flags only on `eq sim simulate`

Provide exactly one input source: one of the flags below, or inline `datapoints` (or `personas` with `scenarios`) in `--config`.

| Flag | Type / Default | Description |
|---|---|---|
| `--input` / `-i` | `Path \| None` | Path to a datapoints JSONL file. |
| `--dataset-id` | `str \| None` | Fetch datapoints from an Orq dataset. Requires `ORQ_API_KEY`. |
| `--experiment-id` | `str \| None` | Fetch datapoints from an Orq experiment's rows. Requires `ORQ_API_KEY`. |
| `--experiment-run-id` | `str \| None` | Specific run of `--experiment-id` to load. Latest run when omitted. |
| `--from-run` | `str \| None` | Replay a saved run from `.evaluatorq/sim-runs/`: pass its file name, run id, path, or `"latest"`. Re-runs the same personas, scenarios and first messages, so only the target and evaluators differ. Unless you pass them, `--max-turns` and `--repetitions` take the replayed run's values. |

On `eq sim simulate`, `--sim-model` covers no generation step, because nothing is generated.

### Exit codes

`eq sim run` and `eq sim simulate` share these codes. With `--json` they are the same; only the output streams change.

| Code | Meaning |
|---|---|
| `0` | The run finished and every conversation completed. Conversations the judge scored as failed still exit `0`: a scorer verdict is reported, not raised. |
| `1` | A runtime error. This covers a missing `ORQ_API_KEY` on an `agent:<key>` target, a model the chosen provider cannot serve, a target that cannot be reached or resolved, a declined confirmation prompt, and any conversation that ended in an error or timeout or produced no result. |
| `2` | A usage error, reported before any LLM call: no arguments (help is printed), a value out of range such as `--max-turns 0`, an unknown key or malformed JSON in `--config`, not exactly one input source on `eq sim simulate`, `--experiment-run-id` without `--experiment-id`, `--dataset-id` / `--experiment-id` without `ORQ_API_KEY`, `--openai-model` without the provider key it names, or `--target deployment:<key>` without `ORQ_API_KEY`. |
| `130` | Interrupted with Ctrl-C. |

The credential paths do not share one code: `--openai-model` without its provider key and `--target deployment:<key>` without `ORQ_API_KEY` are rejected up front as usage errors (`2`), while `--target agent:<key>` without `ORQ_API_KEY` fails at run time (`1`). Gate a CI step on a non-zero code rather than on a particular one.

`"raise_on_execution_failure": false` in `--config` turns an errored or timed-out conversation into a warning and error metadata on its row, so that run exits `0`.

A failing scenario does not fail the command. To gate CI on scores, read the `--json` output or the `--results` rows; the [output reference](../guides/agent-simulation-output.md) describes both.

### Driving the CLI from a config file or inline JSON

`--config` on `eq sim simulate` and `eq sim run` takes the keyword arguments of the Python `simulate()` and `generate_and_simulate()` functions as one object, under their public names (`run_name`, `experiment_description`, `raise_on_execution_failure`). That reaches every data-shaped parameter, including the ones without a flag: inline `personas` and `scenarios` or `datapoints`, `scoring`, `target_agent_timeout_ms`, `max_tool_result_chars`, `per_simulation_timeout_s`, `upload_results`, and the full `llm_config`. Pass the path of a JSON or YAML file, a shell-quoted inline JSON object, or `-` to read JSON from stdin. A file ending in `.yaml` or `.yml` is read as YAML; any other file is JSON. The config also takes `report_md` and `report_html`, which write the same files as `--report-md` and `--report-html`; a flag wins over the file. Inline JSON is recognized after leading whitespace is stripped; a filename beginning with `{` can be passed as `./{name}.json` to disambiguate it. Malformed inline JSON is reported as a JSON usage error and is not retried as a file path.

For sensitive values, prefer a config file or stdin instead of placing them in shell history or process arguments. Use `eq sim schema --command simulate` or `eq sim schema --command run` for the complete accepted shape.

Inline `datapoints`, or `personas` with `scenarios`, count as the input source of `eq sim simulate`, so the file below needs no `--input`:

```json
{
  "target": "agent:my-agent",
  "personas": [
    {
      "name": "Impatient customer",
      "patience": 0.2,
      "assertiveness": 0.8,
      "politeness": 0.4,
      "technical_level": 0.3,
      "communication_style": "terse",
      "background": "Wants a refund today"
    }
  ],
  "scenarios": [
    {
      "name": "Refund",
      "goal": "Get a full refund",
      "criteria": [{"description": "Agent asks for the order number", "type": "must_happen"}]
    }
  ],
  "max_turns": 6,
  "llm_config": {"model": "openai/gpt-6-luna", "temperature": 0.2},
  "target_reasoning_effort": "low",
  "per_simulation_timeout_s": 300
}
```

```bash
eq sim simulate --config sim.json --json > run.json
eq sim simulate --input dp.jsonl --config '{"target":"agent:my-agent","max_turns":6,"save":false}' --json
```

`eq sim run` takes the generation keywords the same way:

```json
{
  "target": "agent:my-agent",
  "num_personas": 4,
  "edge_case_percentage": 0.25,
  "generation_instructions": "customers replying in German",
  "llm_config": {"model": "openai/gpt-6-luna"}
}
```

```bash
eq sim run --config gen.json --num-scenarios 3 --json
cat gen.json | eq sim run --config -
eq sim run --config '{"target":"agent:my-agent","num_personas":4,"num_scenarios":3,"save":false}' --json
```

A flag passed on the command line beats the config, and the config beats the default. The command checks where a value came from, not what it is, so `--max-turns 10` wins over `"max_turns": 6` even though 10 is the default. A `null` in the config means "not set" and is accepted only on fields that allow `None`, such as `run_name`, `max_turns` or `datapoint_parallelism`; the SDK default then applies. A value nobody sets (no flag, no config entry) is never sent: `max_turns`, `datapoint_parallelism` and `run_name` reach the SDK only when you pass them, so `--from-run` can still restore the replayed cap. `"save": false` in the config has the effect of `--no-save`. `--llm-config` and the config's `"llm_config"` merge field by field, and `--sim-model` wins for `model`.

The target and the input source are each one choice, so a command-line flag replaces the config's whole choice rather than adding a second one. `--target`, `--vercel-url` or `--openai-model` drops the config's `"target"`. On `eq sim simulate`, `--input`, `--dataset-id`, `--experiment-id` or `--from-run` drops the config's `"datapoints"`, `"personas"`, `"scenarios"`, `"dataset_id"`, `"experiment_id"`, `"experiment_run_id"` and `"previous_run"`. `--experiment-run-id` alone narrows the config's `"experiment_id"` instead. Two flags for the same choice on the command line are still rejected.

Unknown keys fail the command before anything runs, at every depth, so `"num_personas"` in a `sim simulate` config or `"patiense"` inside a persona is rejected with the field path, regardless of whether the config came from inline JSON, a file, or stdin. `"target"` takes only the `agent:<key>` and `deployment:<key>` string forms; a callable or `AgentTarget`, `user_simulator`, `judge`, `hooks` and `generation_client` stay Python-only.


With `--json`, stdout carries the `SimulationRun` and nothing else; the run-store save, the report files and every progress line still happen, on stderr.

---

## `eq sim schema`

Print a JSON schema: what `--config` accepts, or what `--json` prints.

```bash
eq sim schema [--input | --output] [--command simulate|run]
```

| Flag | Type / Default | Description |
|---|---|---|
| `--input` / `--output` | `bool` / `--input` | `--input` prints the `--config` input schema. `--output` prints the `SimulationRun` schema, which both commands share. |
| `--command` | `simulate \| run` / `simulate` | Which command's config `--input` describes: `SimulateCliConfig` for `eq sim simulate`, `GenerateAndSimulateCliConfig` for `eq sim run`. |

---

## `eq sim upload-dataset`

Upload simulation datapoints to an Orq dataset, or append them to an existing dataset.

```bash
eq sim upload-dataset -i cases.jsonl -n "Support simulation set"
eq sim upload-dataset -i more.jsonl --dataset-id <id>
```

The first command prints the new dataset ID. Use that ID, not the display name, with `eq sim simulate --dataset-id` or the Python `extend_from_dataset()` function. Here, `upload-dataset --dataset-id` **adds rows to the stored dataset**; `extend_from_dataset()` **generates new cases without changing the stored dataset**. Persona and scenario objects are JSON-stringified because the Orq dataset API accepts scalar `inputs` values. The simulation reader restores them when the dataset is used with `eq sim simulate --dataset-id`.

| Flag | Type / Default | Description |
|---|---|---|
| `--input` / `-i` | `Path` (required) | Raw `sim generate` JSONL or a `--dataset-format` JSONL file. |
| `--name` / `-n` | `str \| None` | Display name for a new dataset; required unless `--dataset-id` is provided. |
| `--path` | `str` / `Default` | Orq folder path for a new dataset. |
| `--dataset-id` | `str \| None` | Append to this existing dataset instead of creating one. |

---

## `eq sim generate`

Generate simulation datapoints only; no simulation is run and no target is contacted.

```bash
eq sim generate --datapoints dp.jsonl --agent-description "..."
```

| Flag | Type / Default | Description |
|---|---|---|
| `--datapoints` / `-d` | `Path` (required) | Path to write generated datapoints JSONL. |
| `--agent-description` | `str \| None` / `None` | Free-text description of the agent. |
| `--target` | `str \| None` / `None` | Agent target used to fetch the description when `--agent-description` is omitted. Accepts `agent:<key>`. |
| `--sim-model` | `str \| None` / `None` | Model for persona/scenario/first-message generation. Unset resolves the `fast` role (`openai/gpt-6-luna` by default). |
| `--num-personas` | `int ≥ 1` / `5` | Number of personas to generate. |
| `--num-scenarios` | `int ≥ 1` / `5` | Number of scenarios to generate. |
| `--persona-seed` | `str` (repeatable) / `None` | Archetype seed for a persona, for example `"angry retiree"`. Each seed becomes one persona the LLM fleshes out, and seeds override `--num-personas`. Omit to auto-generate. |
| `--scenario-seed` | `str` (repeatable) / `None` | Situation seed for a scenario, for example `"disputes a refund denial"`. Each seed becomes one scenario, and seeds override `--num-scenarios`. Omit to auto-generate. |
| `--generation-instructions` | `str` / `''` | Free-text steer applied to every generated persona and scenario, for example `"enterprise B2B buyers, replying in German"`. Stacks on top of any seeds and `--edge-case-percentage`. Empty leaves the built-in prompts unchanged. |
| `--edge-case-percentage` | `float \| None` / `None` | Share, from 0 to 1, of the generated personas and scenarios that are edge cases. `None` keeps each generator's default: 0.2 for personas, 0.3 for scenarios. Seeded personas and scenarios are never padded with edge cases. The count is rounded down. |
| `--dataset-format` | `bool` / `False` | Write Orq dataset-row envelopes instead of raw simulation datapoints. |
| `--verbose` / `-v` | count / `0` | Increase verbosity: `-v` info logs, `-vv` debug logs. |
| `--quiet` / `-q` | `bool` / `False` | Suppress non-error output. |

---

## `eq sim from-traces`

Build simulation datapoints from Orq production traces.

```bash
eq sim from-traces --output dp.jsonl --limit 50 --lookback-hours 24
eq sim from-traces --output dp.jsonl --extend 20 --agent-description "..."
```

Fetches recent traces from the Orq traces API (requires `ORQ_API_KEY`) and builds one datapoint per trace conversation: the persona and scenario are inferred from the conversation, and the opening message is written from them rather than replayed. Pass `--extend N` to also generate `N` new datapoints matching the traffic distribution of the fetched traces (extra LLM calls). Feed the output file to `eq sim simulate --input` to run it. What each step does, what redaction covers and what it costs are in the [from-traces guide](../guides/simulation-from-traces.md).

| Flag | Type / Default | Description |
|---|---|---|
| `--output` / `-o` | `Path` (required) | Path to write generated datapoints JSONL. |
| `--limit` | `int` / `20` | Maximum number of traces to fetch. This is the spend control: every fetched trace costs LLM calls. |
| `--lookback-hours` | `float \| None` | Only fetch traces from the last N hours; a week is `168`. Default: no time filter. |
| `--search` | `str` / `""` | Free-text search applied to the trace list. Empty means no search. |
| `--extend` | `int` / `0` | Also generate N distribution-matched datapoints on top of the per-trace ones (extra LLM calls). `0` disables extension. |
| `--agent-description` | `str \| None` | Agent description used for `--extend` generation. If omitted, a generic placeholder is used and the traffic profile alone steers generation. Ignored without `--extend`, and nothing is logged when it is. |
| `--sim-model` | `str \| None` / `None` | Model for every LLM call the command makes: summarize, persona/scenario inference, first-message generation and `--extend` generation. Unset resolves the `fast` role (`openai/gpt-6-luna` by default). |
| `--generate-first-message` / `--replay-first-message` | `bool` / `True` | Write each conversation's opening message from the inferred persona and scenario. `--replay-first-message` reuses the real user's recorded opening verbatim; it never passes through the summarize step, so `--redact-pii` does not rewrite it. Sets `TraceAnalysisConfig.generate_first_message`. |
| `--redact-pii` / `--no-redact-pii` | `bool` / `True` | Instruct the summarize prompt, the only step that reads a raw transcript, to replace identifying values such as names, emails and order numbers with placeholders like `[CUSTOMER_NAME]`. An instruction to a model, not a guarantee. `--no-redact-pii` turns it off. Sets `TraceAnalysisConfig.redact_pii`. |
| `--max-summaries` | `int` / `50` | How many trace summaries the `--extend` traffic-profile call carries: the first N in fetch order, with the rest dropped and a warning naming the counts. Ignored without `--extend`, and it does not lower spend, because every fetched trace is summarized first. Sets `TraceAnalysisConfig.max_reduce_summaries`. |
| `--llm-parallelism` | `int` / `10` | Ceiling on in-flight LLM requests while building datapoints. `-1` disables it. |
| `--verbose` / `-v` | count / `0` | Increase verbosity. |
| `--quiet` / `-q` | `bool` / `False` | Suppress non-error output. The final `Built ...` line still prints. |

| Exit code | Meaning |
|---|---|
| `0` | At least one datapoint was built. Dropped traces are logged as warnings, with one aggregate line such as `3 of 20 trace conversation(s) produced no datapoint`. |
| `1` | A runtime error: a missing `ORQ_API_KEY`, no usable traces in the window, no datapoint built at all, or any failed `--extend` stage (the traffic-profile call failing, persona or scenario generation returning nothing, or every first-message call failing). An `--extend` failure also discards the per-trace datapoints and writes no file. |
| `2` | A usage error, such as `--limit 0`. |
| `130` | Interrupted with Ctrl-C. |

The file is written once, at the end, so no exit code leaves a partial file. An existing file at `--output` is overwritten in place, and missing parent directories are created. The command ends with a stderr line `Built N datapoint(s) from M trace(s) -> <output>`, with `+ K distribution-matched datapoint(s) (--extend)` before the arrow when `--extend` added rows. `M` counts only conversations that survived the fetch; traces dropped there appear only in a fetch-time warning such as `2 of 20 fetched trace(s) had no usable conversation and were dropped`. The exit code does not fail a run that dropped many traces, so compare `N` with `M` if a CI step must.

---

## `eq sim export`

Export simulation results: OpenResponses payload JSON, or an HTML/Markdown report.

```bash
eq sim export --input results.jsonl --output payload.json
eq sim export --input sim-report.json --output report.html --format html --recommendations
```

HTML exports use the dashboard's report layout with each available tab expanded into a section, embedded fonts and styles, and complete conversation evidence. Individual conversation transcripts are foldable and closed by default; the report sections stay expanded. They work offline. When the input is a full `SimulationRun` JSON file, the HTML preserves its saved run name, target configuration, agent snapshot, recommendations and whole-run usage. A results JSONL file contains conversation rows only, so those run-level details are unavailable.

Markdown/HTML exports include remediation suggestions if the input run JSON already carries them (runs generate them by default — see `--no-recommendations`), or if `--recommendations` is passed here to generate them at export time for a run that has none stored.

| Flag | Type / Default | Description |
|---|---|---|
| `--input` / `-i` | `Path` (required) | Path to a results JSONL file (`--results`) or a `SimulationRun` report JSON (`--report`). |
| `--output` / `-o` | `Path` (required) | Path to write the exported file. |
| `--format` | `str` / `openresponses` | Export format: `openresponses` (payload JSON), `md` (Markdown report), `html` (HTML report). |
| `--recommendations` | `bool` / `False` | For `md`/`html`: generate LLM remediation suggestions at export time if none are stored. Extra LLM cost; uses `--sim-model`. |
| `--sim-model` | `str \| None` / `None` | Model for `--recommendations` generation. Unset resolves the `fast` role (`openai/gpt-6-luna` by default). |
| `--target-label` | `str` / `agent` | Target name shown in md/html report headers. An explicit value overrides the saved target label; HTML otherwise keeps the saved target. |

---

## `eq sim validate`

Validate a simulation datapoints JSONL file before running it. It makes no LLM calls.

```bash
eq sim validate --input dp.jsonl
```

| Flag | Type / Default | Description |
|---|---|---|
| `--input` / `-i` | `Path \| None` | Path to the datapoints JSONL file to validate. |

Each line must be a complete datapoint: a value outside an enum, a missing required key and an unknown key are all refused, at any depth. The unknown-key check matters because `eq sim simulate --input` drops an unknown key without a word, so a misspelt `"emotinal_arc"` would otherwise run a calm, cooperative user.

| Exit code | Meaning |
|---|---|
| `0` | Every line is a valid datapoint, and there is at least one. |
| `1` | At least one line is invalid (each is printed with its line number), or the file has no datapoints. |
| `2` | The file does not exist or cannot be read, or the arguments are wrong. |

---

## `eq sim runs`

List recent simulation runs.

```bash
eq sim runs [DIRECTORY] [--limit N]
```

| Flag / Argument | Type / Default | Description |
|---|---|---|
| `DIRECTORY` | `Path \| None` / `None` | Directory to scan. Defaults to `.evaluatorq/sim-runs/`. |
| `--limit` / `-n` | `int` / `20` | Maximum number of runs to show. |
| `--full` / `-f` | `bool` / `False` | Render at full content width; do not truncate columns. |
| `--json` | `bool` / `False` | Emit runs as a JSON array on stdout. |

---

## See also

- [Dashboard](../dashboard.md): browse saved runs with `eq dashboard .evaluatorq/sim-runs` (simulation runs only) or `eq dashboard` (simulation and red-team runs). Passing a single report JSON file opens that run directly.
- [Agent simulation guide](../guides/agent-simulation.md): the workflow these commands implement.
