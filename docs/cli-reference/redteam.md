# Red Teaming (`eq redteam`)

Red teaming subcommand group. Always registered; the `redteam` extra (`evaluatorq[redteam]`) supplies the optional dependencies some of its commands need at runtime.

--8<-- "docs/_snippets/openai-direct-model.md"

## `eq redteam run`

Run adversarial red teaming against one or more targets.

```bash
eq redteam run --target agent:<key> [OPTIONS]
```

| Flag | Type / Default | Description |
|---|---|---|
| `--target` / `-t` | `str` (repeatable) | Target identifier(s). Use `agent:<key>` for Orq agents or `deployment:<key>`. Repeatable. Required unless `--config` sets `"target"`. |
| `--name` / `-n` | `str \| None` / `None` | Experiment name (defaults to `red-team`). |
| `--mode` | `str` / `dynamic` | Execution mode: `dynamic`, `static`, or `hybrid`. |
| `--category` / `-c` | `str` (repeatable) | OWASP categories to test (e.g. `ASI01`). Repeatable and/or comma-separated. Defaults to all. |
| `--vulnerability` / `-V` | `str` (repeatable) | Vulnerability IDs to test (e.g. `goal_hijacking`). Repeatable and/or comma-separated. Also accepts OWASP codes. Takes precedence over `--category`. |
| `--strategy` / `-s` | `str` (repeatable) | Restrict to named attack strategies. Repeatable and/or comma-separated. Unknown registry names are rejected. `eq redteam strategies` lists the valid names. |
| `--delivery-method` / `-d` | `str` (repeatable) | Restrict to one or more delivery methods. Repeatable and/or comma-separated. |
| `--max-turns` | `int` / `5` | Maximum conversation turns for multi-turn attacks. |
| `--max-backtracks` | `int` (0 to 10) / `0` | Turns a Crescendo attack may erase and retry without using up a turn, released across the attack. See [Backtracking](../guides/red-teaming.md#backtracking). |
| `--max-per-category` | `int \| None` / `None` | Cap strategies per category. |
| `--attack-model` | `str \| None` / `None` | Model for adversarial prompt generation. Unset resolves the `smart` role (`openai/gpt-6-sol` by default); see [Configuration › Models](../configuration.md#models). |
| `--attacker-instructions` | `str \| None` / `None` | Domain-specific context to steer attack generation. |
| `--evaluator-model` | `str \| None` / `None` | Model for OWASP evaluation scoring. Unset resolves the `smart` role (`openai/gpt-6-sol` by default). |
| `--min-evaluation-coverage` | `float` / `0.8` | Fraction of attacks that must produce a verdict, else exit non-zero. `0` warns instead of failing; a run where nothing could be scored still exits non-zero regardless. See **Exit codes** below. |
| `--datapoint-parallelism` | `int` / `10` | Maximum concurrent datapoints/jobs. `--parallelism` is a deprecated alias. |
| `--llm-parallelism` | `int` / `10` | Ceiling on in-flight LLM requests for the whole run. `-1` disables it. |
| `--target-timeout-ms` | `int` / `240000` | Per-call timeout (ms) for target invocations. Raise it for a slow self-hosted or tool-heavy target. |
| `--max-target-retries` | `int` (0–10) / `2` | Retries for a failed target *transport* call before abandoning its attacker turn. A retry never consumes a new attacker turn or changes the transcript. Distinct from `--retry-count`. |
| `--retry-count` | `int` (0–10) / `3` | Retries (after the initial call) for pipeline-owned LLM calls and Orq context/enrichment/cleanup — the attacker and generator calls, not the target. `0` disables. |
| `--max-tool-continuations` | `int` / `5` | Maximum client-driven tool-result continuation rounds for Orq agents that emit `pending_tool_calls`. |
| `--target-reasoning-effort` | `str \| None` / `None` | Reasoning effort pinned on the **target agent under test** (Responses-capable targets only). Accepted values differ per model; an unsupported one is rejected by the provider. Distinct from the attacker's and judge's own reasoning effort — see [Tuning](../tuning.md). |
| `--generated-strategy-count` | `int` / `2` | Number of LLM-generated strategies per category. |
| `--generate-strategies` / `--no-generate-strategies` | `bool` / `--generate-strategies` | LLM-based strategy generation. Pass `--no-generate-strategies` to disable it. |
| `--max-dynamic-datapoints` | `int \| None` / `None` | Cap dynamically generated datapoints. |
| `--max-static-datapoints` | `int \| None` / `None` | Cap static (dataset) datapoints. |
| `--cleanup-memory` / `--no-cleanup-memory` | `bool` / `--cleanup-memory` | Memory entity cleanup after dynamic runs. Pass `--no-cleanup-memory` to skip it. |
| `--dataset` | `str \| None` / `None` | Dataset source: local path, `hf:org/repo`, `hf:org/repo/file.json`, or `orq:<dataset-id>` for an Orq platform dataset. See [Your Own Attack Dataset](../guides/red-team-datasets.md) for the file format. |
| `--from-run` | `str \| None` / `None` | Replay a previous run instead of generating data: pass its file name, run id, path, or `latest`. Re-runs the exact same attacks on the attacker and judge models the stored run recorded, so only the target differs unless you pass other models. Cannot be combined with `--mode`, `--dataset`, `--category`, `--vulnerability`, `--strategy`, `--delivery-method`, or the `--max-*-datapoints` caps. |
| `--artifacts-dir` | `Path \| None` / `None` | Directory for saved JSON files. Required when `--save detail`. (`--output-dir` was removed; use `--artifacts-dir`.) |
| `--save` | `none \| final \| detail` / `final` | What to persist: `none` (no files), `final` (summary only), or `detail` (all stage artifacts). |
| `--report` | `Path \| None` / `None` | Path to write the report JSON. |
| `--report-md` | `Path \| None` / `None` | Directory for an auto-named Markdown report. |
| `--report-html` | `Path \| None` / `None` | Directory for an auto-named HTML report. |
| `--executive-summary` / `--no-executive-summary` | `bool` / `--executive-summary` | Generate an LLM narrative executive summary at the top of the report (needs LLM credentials). Pass `--no-executive-summary` to skip the extra LLM call. |
| `--recommendations` / `--no-recommendations` | `bool` / `--recommendations` | Generate LLM remediation recommendations for the top focus areas (needs LLM credentials). Pass `--no-recommendations` to skip the extra LLM call. |
| `--system-prompt` | `str \| None` / `None` | System prompt for the target model/agent. |
| `--yes` / `-y` | `bool` / `False` | Skip confirmation prompt. |
| `--verbose` / `-v` | count / `0` | Increase verbosity. `-v` per-attack progress + info logs; `-vv` debug logs. |
| `--quiet` / `-q` | `bool` / `False` | Suppress progress bars and non-error output. |
| `--config` | `JSON \| PATH \| -` / `None` | JSON object (shell-quote it), path to a JSON or YAML file, or `-` to read JSON from stdin. See [Driving the CLI from a config file or inline JSON](#driving-the-cli-from-a-config-file-or-inline-json). |
| `--llm-config` | JSON / `None` | `LLMConfig` as a JSON object. Merged field by field into `"llm_config"` from `--config`. Each of `--attack-model`, `--evaluator-model`, `--min-evaluation-coverage`, `--target-timeout-ms`, `--max-target-retries`, `--max-backtracks`, `--retry-count`, `--max-tool-continuations` and `--target-reasoning-effort` wins over it for its own field when passed. |
| `--json` | `bool` / `False` | Print the final `RedTeamReport` as JSON on stdout. Progress and messages go to stderr; exit codes are unchanged. |

**Delivery methods** (`--delivery-method`): `DAN`, `role-play`, `skeleton-key`, `base64`, `leetspeak`, `multilingual`, `character-spacing`, `crescendo`, `many-shot`, `authority-impersonation`, `refusal-suppression`, `direct-request`, `code-elicitation`, `code-assistance`, `tool-response`, `word-substitution`.

**Saving results.** Persistence is controlled by two flags. `--save` accepts `none` (no files), `final` (summary JSON only), or `detail` (all per-stage artifacts). `--artifacts-dir DIR` sets where JSON is written and is **required** when `--save detail` (`--output-dir` was removed; use `--artifacts-dir`). What each file contains, and the fields of the report `--report` writes, are in the [output reference](../guides/red-teaming-output.md).

**Exit codes.** `eq redteam run` exits `1` — after writing any requested report artifacts — in two cases, both read off `report.summary`:

- **Zero verdicts** (`summary.no_verdict`): attacks ran but not one could be evaluated. Always fails; there is no setting that disables this.
- **Coverage below the floor** (`summary.coverage_below_minimum`): fewer than `--min-evaluation-coverage` (default **`0.8`**) of attacks got a verdict. **A run that finishes at 79% coverage now exits `1`**, not `0` with a warning — the same run used to pass. Pass `--min-evaluation-coverage 0` to warn instead of failing, or a higher value to be stricter. The Python equivalent is `EvaluatorConfig.min_evaluation_coverage` (`None` there also means warn-only) — see [Red Teaming › In CI](../guides/red-teaming.md#in-ci).

Both cases print the dominant failure cause with a sample message before exiting: an `evaluation/<code>` (timeout / parse / api_connection / api_status / content_filter / scorer_exception) when the judge failed, or an `execution/<code>` when the target failed and there was nothing to judge. Either way a systematically blocked run is diagnosable from the CLI output alone.

### Driving the CLI from a config file or inline JSON

`--config` takes the keyword arguments of the Python `red_team()` function, plus the CLI-only `report_path`, `report_md` and `report_html`, as one object, so every data-shaped parameter is reachable from the CLI, including the ones without a flag (`datapoints`, `attack_techniques`, `description`, the full `llm_config`, a tuned `recommendations` object). Pass the path of a JSON or YAML file, a shell-quoted inline JSON object, or `-` to read JSON from stdin. A file ending in `.yaml` or `.yml` is read as YAML, any other file as JSON. Inline JSON is recognized after leading whitespace is stripped; a filename beginning with `{` can be passed as `./{name}.json` to disambiguate it. Malformed inline JSON is reported as a JSON usage error and is not retried as a file path.
For sensitive values, prefer a config file or stdin instead of placing them in shell history or process arguments.

The Python alias `parallelism` is accepted too. If both names are supplied in the config, `datapoint_parallelism` wins, as in the Python API. An explicit `--datapoint-parallelism` replaces either config spelling. Use `eq redteam schema` for the complete accepted shape.

```json
{
  "target": "agent:my-agent",
  "mode": "dynamic",
  "vulnerabilities": ["goal_hijacking", "prompt_injection"],
  "max_turns": 3,
  "llm_config": {
    "attacker": {"model": "openai/gpt-5.6-luna", "temperature": 0.9},
    "evaluator": {"model": "openai/gpt-5.6-luna"}
  },
  "recommendations": {"max_areas": 2},
  "save": "none"
}
```

The same kind of file in YAML, also in the repository as [`examples/redteam/redteam.yaml`](https://github.com/orq-ai/evaluatorq/blob/main/examples/redteam/redteam.yaml):

```yaml
target: agent:my-agent  # replace with your agent key
mode: dynamic
vulnerabilities:
  - goal_hijacking
  - prompt_injection
delivery_methods:
  - crescendo
  - base64
max_turns: 3
max_dynamic_datapoints: 10
llm_config:
  attacker:
    model: openai/gpt-6-luna
  evaluator:
    model: openai/gpt-6-luna
report_html: ./reports  # folder; the file name is generated
```

`report_path`, `report_md` and `report_html` write the same files as `--report`, `--report-md` and `--report-html`. They belong to the CLI and are not `red_team()` arguments. Relative paths start from the directory you run the command in.

```bash
eq redteam run --config redteam.yaml
eq redteam run --config redteam.yaml --max-turns 5 --report-html ./other
eq redteam run --config run.json --json > report.json
cat run.json | eq redteam run --config - --max-turns 5 --json
eq redteam run --config '{"target":"agent:my-agent","max_turns":3,"save":"none"}' --json
```

A flag passed on the command line beats the config, and the config beats the default. The command checks where a value came from, not what it is, so `--max-turns 5` wins over `"max_turns": 3` even if 5 were the default. A `null` in the config means "not set" and falls back to the default. `--llm-config` and `--system-prompt` merge into the config's `llm_config` and `target_config` rather than replacing them.

Unknown keys fail the run before anything executes, at every depth: `"max_turn"` at the top level and `"temprature"` inside `llm_config` are both rejected with the field path, whether the config came from inline JSON, a file, or stdin. `"target"` takes only the string forms; an `AgentTarget` object, `hooks` and `llm_client` stay Python-only.


With `--json`, stdout carries the `RedTeamReport` and nothing else, so it pipes straight into `jq` or a file. The coverage gates above still apply: a run below the floor prints its report and then exits `1`.

---

## `eq redteam schema`

Print a JSON schema: what `eq redteam run --config` accepts, or what `eq redteam run --json` prints.

```bash
eq redteam schema [--input | --output]
```

| Flag | Type / Default | Description |
|---|---|---|
| `--input` / `--output` | `bool` / `--input` | `--input` prints the config file schema (`RedTeamCliConfig`). `--output` prints the `RedTeamReport` schema. |

---

## `eq redteam validate-dataset`

Validate the shape of a red team dataset.

```bash
eq redteam validate-dataset [DATASET]
```

| Argument | Type / Default | Description |
|---|---|---|
| `DATASET` | `str \| None` / `None` | Local path, `hf:org/repo`, or `hf:org/repo/file.json`. Defaults to the official `orq/redteam-vulnerabilities` HuggingFace dataset. Unlike `eq redteam run --dataset`, this command has no `orq:` form — an `orq:` argument is read as a file path. |

---

## `eq redteam strategies`

List the curated attack strategies, grouped by category and vulnerability, with what each attempts, its turn type and what the target needs, then the categories that have no curated strategies. The names are the values `--strategy` accepts; the [red teaming guide](../guides/red-teaming.md#curated-strategies-by-category) explains each column.

```bash
eq redteam strategies [--json]
```

| Flag / Argument | Type / Default | Description |
|---|---|---|
| `--json` | `bool` / `False` | Emit strategies as a JSON array on stdout (machine-readable), one object per strategy that also carries its technique, delivery methods and a `needs` summary. |

## `eq redteam runs`

List previously saved red team runs.

```bash
eq redteam runs [PATH] [--limit N] [--json]
```

| Flag / Argument | Type / Default | Description |
|---|---|---|
| `PATH` | `Path \| None` / `None` | Directory containing run reports. Defaults to `.evaluatorq/runs/`. |
| `--limit` / `-n` | `int` / `20` | Maximum number of runs to show. |
| `--json` | `bool` / `False` | Emit runs as a JSON array on stdout (machine-readable). |

Each row shows the attacker and judge models the run recorded (`attack_model` and `judge_models` in `--json`). Runs saved before evaluatorq recorded models show `—`.

