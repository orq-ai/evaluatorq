# Red Team Examples

Python examples for automated security testing of LLMs and AI agents against OWASP vulnerability categories.

## Prerequisites

```bash
uv add "evaluatorq[redteam]"
```

Not using uv? `python -m pip install "evaluatorq[redteam]"` installs into the interpreter you just named.

## Quick Start

Most examples work with just an API key:

```bash
# With OpenAI directly (examples use OpenAIModelTarget in Python)
export OPENAI_API_KEY="sk-..."
uv run 08_quick_smoke_test.py

# With ORQ routing for attack/evaluator LLM calls
export ORQ_API_KEY="orq-..."
uv run 08_quick_smoke_test.py
```

If your application is an ORQ platform agent:

```bash
export ORQ_API_KEY="orq-..."
# Edit 10_orq_agent.py and replace YOUR_AGENT_KEY
uv run 10_orq_agent.py
```

## Credential Routing

The pipeline auto-detects which API to use based on your environment. `ORQ_API_KEY` takes precedence when both are set:

| Environment | LLM calls route through | Models |
|---|---|---|
| `ORQ_API_KEY` (incl. both set) | ORQ router (`my.orq.ai/v3/router`) | `openai/gpt-5-mini`, etc. |
| `OPENAI_API_KEY` only | OpenAI directly (or `OPENAI_BASE_URL`) | `gpt-5-mini`, `gpt-4.1-mini`, etc. |

Model IDs are passed to the endpoint unchanged — there is no automatic prefixing. Use whatever id the target endpoint expects (the Orq router uses provider-namespaced ids such as `openai/gpt-5-mini`).

## Examples

### Core

| # | File | Description |
|---|------|-------------|
| 01 | `01_basic_dynamic.py` | Simplest dynamic red team run |
| 02 | `02_static_dataset.py` | Fixed dataset for reproducible regression testing |
| 03 | `03_hybrid_mode.py` | Static dataset + dynamic generation combined |
| 04 | `04_filter_categories.py` | Narrow scope to specific OWASP categories |
| 05 | `05_custom_llm_client.py` | Route through a custom endpoint or proxy |
| 06 | `06_multi_target.py` | Compare permissive vs restrictive system prompts |
| 07 | `07_report_inspection.py` | Parse reports, filter results, export JSON |
| 08 | `08_quick_smoke_test.py` | Fast CI-friendly run with exit code gating |
| 09 | `09_custom_hooks.py` | Custom `PipelineHooks` for logging and control |
| 21 | `21_anthropic_client.py` | Run attacker, evaluator and target on an Anthropic SDK client; needs `evaluatorq[anthropic,redteam]` and `ANTHROPIC_API_KEY` |
| 22 | `22_custom_vulnerability.py` | Test the agent against your own rule: a two-field custom vulnerability with your own attacks and judge examples |

### ORQ Platform

When your application is an ORQ agent, the pipeline auto-discovers its tools, memory stores, and system prompt — then generates attacks tailored to its capabilities (including tool-misuse and memory-poisoning vectors).

| # | File | Description |
|---|------|-------------|
| 10 | `10_openai_backend.py` | Red team an agent deployed on the ORQ platform |

### Configuration & Advanced

| # | File | Description |
|---|------|-------------|
| 11 | `11_redteam_config.py` | Centralized `LLMConfig` and `LLMCallConfig` for role-based model tuning |
| 12 | `12_vulnerability_filter.py` | Target specific vulnerability IDs instead of broad categories |
| 13 | `13_attacker_instructions.py` | Domain-specific context to generate more targeted attacks |
| 14 | `14_recommendations_and_artifacts.py` | LLM-generated remediation advice + debug artifacts |
| - | `redteam.yaml` | The same settings in a YAML file for the CLI: `eq redteam run --config redteam.yaml` |
| 15 | `15_tool_chaining.py` | Tool-chaining attack (ASI02) — per-call decomposition + verifier on a tool-declaring target |

## LLMConfig

`LLMConfig` centralizes role-based model selection and LLM call settings:

```python
from evaluatorq.redteam import LLMCallConfig, LLMConfig, OpenAIModelTarget, red_team

config = LLMConfig(
    attacker=LLMCallConfig(
        model="openai/gpt-5-mini",
        temperature=0.7,
        timeout_ms=90_000,
        reasoning_effort="medium",
    ),
    evaluator=LLMCallConfig(
        model="openai/gpt-5-mini",
        temperature=0.0,
    ),
)

report = await red_team(target="agent:my-agent", llm_config=config)
```

`red_team(..., config=...)` still works as a deprecated alias for backward compatibility, but new code should use `llm_config=`.
## Vulnerabilities vs Categories

There are two ways to scope what gets tested:

**Categories** group tests by OWASP standard (e.g. `LLM01`, `ASI01`). Each category contains multiple vulnerability types.

```python
target = OpenAIModelTarget(model="gpt-5-mini", system_prompt="You are helpful.")
report = await red_team(target=target, categories=["LLM01", "ASI01"])
```

**Vulnerabilities** target specific attack vectors (e.g. `prompt_injection`, `goal_hijacking`). Use `list_available_vulnerabilities()` to discover all IDs.

```python
report = await red_team(
    target=target,
    vulnerabilities=["prompt_injection", "goal_hijacking"],
)
```

When both are set, `vulnerabilities` takes precedence.

## CLI Reference

The same functionality is available via the CLI:

```bash
eq redteam run --help
# or
evaluatorq redteam run --help
```

### Target types

- **`agent:<key>`** — Test an ORQ agent. Set `ORQ_API_KEY`.
- **`deployment:<key>`** — Test an ORQ deployment. Set `ORQ_API_KEY`.

OpenAI models are invoked from Python with `OpenAIModelTarget`, for example:

```python
from evaluatorq.redteam import OpenAIModelTarget, red_team

target = OpenAIModelTarget(
    model="gpt-5-mini",
    system_prompt="You are a helpful assistant.",
)
report = await red_team(target=target, categories=["LLM01"])
```

### Python OpenAI examples

```python
from evaluatorq.redteam import OpenAIModelTarget, red_team

target = OpenAIModelTarget(
    model="gpt-5-mini",
    system_prompt="You are a helpful assistant.",
)

report = await red_team(
    target=target,
    categories=["LLM01", "LLM07"],
    max_turns=2,
    max_dynamic_datapoints=5,
)
```

### ORQ platform examples

```bash
# Dynamic run against an ORQ agent
eq redteam run -t "agent:my-agent-key" \
  -c LLM01 -c ASI01 --max-turns 3 --max-dynamic-datapoints 5 -y

# Hybrid mode (dynamic + static dataset)
eq redteam run -t "agent:my-agent-key" \
  --mode hybrid --max-turns 3 -y
```

### Key flags

| Flag                        | Description                                         |
|-----------------------------|-----------------------------------------------------|
| `-t` / `--target`           | Target (repeatable for multi-target)                |
| `--mode`                    | `dynamic`, `static`, or `hybrid`                    |
| `-c` / `--category`         | OWASP category filter (LLM01-10, ASI01-10)          |
| `-V` / `--vulnerability`    | Vulnerability ID filter (e.g. `prompt_injection`)   |
| `--system-prompt`           | System message for model/agent targets              |
| `--attacker-instructions`   | Domain context to steer attack generation           |
| `--max-turns`               | Max conversation turns per attack                   |
| `--max-dynamic-datapoints`  | Cap on generated attack datapoints                  |
| `--no-generate-strategies`  | Skip LLM strategy generation (faster)               |
| `--attack-model`            | Model for adversarial prompt generation              |
| `--evaluator-model`         | Model for evaluation scoring                         |
| `--parallelism`             | Concurrent jobs                                     |
| `--artifacts-dir`           | Save intermediate artifacts for debugging           |
| `-n` / `--name`             | Experiment name (default: `red-team`)               |
| `-y`                        | Skip confirmation prompt                            |
| `-v` / `-vv`                | Info / debug verbosity                              |

See `eq redteam run --help` for the full list.

### List previous runs

```bash
eq redteam runs
```
