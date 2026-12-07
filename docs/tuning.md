# Tuning: timeouts, retries and reasoning effort

Every knob on this page has a working default. Reach for it when a run is slow, flaky, or spending more than you want — not before.

The knobs split into three groups, and confusing them is the usual source of a setting that "does nothing":

| Group | What it governs | Where it lives |
|---|---|---|
| **Target calls** | The agent *under test* — its timeout, its retries, its reasoning effort | `LLMConfig` (red team) / `simulate()` kwargs (simulation) |
| **Pipeline calls** | evaluatorq's own LLMs — the attacker, the judge, the user simulator, the generators | `LLMCallConfig` / `EvaluatorConfig` / `EVALUATORQ_*` env vars |
| **Provider options** | Anything the provider accepts that evaluatorq does not model | `extra_kwargs` and `extra_body` |

## Reasoning effort: three different things

Four separate settings carry the words "reasoning effort", and they apply to four different models. Setting the wrong one is silent — the call simply runs at the default.

| You want to change | Use | Applies to |
|---|---|---|
| The **target agent** under test | `--target-reasoning-effort` (`eq redteam run`, `eq sim run` and `eq sim simulate`), or `LLMConfig(target_reasoning_effort=...)` / `simulate(target_reasoning_effort=...)` | The agent being red-teamed or simulated |
| The **attacker or judge** in red teaming | `LLMCallConfig(reasoning_effort=...)` on `attacker=` / `evaluator=` | evaluatorq's own pipeline calls |
| The **user simulator and judge** in simulation | `EVALUATORQ_REASONING_EFFORT`, or `llm_config=LLMCallConfig(reasoning_effort=...)` on `simulate()` / `generate_and_simulate()` | evaluatorq's own simulation calls |
| The **jury** in core evaluation (Python only, no CLI form) | `reasoning_effort=` on `llm_jury()`, `llm_jury_pairwise()` or `PairwiseComparator` | The verdict calls those evaluators make under `evaluatorq()` |

=== "CLI"

    ```bash
    eq redteam run --target agent:my-agent --yes --llm-config '{
      "attacker": {"model": "openai/gpt-5.6-luna", "reasoning_effort": "high"},
      "evaluator": {"model": "openai/gpt-5.6-luna", "reasoning_effort": "low"},
      "target_reasoning_effort": "medium"
    }'
    ```

=== "Python"

    ```python
    from evaluatorq.contracts import LLMCallConfig
    from evaluatorq.redteam import EvaluatorConfig, LLMConfig, red_team

    await red_team(
        target="agent:my-agent",
        llm_config=LLMConfig(
            # the attacker's own thinking budget
            attacker=LLMCallConfig(model="openai/gpt-5.6-luna", reasoning_effort="high"),
            # the judge's own thinking budget
            evaluator=EvaluatorConfig(model="openai/gpt-5.6-luna", reasoning_effort="low"),
            # the thinking budget of the agent being attacked
            target_reasoning_effort="medium",
        ),
    )
    ```

Accepted values differ per model, and evaluatorq does not guess: the value is forwarded verbatim and the **provider** is the authority. An unsupported value comes back as a 400, which the executors turn into a drop-the-block-and-retry-once — the call succeeds without reasoning rather than failing, and the rejection is remembered for the rest of the process so later calls to the same model skip the block up front.

Reasoning effort reaches the target only on **Responses-capable** targets (`agent:<key>` on the Orq router). A `deployment:` target executes via the ORQ SDK agents endpoint, which has no reasoning parameter; a callable target or a Vercel endpoint has nowhere to put it either. In each of those cases the setting is accepted, a warning names the drop, and the run proceeds.

!!! tip "Pre-validate against the catalogue"
    The model catalogue publishes the accepted reasoning-effort values per model. A model the catalogue does not list cannot be pre-validated — register it with `register_model()` to fix that. See [Configuration › Model catalogue overrides](configuration.md#model-catalogue-overrides).

`EVALUATORQ_REASONING_EFFORT` is **unset by default**, and unset means the parameter is not sent at all — the model applies its own default. There is deliberately no global effort: sending one costs a rejected request plus a retry on every model that does not accept the parameter, and overrides the tuned default on every model that does. Set it only when you want a specific effort across the simulator's own calls.

It is read **at call time**, not at import, and it is only a fallback: an explicitly set `LLMCallConfig.reasoning_effort` on the agent's config always wins — including an explicit `None`, which opts that agent out of the env value on purpose. The same is true of `EVALUATORQ_LLM_TIMEOUT_S` and `EVALUATORQ_LLM_MAX_TOKENS`.

## Temperature

`LLMCallConfig.temperature` is **unset by default**, and unset means the parameter is not sent at all — the provider applies its own default. Reasoning-class models reject `temperature` outright (`gpt-5` and the o-series answer `400 Unsupported parameter: 'temperature' is not supported with this model`), so sending any value, even a "safe" one, breaks them.

No evaluatorq call site sends a temperature of its own any more. Set one when you actually want to pin sampling:

```python
from evaluatorq.contracts import LLMCallConfig

cfg = LLMCallConfig(model="openai/gpt-5.6-luna", temperature=0.2)
```

The same holds per call: a `temperature=None` argument means "leave it unset", never "send null".

A direct Anthropic client on `anthropic` SDK 2.x drops `temperature` and `top_p` with a once-per-client warning, because Anthropic deprecated them, so a `temperature=0` there does not pin sampling. Calls routed through Orq (`anthropic/...` model ids with `ORQ_API_KEY`) still send them. See [Anthropic](anthropic.md) for the details.

### Where to put that config

Red teaming already had a home for it: `LLMConfig(attacker=..., evaluator=...)` on `red_team()`. Simulation now has the matching one — `llm_config=` on `simulate()`, `generate_and_simulate()` and `generate()`:

=== "CLI"

    ```bash
    eq sim simulate --input cases.jsonl --target agent:my-agent \
      --llm-config '{"model": "openai/gpt-5.6-luna", "temperature": 0.2}'
    ```

=== "Python"

    ```python
    from evaluatorq.contracts import LLMCallConfig
    from evaluatorq.simulation import simulate

    await simulate(
        target="agent:my-agent",
        datapoints=datapoints,
        llm_config=LLMCallConfig(model="openai/gpt-5.6-luna", temperature=0.2),
    )
    ```

One config drives every simulation-side call — five roles: the user simulator, the judge, the persona / scenario / first-message generators, the recommendations pass and the executive summary. It never touches the target under test — that is the thing being measured, and it is configured where it is constructed.

`llm_config` is the only place the simulation-side model is named: `LLMCallConfig(model=...)` sets it, and can set other call parameters beside it. The CLI's `--sim-model` flag builds exactly that config for you.

Only the fields you set take effect. `LLMCallConfig(model="...")` alone leaves `temperature` unset, so the parameter stays out of the request and a reasoning-class model keeps working.

The same `llm_config=` is on `summarize_conversations()`, `datapoints_from_traces()`, `extend_from_traces()` and `extend_from_experiment()` for the trace- and experiment-derived generation paths, with the same precedence: those four still take a bare `model=` beside the config, the config's model wins over it, and the contradiction is logged.

`llm_config.client` is honoured everywhere too: pass your own `AsyncOpenAI` and no credentials need to be in the environment at all. Precedence is the same on every path — an explicitly passed client argument, then the config's, then `ORQ_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`.

Simulation's own calls default to the **Responses API**, even though `LLMCallConfig.api` itself defaults to `chat_completions`: the judge sends function tools and `reasoning_effort` together, which chat completions rejects with a 400 on models like `gpt-5.4-mini`, and one endpoint per run keeps the trace UI from typing the spans two different ways. Set `LLMCallConfig(api="chat_completions")` to opt out for the user simulator, whose request is a plain completion either endpoint accepts. The judge is not covered by that opt-out: it pins itself to Responses via `JudgeAgent.REQUIRED_API` and logs that your `api` did not apply to it, because the setting is one knob for both roles and only one of them can honour it. The default lives on `BaseAgent.DEFAULT_API`, not in an environment variable — it is a per-call setting, so it is on the config.

Three fields are narrower than the rest. `max_tokens` reaches the user simulator, the judge and the executive summary; the generators and the recommendations pass size their own budget from the item count instead. `api` and `retry_count` reach the two agents only — every other role is pinned to one endpoint and owns its own retry, and the judge is pinned too. Each is logged when ignored, so a value that did not apply says so rather than disappearing.

One config covers every simulation-side role, so a sampling setting reaches the judge and the simulated user alike. That is the trade for a single knob: lowering `temperature` to make scoring more repeatable also flattens the variation the simulated user exists to produce, and reasoning-class models reject `temperature` at any value. When you want to configure one role and not the others (Python only, the CLI has no flag for an injected agent), build that agent yourself and pass it as `judge=` or `user_simulator=` — an injected agent carries its own settings, and `simulate()` warns that `llm_config` will not reach it.

## Target-call reliability

The target is the slow, flaky part of any run: it is a real agent running real tools. Four knobs bound it.

=== "Red teaming"

    === "CLI"

        ```bash
        eq redteam run -t agent:my-agent --yes \
          --target-timeout-ms 480000 \
          --max-target-retries 3 \
          --max-tool-continuations 8
        ```

    === "Python"

        ```python
        from evaluatorq.redteam import LLMConfig, red_team

        await red_team(
            target="agent:my-agent",
            llm_config=LLMConfig(
                target_agent_timeout_ms=480_000,
                max_target_retries=3,
                max_tool_continuations=8,
            ),
        )
        ```

=== "Simulation"

    === "CLI"

        ```bash
        # eq sim simulate has no flags for these, so they go in --config
        eq sim simulate --input cases.jsonl --target agent:my-agent --config '{
          "target_agent_timeout_ms": 480000,
          "max_target_retries": 3,
          "per_simulation_timeout_s": 900,
          "max_tool_result_chars": 2000
        }'
        ```

    === "Python"

        ```python
        from evaluatorq.simulation import simulate

        await simulate(
            target="agent:my-agent",
            datapoints=datapoints,
            target_agent_timeout_ms=480_000,
            max_target_retries=3,
            per_simulation_timeout_s=900,
            max_tool_result_chars=2000,
        )
        ```

| Knob | Default | Raise it when |
|---|---|---|
| `target_agent_timeout_ms` / `--target-timeout-ms` | `240000` (4 min) | A single target call legitimately takes minutes — a self-hosted endpoint, or an agent that chains several tools per turn |
| `max_target_retries` / `--max-target-retries` | `2` (0–10) | The target's transport is flaky. A retry never consumes a new attacker turn and never changes the transcript |
| `max_tool_continuations` / `--max-tool-continuations` | `5` | An Orq agent needs more client-driven tool-result rounds than five to finish a turn |
| `per_simulation_timeout_s` (simulation; no flag, set it in `--config` on the CLI) | `None` — unbounded | A conversation can stall in a loop. Without it, only the per-call timeouts apply |

`per_simulation_timeout_s` is a wall clock over **one whole datapoint** — every turn, plus the user-simulator and judge calls. On expiry the simulation does not raise: it returns a partial result with `terminated_by="timeout"` and the turns it completed, and logs a warning naming the budget. Set it on any unattended run; `simulate()` calls the runner once per row and is otherwise unbounded. `None` is the only spelling of unbounded — `0` is rejected at construction rather than read as "no bound".

`max_tool_result_chars` (default `500`) caps each tool result rendered into the text the user simulator sees on a tool-only turn. Raise it for a tool-heavy agent whose results are being cut before the simulator — and the judge, which scores the same transcript — can react to them.

## Pipeline-call reliability

These bound evaluatorq's own LLM calls, not the target's.

| Knob | Default | What it covers |
|---|---|---|
| `LLMConfig.retry_count` / `--retry-count` | `3` (0–10) | Pipeline-owned LLM calls and Orq context/enrichment/cleanup |
| `LLMConfig.retry_on_codes` | `[429, 500, 502, 503, 504]` | Which HTTP statuses count as retryable |
| `LLMConfig.max_content_filter_retries` | `2` | Attacker turns and strategy-generation calls the attack model content-filtered or self-censored |
| `LLMConfig.max_consecutive_adversarial_timeouts` | `2` | Consecutive attacker-LLM timeouts before the orchestrator abandons the attack |
| `EvaluatorConfig.retry_count` | `1` | Retries per judge call. `0` falls straight through to `replacement_judges` / `min_successful_judges` |
| `LLMCallConfig.timeout_ms` | `90000` | Per-call timeout for a pipeline role |

!!! warning "One retry layer, including on a client you inject"
    SDK-level retries and evaluatorq's own retries would **multiply** — five evaluatorq attempts over a client doing two SDK retries is fifteen requests, not five. So the helpers that wrap a call in evaluatorq's retry loop disarm the SDK budget first: both `common.judge` and `common.structured_output`'s `generate_structured` clone the client with `max_retries=0` before their first attempt. The clone reuses your transport, auth, base URL, headers and timeout, and your own client object is never mutated — so you do not need to pass `max_retries=0` on a client you inject, and configuring SDK retries on it does not stack.

    What you configure instead is the evaluatorq layer: `LLMConfig.retry_count` and `LLMConfig.retry_on_codes` in the table above.

Three knobs govern cost rather than reliability, because each unit is a live call:

- `LLMConfig.max_objectives_per_llm_call` (default `8`) — objectives requested per attacker call before the generator batches into multiple calls. Raising it asks for more output tokens per call; roughly 150 tokens per objective is what keeps the default from truncating.
- `LLMConfig.max_probe_turns` (default `8`) — probe turns the black-box classifier may send before giving up on capability inference. Each turn is a live call **against the target**.
- `LLMConfig.max_backtracks` (default `0`, off) — turns a Crescendo attack may erase. Each erasure is one more call **against the target** on top of the turn budget, and every reply on a turn where an erasure is available, and that called no tool, costs one attacker-model call to decide whether to keep it, and that call resends the attack conversation so far, so it grows with the turns.

## Provider options: `extra_kwargs` vs `extra_body`

`extra_kwargs` is for provider options evaluatorq does not model — `top_p`, `store`, `truncation`, `tool_choice`. It is merged **last**, so a caller-supplied value overrides evaluatorq's computed one. A direct Anthropic client on SDK 2.x drops `top_p` (see [Temperature](#temperature)). That ordering is also the escape hatch for reasoning-class models that reject a lowered temperature:

```python
from evaluatorq.contracts import LLMCallConfig

cfg = LLMCallConfig(model="openai/gpt-5.6-luna", extra_kwargs={"top_p": 0.9})
```

On the CLI, both go inside the `--llm-config` JSON. `eq sim` takes them at the top level (`{"extra_kwargs": {"top_p": 0.9}}`); `eq redteam run` takes them per role (`{"attacker": {"extra_kwargs": {"top_p": 0.9}}}`, or `evaluator`). The jury evaluators have no CLI, so they are Python only.

Structural request fields are **reserved** and raise `ValueError` if they appear in `extra_kwargs`: `model`, `messages` / `input`, `response_format` / `text`, and `extra_body`. Letting `extra_kwargs` silently replace one of those would break the call it rides on — dropping a required JSON schema, or replacing the Orq router's thread and memory body wholesale.

```python
# WRONG — raises ValueError: extra_kwargs cannot override structural request fields
LLMCallConfig(extra_kwargs={"extra_body": {"my": "option"}}).request_params()
```

### Adding fields to the request body

`extra_body` is the seam for options that belong in the HTTP **body** rather than as a top-level SDK argument — what the Orq router uses for its retry policy and for thread and memory ids. It is a first-class `LLMCallConfig` field and a dedicated parameter on the `common.llm_call` executors; it is never an `extra_kwargs` key.

It **merges into** the body the call site built, rather than replacing it. Your keys win per key, and the keys you did not set survive:

```python
from evaluatorq.contracts import LLMCallConfig

cfg = LLMCallConfig(
    model="openai/gpt-5.6-luna",
    extra_body={"cache": {"ttl": 60}},
)
```

A call that would otherwise send `{"retry": {"count": 3}, "thread": {"id": "..."}}` now sends that plus your `cache` key. Set `retry` yourself and yours wins, while `thread` is still there.

That merge is the whole point. `extra_kwargs={"extra_body": ...}` used to *replace* the body, so adding one unrelated field silently dropped the router's retry hints with no error and no log line — which is why the key is reserved there and raises.

So there are exactly two injection seams, and they target different parts of the request: `extra_kwargs` for top-level call arguments, `extra_body` for body fields. Anything the provider accepts is reachable through one of them — wherever you can hand evaluatorq an `LLMCallConfig`. The jury evaluators (`llm_jury()`, `llm_jury_pairwise()`, `PairwiseComparator`) build their config internally, so they take both as explicit parameters instead.

Sampling fields have first-class parameters now — prefer them over routing the same key through `extra_kwargs`:

| Instead of | Use |
|---|---|
| `extra_kwargs={"reasoning_effort": "medium"}` | `LLMCallConfig(reasoning_effort="medium")` |
| `extra_kwargs={"max_completion_tokens": 4000}` | `LLMCallConfig(max_tokens=4000)` |
| `extra_kwargs={"temperature": 0.2}` | `LLMCallConfig(temperature=0.2)` |

`LLMCallConfig` renders those per endpoint for you through a single builder, `request_params(api=None, **params)`: it defaults to `self.api`, or renders whichever endpoint you pass explicitly (a call site that only speaks one endpoint passes `api="chat_completions"` or `api="responses"`). On chat completions it emits `max_completion_tokens` and a flat `reasoning_effort`; on Responses it emits `max_output_tokens` and `reasoning={"effort": ...}`.

## Where to next

- **[Configuration](configuration.md)** — environment variables and model catalogue overrides.
- **[Red Teaming](guides/red-teaming.md)** — what the knobs above are tuning.
- **[Agent Simulation](guides/agent-simulation.md)** — multi-turn conversation testing.
