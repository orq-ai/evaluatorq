# Simulation cases from production traces

Production traces show you the users and situations your agent actually meets. evaluatorq can read recorded conversations from Orq traces and turn each one into a simulation case: it infers the persona and scenario from the conversation and writes a fresh opening message. The simulation then runs against your agent as usual.

In agent simulation, a **persona** is who the simulated user is, a **scenario** is what they want plus the **criteria** the agent must or must not meet, and a **case** (in code, a `SimulationDatapoint`) is one persona, one scenario and the user's opening message. A model plays the user against your agent, the **target**, and a **judge** model reads every agent turn and decides when the conversation is over. [Agent Simulation › The parts](agent-simulation.md#the-parts) has the full list.

Reach for this page once your agent has real traffic and you want test cases that look like it. A new agent with no traffic should start from a description instead: see [Agent Simulation](agent-simulation.md). Building cases from traces makes model calls and costs money, and the cases can carry personal data from the traces, so read [What lands in the generated dataset](#what-lands-in-the-generated-dataset) before you commit one.

## Ground new cases in real traces

Replay reruns what you already have. The other move is to generate *new* cases that are shaped by what really happened. Production traces show you the user archetypes and situations your agent actually meets.

The async `datapoints_from_traces(...)` helper accepts the same `TraceInput` used by core evaluation. It fetches and normalizes traces through the shared importer, then builds one case per usable conversation as described above; pass the returned rows to the existing `simulate()` runner. A query that selects no conversation with a user turn raises rather than returning an empty list, so a mistyped `search=` fails where you made it rather than as a run of zero personas.

Query mode pulls a bounded recent batch, no trace ID required:

=== "CLI"

    ```bash
    eq sim from-traces --output traces_datapoints.jsonl --limit 50 --lookback-hours 24
    eq sim simulate --input traces_datapoints.jsonl --target agent:my-support-agent
    ```

=== "Python"

    ```python
    from datetime import datetime, timedelta, timezone

    from evaluatorq import TraceInput
    from evaluatorq.simulation import datapoints_from_traces, simulate

    datapoints = await datapoints_from_traces(
        source=TraceInput(limit=50, start_time=datetime.now(timezone.utc) - timedelta(days=1)),
    )
    results = await simulate(target='agent:my-support-agent', datapoints=datapoints)
    ```

Pass one `trace_id` instead once you already have a specific conversation to ground a case on:

```python
datapoints = await datapoints_from_traces(source=TraceInput(trace_id='trace_123'))
```

This call bills: it makes one summarize call and one persona/scenario-inference call per trace, plus one first-message call on the default (`generate_first_message=True`), so cost and latency scale with how many conversations you fetch. Share the summarize step with `extend_from_traces` by calling `summarize_conversations` yourself once and passing the result to both as `summaries=` — the pattern is below, under "The same thing is available from Python".

The trace is source material for a new simulation, not a scored result. The trace analysis and simulation calls use their own budgets; `max_turns` applies to the generated conversation and does not count trace analysis.

The direct route is `eq sim from-traces`, which pulls recent traces and writes one datapoint per conversation. Add `--extend N` to also generate N new datapoints matching the traffic distribution of the fetched traces, so you get cases *around* real traffic rather than only the recorded ones. The same thing is available from Python as `datapoints_from_traces()` and `extend_from_traces()`:

=== "CLI"

    ```bash
    eq sim from-traces --output traces_datapoints.jsonl \
      --limit 50 --lookback-hours 24 --extend 20
    eq sim simulate --input traces_datapoints.jsonl --target agent:my-support-agent
    ```

=== "Python"

    ```python
    import asyncio

    from evaluatorq.simulation import (
        datapoints_from_traces,
        extend_from_traces,
        fetch_trace_conversations,
        simulate,
        summarize_conversations,
    )


    async def main():
        conversations = await fetch_trace_conversations(limit=50)
        summaries = await summarize_conversations(conversations)

        # One datapoint per recorded conversation, plus 20 new ones around that traffic
        recorded = await datapoints_from_traces(conversations, summaries=summaries)
        extra = await extend_from_traces(conversations, num_datapoints=20, summaries=summaries)

        await simulate(target="agent:my-support-agent", datapoints=recorded + extra)


    if __name__ == "__main__":
        asyncio.run(main())
    ```

Full flag list: [`eq sim from-traces`](../cli-reference/simulation.md).

### What happens between a trace and a datapoint

Each conversation is summarized on its own, and only the summaries, never the raw transcripts, go into the call that writes the output. That keeps a prompt's size tied to how many traces there are rather than how long any one of them ran.

**Cost scales with traces.** Each fetched trace costs one summarize call and one persona/scenario inference call, plus one first-message call on the default. `--extend N` adds one traffic-profile call, persona and scenario generation, and one first-message call per persona-by-scenario combination, which is normally at least `N` calls because the persona-by-scenario grid is rounded up to cover `N` and the surplus is discarded, and fewer can result if persona or scenario generation returns fewer than requested. `--limit` is therefore the spend control, and `--max-summaries` is not. `--lookback-hours 168` with `--limit 100` is a week capped at 100 traces. Which traces fill the limit is decided by the traces API: the command sends no sort, so "the first N in fetch order" means the order the API returned them in.

Three `eq sim from-traces` flags set a field on `TraceAnalysisConfig`, which `datapoints_from_traces()` and `extend_from_traces()` take as `config=`. One of the three is spelled differently there:

```python
from evaluatorq.simulation import TraceAnalysisConfig

# The Python equivalent of --replay-first-message --no-redact-pii --max-summaries 200.
config = TraceAnalysisConfig(generate_first_message=False, redact_pii=False, max_reduce_summaries=200)
print(config.generate_first_message, config.redact_pii, config.max_reduce_summaries)

# The field is max_reduce_summaries; the flag's own spelling is not a field.
try:
    TraceAnalysisConfig(max_summaries=200)
except Exception as exc:
    print(type(exc).__name__)
```

`TraceAnalysisConfig` forbids unknown fields, so a misspelled one raises instead of being dropped in silence.

A trace that fails its span fetch, returns a non-list payload, or yields no user message is dropped with a warning rather than failing the batch — likewise an inference or summarize call that raises or returns nothing parseable. Extension mode logs how many of the sampled conversations actually reached the profile, because that count is the denominator its shares are computed over. A run that produced fewer datapoints than traces has those warnings behind it.

Generation runs before a simulation exists, so its spend has no field on any *result*. Each phase reports its own total to the run log — `Trace summarization`, `Trace persona/scenario inference`, `Trace traffic profiling`, `Persona/scenario generation` and `Simulation recommendations` each log the tokens, the number of LLM calls, and the cost when the models are priced. The call count includes the fallback rungs a structured-output call burned on the way to an answer, and a rung whose usage the provider did not report is counted as one unpriced call rather than as zero, so the figure reads as a lower bound instead of a confident total. A call that *raised* is counted too — the rungs it burned before truncating or refusing were billed, and the exception carries their total for the phase to pick up.

??? note "How it works"

    Fetching is shared; both modes are then map-then-reduce. Each conversation is summarized on its own (the map), and the summaries — never the raw transcripts — go into the call that produces the output (the reduce). That keeps a prompt's size a function of *how many* traces there are rather than how long any one of them ran, so one long agentic session cannot crowd out twenty short conversations.

    Both modes summarize unconditionally: every conversation gets exactly one summarize call, and nothing downstream reads the raw transcript again — direct mode's persona/scenario inference reads the summary, and so does extension mode's traffic-profile reduce. A run doing both calls `summarize_conversations` once and passes the result as `summaries=` to each, so no conversation is summarized twice.

    ```mermaid
    flowchart TD
        A["POST /v3/traces/search<br/>paged listing"] --> B["GET /v3/traces/{id}/spans<br/>plus one detail call per span,<br/>5 traces at a time"]
        B --> C["Reconstruct conversation<br/>root span first, then any span<br/>with messages; gen_ai attributes<br/>JSON-decoded"]
        C --> D{"Has a usable<br/>user message?"}
        D -- "no" --> E["Dropped, counted in a warning"]
        D -- "yes" --> F["TraceConversation"]

        F --> S["MAP: summarize_conversations<br/>one call per conversation, ~250 tokens,<br/>5 in flight, shared by both modes"]

        S --> G["Direct mode<br/>datapoints_from_traces"]
        S --> H["Extension mode<br/>extend_from_traces"]

        G --> I["REDUCE: infer Persona + Scenario<br/>1 call per conversation"]
        I --> J["Write the opening message<br/>from that persona and scenario<br/>--replay-first-message reuses<br/>the recorded one"]
        J --> K["SimulationDatapoint<br/>id = trace-{trace_id}"]

        H --> L["REDUCE: 1 call over up to max_reduce_summaries (default 50)<br/>repeat intents collapsed, not double-counted"]
        L --> M["Traffic profile prose:<br/>intent mix and shares, tone and<br/>patience ranges, edge cases"]
        M --> N["DatapointGenerator<br/>personas x scenarios<br/>grounded in that profile"]
        N --> O["N new SimulationDatapoints<br/>synthetic, not replayed"]
    ```

    Every LLM-side limit lives on `TraceAnalysisConfig`, passed as `config=` to either function; the fetch-side ones are fixed:

    | Limit | Default | Why |
    |---|---|---|
    | Rows per listing page | 200 | The API's own cap; pagination continues until `--limit` is met or a page adds nothing new |
    | Span fetches in flight | 5 | Politeness to the traces API |
    | LLM calls in flight | 5 | Same width the datapoint generator uses |
    | `summary_target_tokens` | 250 | Roughly how long a summary should be. **Soft** — it goes in the prompt, nothing cuts the result |
    | `max_reduce_summaries` | 50 | How many summaries the profile call carries; the rest are dropped with a warning naming the count |
    | `summary_max_tokens` | 10000 | Completion budget for a summarize call — reasoning headroom, not the length target |
    | `max_tokens` | 10000 | Completion budget for the inference and profile calls |
    | `generate_first_message` | `True` | Write the opening from the persona; `False` replays the recorded one |
    | `redact_pii` | `True` | Instruct the model to replace identifying values with placeholders as it writes |

    `summary_target_tokens` is a target, not a cut, and deliberately so. Truncating a summary removes its end, which is exactly where the prompt puts what went wrong and what was unusual — the two things the next step most needs. A length the model can aim at (models reason in tokens, not characters) buys a soft bound that keeps whole sentences. The reduce prompt's expected size is that target times `max_reduce_summaries`.

    The completion budgets, by contrast, are deliberately far above the answers they bound. Reasoning models spend most of a budget thinking before emitting anything, so a budget sized to the output gets consumed by reasoning tokens and truncates the answer to nothing — the prompt bounds the length, the budget bounds the failure. Truncation is never silent: `generate_structured` raises on a length-finished response on every path rather than handing back a cut-off object.

    Pagination stops when `--limit` is met, when the API says there is no more, or when a page returns rows that all lack a `trace_id` — a page that adds nothing cannot be followed by one that does, so that is where the loop ends, and it says so in a warning. There is no fixed page ceiling, so a large `--limit` is honoured for as many pages as it genuinely takes.

    `SimulationRun.token_usage_total` is the run-level figure: every result's `token_usage`, plus — for `generate_and_simulate()` — the GENERATE stage's persona/scenario generation cost, plus the executive summary's own completion cost when one was generated. It is recomputed after the executive summary runs so it never goes stale relative to that later-arriving cost. **Recommendation generation is not folded in** — that spend stays log-only (`Simulation recommendations: N tokens over M LLM call(s), $X`), the same as the trace-analysis phases above. `None` only when nothing in the run was ever billed.

#### What lands in the generated dataset

Trace-derived datapoints are built from real conversations, and a persona background or scenario context written straight from one carries whatever was in it — names, order numbers, emails — into a JSONL that then gets committed and shared. By default only the summarize prompt, the one step that reads a raw transcript, is instructed to redact as it writes, replacing identifying values with placeholders (`[CUSTOMER_NAME]`, `[ORDER_ID]`) that keep the meaning; the persona/scenario inference and traffic-profile prompts see only summaries and are told to carry those placeholders through rather than invent concrete values.

`--no-redact-pii` (or `TraceAnalysisConfig(redact_pii=False)`) turns it off, for when the concrete values are the point — reproducing a specific incident, or a fixture where a changed order number breaks the comparison — and the dataset stays somewhere the raw traffic could already go. With it off the persona/scenario inference and traffic-profile prompts both drop their "keep the placeholders" line, since telling a model to preserve placeholders that were never introduced invites it to invent them, and invented placeholders read as redaction that did not happen.

Either way this is an instruction to a model, not a guarantee. Treat a generated dataset from production traffic as needing the same review any export of that traffic would.

**Redaction has a gap the flag cannot close.** The recorded opening is copied from the trace itself, not from the summary, so the redaction instruction never touches it. `--replay-first-message` writes that recorded text into every datapoint, and on the default a first-message generation that fails falls back to the same recorded opening with a warning rather than dropping the datapoint. Either way the output file can carry a real user's words into a file you commit.

**Which datapoint fields can hold real text.** Each JSONL row is a `SimulationDatapoint`: `id` (`trace-<trace_id>` for a per-trace row, `dp_<hex>` for an `--extend` row), `persona` (its `name` and free-text `background`), `scenario` (`name`, `goal`, and optional `context`, `criteria` and `ground_truth`), `user_system_prompt` (built from the persona and scenario), and `first_message`. The model writes the persona and scenario from the summary, so redaction covers them. `first_message` is the one field that holds recorded text, and only under `--replay-first-message` or after the fallback above.

#### Why the opening message is generated, not replayed

Replaying the real user's first message looks like the faithful choice and behaves worse. The simulated user is the *persona*; if turn one is production text the persona would not have written, the conversation opens in one voice and continues in another, and whatever the agent does with that mismatch is not evidence about either. Reusing recorded text also carries any PII in it into a generated dataset that then gets committed and shared.

`--replay-first-message` (or `TraceAnalysisConfig(generate_first_message=False)`) is the opt-out, for when you are reproducing one specific recorded case and want the exact opening back.

### Hand-picked seeds

When you want curated archetypes rather than a straight pull from traffic, seed generation yourself. Pull the recurring patterns out of your traces (the impatient buyer disputing a charge, the confused first-time user, the edge case that broke last week), then hand them to `generate_personas()` / `generate_scenarios()` as short seed phrases:

=== "CLI"

    ```bash
    eq sim run \
      --name trace-grounded-sim \
      --target agent:my-support-agent \
      --agent-description "e-commerce support agent" \
      --persona-seed "impatient repeat buyer" \
      --persona-seed "confused first-time user" \
      --persona-seed "polite but persistent negotiator" \
      --scenario-seed "disputes a duplicate charge" \
      --scenario-seed "cannot find order confirmation" \
      --scenario-seed "asks for a discount after a late delivery" \
      --max-turns 6 \
      --evaluator goal_achieved --evaluator criteria_met
    ```

=== "Python"

    ```python
    import asyncio

    from evaluatorq.simulation import generate_personas, generate_scenarios, simulate

    # Archetypes and situations distilled from real traces
    persona_seeds = ["impatient repeat buyer", "confused first-time user", "polite but persistent negotiator"]
    scenario_seeds = ["disputes a duplicate charge", "cannot find order confirmation", "asks for a discount after a late delivery"]


    async def main():
        personas = await generate_personas(persona_seeds, agent_description="e-commerce support agent")
        scenarios = await generate_scenarios(scenario_seeds, agent_description="e-commerce support agent")

        results = await simulate(
            run_name="trace-grounded-sim",
            target="agent:my-support-agent",
            personas=personas,                    # 3 personas × 3 scenarios → 9 simulations
            scenarios=scenarios,
            max_turns=6,
            evaluator_names=["goal_achieved", "criteria_met"],
        )
        passed = sum(r.goal_achieved for r in results)
        print(f"Pass rate: {passed}/{len(results)}")


    if __name__ == "__main__":
        asyncio.run(main())
    ```

The seed is a steer, not a transcript: generation fills in the persona traits and scenario criteria and writes a natural opening message, so each run explores the space around the pattern rather than replaying one recorded conversation. Persist the generated cases (`eq sim generate --datapoints`, or `eq sim run --datapoints`) and they become a replayable bank: see [Reuse and replay cases](simulation-replay.md).

!!! note "Seeds are a deliberate choice, not the only route"
    Writing seed phrases by hand means you decide which archetypes matter, rather than inheriting whatever your recent traffic happened to contain. When you'd rather start from real traffic, use [`eq sim from-traces`](#ground-new-cases-in-real-traces) above — it infers the personas and scenarios for you.

## Where to next

- [Reuse and replay cases](simulation-replay.md): keep the generated cases and run them again.
- [`eq sim from-traces`](../cli-reference/simulation.md#eq-sim-from-traces): every flag and exit code.
