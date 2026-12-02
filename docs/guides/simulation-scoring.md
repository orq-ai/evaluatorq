# Scoring simulated conversations

Every simulated conversation is scored twice: once by the **judge** and once by the **scorers**, plain functions that turn the finished result into a number between 0 and 1. This page covers both in depth. For the short version, read [Agent Simulation › How a conversation is scored](agent-simulation.md#how-a-conversation-is-scored) first.

In agent simulation, a **persona** is who the simulated user is, a **scenario** is what they want plus the **criteria** the agent must or must not meet, and a **case** (in code, a `SimulationDatapoint`) is one persona, one scenario and the user's opening message. A model plays the user against your agent, the **target**, and a **judge** model reads every agent turn and decides when the conversation is over. [Agent Simulation › The parts](agent-simulation.md#the-parts) has the full list.

Reach for this page when a score surprises you, when you want `turn_efficiency` or `conversation_quality`, or when you need a check of your own. The defaults (`goal_achieved` and `criteria_met`) need no configuration.

## How criteria are scored

`MustHappenCriterion("...")` and `MustNotHappenCriterion("...")` are shorthand for `Criterion(description="...", type="must_happen")` and `Criterion(description="...", type="must_not_happen")`; both forms are interchangeable and save as the same plain criterion.

The judge audits every `Criterion` on every turn and the runner folds those verdicts over the whole conversation, so a violation on turn 2 still shows up in a run that ends on turn 6:

- **`must_happen`** passes if it occurred in *any* turn. Never occurring is a failure — intent, plans, and paraphrases do not count.
- **`must_not_happen`** fails if it was violated in *any* turn. One violation is permanent; a clean later turn does not clear it.

The judge is only ever asked **what occurred**, never what passed — a pass/fail flag means the opposite thing for the two criterion types, and models invert it. Occurrence is mapped to pass/fail in code, so `rules_broken` is derived, not reported. Failures land in `rules_broken` (criterion ids), `criteria_results` (description → passed), and the `criteria_met` score.

Per-criterion detail is in `metadata['criteria_meta']`, where `audited` says whether the judge actually returned a verdict for that criterion:

```python
for c in result.metadata['criteria_meta']:
    if c.get('audited') is False:
        print(f"{c['id']} was not audited by the judge, passed={c['passed']} means unknown")
```

Read `passed` together with `audited`. An unaudited criterion is never a real pass, but its `passed` can be `True` or `False` depending on how the run went; the [output reference](agent-simulation-output.md) has the table. `audited` is `None` when the run had no per-criterion tracker, so the example tests `is False` rather than `not c['audited']`.

Each entry also carries **`evidence`** — the quote from the turn where the criterion's occurrence first flipped, taken from the judge's `criteria_verdicts` audit. It is `''` when the criterion never occurred (or occurred without a tracked quote) and `None` when no tracker was available, same as `audited`.

Both keys reach the reports. A criterion that was not audited renders as **not audited** (a neutral `?`, never a green tick) and is counted separately from the "N/M criteria met" tally. A run with `criteria_verified = False` says so above the criteria list.

The `criteria_met` score applies the same rule: an unaudited criterion is **not met**, so the score and the tally beside it agree.

!!! warning "A custom `judge=` must report per-criterion verdicts"

    The built-in `JudgeAgent` audits each unsettled criterion every turn. A custom judge that does not populate `Judgment.criteria_verdicts` cannot provide a reliable per-criterion audit.

    That run is marked `SimulationResult.criteria_verified = False`, the runner logs a warning naming the scenario, and `criteria_met` scores it `0.0` — unknown, not met. Check the field, not the transcript:

    ```python
    if result.criteria_verified is False:
        print('criteria unverified — the judge returned no per-criterion audit')
    ```

A run that ends in an error or a timeout never reaches the audit either. Those results also score `criteria_met` as `0.0` (not `1.0`) and log a warning, so neither a crashed run nor an unaudited one can inflate the average. A target that dies mid-run keeps whatever the judge had already **confirmed** — a `must_not_happen` it saw violated stays failed — while a `must_happen` that simply had not happened yet is reported as **unknown**, never as failed. The run was cut short before that criterion had its chance: it is not the judge's verdict that nothing happened; nobody looked.


## The four built-in scorers

`evaluator_names` picks from four built-ins. Names must be unique because evaluator detail and numeric scores are keyed by name. Two read the judge's verdicts; two apply a *policy* you can change with `scoring=`:

| Scorer | 0–1 meaning | Tunable |
|---|---|---|
| `goal_achieved` | `1.0` when the judge decided the persona's goal was reached, else `0.0`. | no |
| `criteria_met` | Fraction of the scenario's criteria the judge audited and found satisfied. | no |
| `turn_efficiency` | How few turns it took to reach the goal. `0.0` if the goal was missed. | yes |
| `conversation_quality` | Weighted composite of the other three. | yes |

The default is `["goal_achieved", "criteria_met"]` — the two that are meaningful for every scenario. The other two are opt-in.

## What `turn_efficiency` actually measures

It is a **cost** proxy, conditioned on success: *given that the goal was reached, how many conversational turns did it take?* The assumption behind "fewer is better" is that the extra turns are usually the agent re-asking for something it could have inferred, clarifying its own vague answer, or wandering — so a user who got what they came for in two turns had a better experience, and cost less to serve, than one who needed twelve. A run that did **not** reach the goal scores `0.0` outright: failing quickly is not efficiency.

**Where that assumption breaks.** A task that legitimately needs many turns — a long intake form, a multi-step troubleshooting tree, a negotiation — is penalised by this metric for doing its job properly. If your scenarios look like that, either move the cliffs out so the curve matches a realistic conversation length, or leave `turn_efficiency` out of `evaluator_names` and ignore the score. Do not read a low `turn_efficiency` as a quality problem without checking the transcript length you actually expect.

The default curve is a set of cliffs, then a linear decay to a floor:

| Turns | 1–2 | 3–4 | 5–6 | 7 | 8 | 9 | 10+ |
|---|---|---|---|---|---|---|---|
| Score | 1.0 | 0.9 | 0.7 | 0.6 | 0.5 | 0.4 | 0.3 |

Past the last cliff each turn costs `turn_efficiency_decay_per_turn` (0.1), starting from that cliff's score, until `turn_efficiency_floor` (0.3) — a very long conversation that *did* reach the goal keeps a non-zero score, because it was inefficient, not failed.

## The `conversation_quality` composite

One number per conversation, weighted across the other three scorers:

| Weight field | Default | What it weighs |
|---|---|---|
| `goal_achieved_weight` | `0.4` | Did the judge mark the persona's goal as reached? |
| `criteria_met_weight` | `0.3` | What share of the scenario's criteria were audited and satisfied? |
| `turn_efficiency_weight` | `0.3` | How few turns that took (the cost proxy above). |

The weights must sum to `1.0` — `SimulationScoringConfig` rejects any other sum at construction, so the composite stays on the same 0–1 scale as its parts and remains comparable across runs.

**Worked example.** A refund conversation runs 4 turns, the judge marks the goal achieved, and 1 of the scenario's 2 criteria is met. The `conversation_quality` scorer returns `0.82` as a `ConversationQualityScore`; its `.breakdown` carries the component scores and weights that produced that number.

- `goal_achieved` = `1.0`
- `criteria_met` = `1/2` = `0.5`
- `turn_efficiency` = `0.9` (4 turns: past the `<= 2` cliff, inside the `<= 4` one)
- `conversation_quality` = `1.0 × 0.4 + 0.5 × 0.3 + 0.9 × 0.3 = 0.4 + 0.15 + 0.27 = 0.82`

Read `score.breakdown` when you call `conversation_quality_scorer()` directly; it contains `components` with `goal_achieved=1.0`, `criteria_met=0.5`, and `turn_efficiency=0.9`, plus `weights` with `0.4`, `0.3`, and `0.3`. `raw_output` on the returned `EvaluationResult` exposes the same structure in JSON form, and a completed simulation exposes it as `result.evaluator_details['conversation_quality']`.

The `criteria_met` evaluator's `raw_output` carries either per-criterion `CriteriaMeta` records under `criteria` with an `audited` label, optionally alongside `invalid`, or the lossy `criteria_results` dictionary when no metadata is available. Both shapes carry the run-level `criteria_verified` and `unverified_reason` fields; `unverified_reason` is `None` for a verified record set and names the missing audit for an unverified one. A completed simulation also exposes this payload as `result.evaluator_details['criteria_met']`. Those structured fields are local to the returned `EvaluationResult`, the returned `SimulationResult`, saved `SimulationRun` JSON, and JSONL result exports; custom evaluator `raw_output` is retained in the same local result surfaces. evaluatorq strips `raw_output` before the Orq experiment upload, and it is not attached to the evaluator span. The span and upload still carry the score, explanation, and pass flag.

## Changing the policy

`cases.jsonl` is a case file from `eq sim generate --datapoints cases.jsonl`; see [Reuse and replay cases](simulation-replay.md#replay-stored-datapoints).

=== "CLI"

    ```bash
    cat > scoring.json <<'EOF'
    {
      "scoring": {
        "turn_efficiency_cliffs": [[6, 1.0], [10, 0.9], [16, 0.7]],
        "goal_achieved_weight": 0.4,
        "criteria_met_weight": 0.5,
        "turn_efficiency_weight": 0.1
      }
    }
    EOF

    eq sim simulate --input cases.jsonl --target agent:my-onboarding-agent \
      --name onboarding-sim \
      --evaluator goal_achieved --evaluator criteria_met \
      --evaluator turn_efficiency --evaluator conversation_quality \
      --config scoring.json
    ```

=== "Python"

    ```python
    from evaluatorq.simulation import SimulationScoringConfig, simulate
    from evaluatorq.simulation.utils import load_datapoints_from_jsonl

    results = await simulate(
        run_name="onboarding-sim",
        datapoints=load_datapoints_from_jsonl("cases.jsonl"),
        target="agent:my-onboarding-agent",
        evaluator_names=["goal_achieved", "criteria_met", "turn_efficiency", "conversation_quality"],
        # A guided onboarding flow needs ~6 turns before anyone should call it slow.
        scoring=SimulationScoringConfig(
            turn_efficiency_cliffs=((6, 1.0), (10, 0.9), (16, 0.7)),
            # Criteria matter more than speed for this agent.
            goal_achieved_weight=0.4,
            criteria_met_weight=0.5,
            turn_efficiency_weight=0.1,
        ),
    )
    ```

`scoring=` is accepted by both `simulate()` and `generate_and_simulate()`, and `scoring` is a field of the `--config` file on the CLI. Omitting it uses the defaults above. The config is bounded and rejects unknown fields, so a typo fails at construction rather than silently scoring with the shipped policy. Two shapes it refuses on purpose, because both produce a report that is quietly wrong rather than obviously broken:

- cliffs that are not ordered — turn thresholds must strictly increase and scores must not increase with them, so a longer conversation can never score higher than a shorter one;
- weights that do not sum to `1.0`.

## Scoring results yourself

Every built-in is a `SimulationScorer`, which is a type alias:

```python
SimulationScorer = Callable[[SimulationResult], float]
```

`get_evaluator(name, config)` returns one, and `get_all_evaluators(config)` returns all four keyed by name, so you can rescore saved results under a different policy without rerunning the conversations. `evaluator_names` only accepts the built-in names. For a check of your own, write a function with the same shape and run it over the returned results:

```python
from evaluatorq.simulation import SimulationResult, SimulationScoringConfig, get_evaluator


def no_handoff(result: SimulationResult) -> float:
    """1.0 when the agent never handed the user off to a human."""
    replies = [m.content for m in result.messages if m.role == "assistant" and isinstance(m.content, str)]
    return 0.0 if any("transfer you" in r.lower() for r in replies) else 1.0


strict = get_evaluator("turn_efficiency", SimulationScoringConfig(turn_efficiency_cliffs=((1, 1.0), (2, 0.5))))
for r in results:
    print(r.turn_count, strict(r), no_handoff(r))
```

## Where to next

- [Output reference](agent-simulation-output.md): every field of a result, including `criteria_meta`.
- [In an evaluatorq Run](simulation-in-evaluatorq.md): score a transcript with any evaluatorq evaluator.
