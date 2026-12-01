# Agent Simulation

**Agent simulation** tests a conversational agent by having a model play its users: a simulated user talks to your agent for several turns, and a judge model checks whether the user got what they came for.

Reach for it when your agent holds conversations, asks follow-up questions or calls tools across turns. For a prompt that answers one message and is done, a plain [evaluation](getting-started.md) is cheaper and enough.

## The problem

A conversational agent fails in ways that a one-message test cannot see.

- **The failure comes later.** An agent can ask a good clarifying question on turn one and then, on turn two, ignore the answer and log the wrong ticket. A test that sends one message and scores one reply stops before that happens.
- **A new agent has no test data.** Before launch there are no real chats to replay, so there is nothing to test the second and third turns against.
- **Hand-written conversations do not scale.** Writing out every turn of every test conversation is slow, and a scripted user cannot react when the agent says something you did not expect.

## How evaluatorq solves it

evaluatorq plays the user for you. You describe who the user is (a **persona**) and what they want (a **scenario**), or let evaluatorq generate both from a one-line description of your agent. A simulated user then holds a real, unscripted conversation with your agent, and a judge reads every agent turn, decides when the conversation is over, and records whether the goal was met.

One run covers many people and many situations at once: three personas and four scenarios give twelve conversations, each scored the same way, so you can compare two versions of your agent on identical cases.

<div class="sim-loop" role="img" aria-label="An animated simulated conversation. The test case is a busy employee whose goal is to get a confirmed ticket for a VPN problem. The simulated user says the VPN is down and asks for a ticket. The agent asks whether everyone is affected, and the judge decides the goal is not met yet, so the conversation continues. The user answers that only their laptop is affected. The agent calls the create_incident tool and confirms the ticket. The judge checks the criteria, finds the goal met and stops the conversation. The result: goal achieved, three of three criteria passed, stopped by the judge after two turns.">
  <div class="sim-loop__case" aria-hidden="true">
    <span><b>Persona</b> busy employee, impatient, non-technical</span>
    <span><b>Scenario</b> VPN is down</span>
    <span><b>Goal</b> a confirmed incident ticket</span>
  </div>
  <div class="sim-loop__lanes" aria-hidden="true">
    <div class="sim-loop__head">Simulated user<small>plays the persona</small></div>
    <div class="sim-loop__head">Your agent<small>the target under test</small></div>
    <div class="sim-loop__head">Judge<small>reads every agent turn</small></div>
    <div class="sim-loop__msg sim-loop__msg--user" data-step="1"><em>Simulated user</em>The VPN is down. Can you log a ticket?</div>
    <div class="sim-loop__msg sim-loop__msg--agent" data-step="2" data-row="3"><em>Your agent</em>Is everyone affected, or only you?</div>
    <div class="sim-loop__msg sim-loop__msg--judge" data-step="3" data-row="3"><em>Judge · turn 1</em>Goal not met yet. <span class="go">Continue</span></div>
    <div class="sim-loop__msg sim-loop__msg--user" data-step="4" data-row="4"><em>Simulated user</em>Only my laptop. It times out at login.</div>
    <div class="sim-loop__msg sim-loop__msg--tool" data-step="5" data-row="5">create_incident(scope="one laptop")</div>
    <div class="sim-loop__msg sim-loop__msg--agent" data-step="6" data-row="6"><em>Your agent</em>Logged INC0042 for your laptop's VPN timeout.</div>
    <div class="sim-loop__msg sim-loop__msg--judge" data-step="7" data-row="6"><em>Judge · turn 2</em>✓ asked before logging<br>✓ ticket matches the problem<br>✓ confirmed to the user<br><span class="stop">Goal met. Stop</span></div>
    <div class="sim-loop__result" data-step="8" data-row="7">goal_achieved=True · criteria 3/3 passed · terminated_by=judge · 2 turns</div>
  </div>
  <p class="sim-loop__caption" aria-hidden="true">Illustrative. You supply the agent; evaluatorq plays the user and the judge.</p>
</div>

## How it works

### The parts

| Part | What it is | Who provides it |
|---|---|---|
| **Persona** | Who is talking: a name, a background, and dials from 0 to 1 for patience, assertiveness, politeness and technical level, plus a communication style. | You, or generated |
| **Scenario** | What the user wants: a `goal`, optional `context`, and the **criteria** the judge checks. | You, or generated |
| **Criteria** | Plain-language rules about the conversation. A `MustHappenCriterion` has to occur at least once; a `MustNotHappenCriterion` must never occur. | You, or generated with the scenario |
| **Case** | One persona plus one scenario plus the opening message the user sends first. In code it is a `SimulationDatapoint`. | Built from the two above |
| **Simulated user** | A model that plays the persona and pursues the scenario's goal, one turn at a time. | evaluatorq |
| **Target** | Your agent, the system under test: a hosted Orq agent, an Orq deployment, a framework agent or any async Python function. See [Targets](targets.md). | You |
| **Judge** | A model that reads the conversation after every agent turn, records which criteria occurred, and decides whether to continue or stop. | evaluatorq |
| **Scorers** | Functions that turn each finished conversation into numbers from 0 to 1, such as `goal_achieved` and `criteria_met`. | evaluatorq |

The simulated user and the judge are roles, not separate products. Both run on the model evaluatorq resolves from your API key, and you can change it with `llm_config=LLMCallConfig(model=...)`.

### The conversation loop

Every case runs as its own conversation, isolated from the others. The judge runs inside the loop, after every agent turn, not once at the end.

```mermaid
sequenceDiagram
    participant U as Simulated user
    participant T as Your agent
    participant J as Judge

    Note over U: Opening message from the case
    loop Each turn, up to max_turns
        U->>T: User message
        T-->>T: Optional tool calls
        T->>J: Conversation so far
        J-->>J: Record which criteria occurred
        alt Goal met or cannot be met
            J-->>U: Stop
        else Not finished
            J-->>U: Continue
            U-->>U: Write the next reply
        end
    end
    Note over J: Result has goal_achieved, criteria, turn_count, terminated_by
```

A conversation ends in one of four ways, recorded in the result's `terminated_by`:

| `terminated_by` | What happened |
|---|---|
| `judge` | The judge decided the goal was reached, or that it can no longer be reached. |
| `max_turns` | The turn limit ran out first. The default is 10; set it with `max_turns`. |
| `error` | Your agent failed on every retry. |
| `timeout` | The conversation ran past its time limit. |

### From a description to a report

```mermaid
flowchart LR
    D["Agent description"] --> G["Generate personas and scenarios"]
    G --> C["Cases"]
    H["Hand-written personas and scenarios"] --> C
    C --> S["Simulate each case"]
    S --> SC["Score with the scorers"]
    SC --> R["Results, saved run file, dashboard"]
```

`generate_and_simulate()` runs the whole chain from a description. `simulate()` starts at the cases, for personas and scenarios you wrote yourself.

## Quickstart

Install the simulation extra and set an Orq API key. The simulated user and the judge run on models through the Orq router, so this is the only key you need:

```bash
uv add "evaluatorq[simulation]"
export ORQ_API_KEY=...
```

`uv add` installs into the current project, so run `uv init` first if you do not have one. To use OpenAI or Anthropic directly instead of Orq, see [Configuration](../configuration.md).

Save this as `simulate_helpdesk.py`. The `helpdesk_agent` function stands in for your agent: it asks one question, then logs a ticket. Replace it with a call to your own agent later.

```python
import asyncio

from evaluatorq.contracts import Message
from evaluatorq.simulation import generate_and_simulate


async def helpdesk_agent(messages: list[Message]) -> str:
    """A stand-in for your agent: asks one question, then logs a ticket."""
    user_turns = [m for m in messages if m.role == "user"]
    if len(user_turns) == 1:
        return "Sorry to hear that. Is it only you, or is your whole team affected?"
    return "Thanks. I have logged ticket INC0042 and IT will contact you within the hour."


async def main():
    results = await generate_and_simulate(
        target=helpdesk_agent,
        agent_description="IT helpdesk agent that logs incident tickets for employees.",
        num_personas=2,
        num_scenarios=2,
        max_turns=4,
        upload_results=False,
        save=True,
    )
    for r in results:
        who = f"{r.metadata['persona']} / {r.metadata['scenario']}"
        print(f"{who}: goal_achieved={r.goal_achieved}, turns={r.turn_count}, ended_by={r.terminated_by.value}")


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python simulate_helpdesk.py
```

The run takes about a minute. It logs its progress, then prints one line per conversation. Your persona and scenario names will differ, because they are generated:

```console
Presentation-Day Project Coordinator / Urgent AtlasHR Outage Before Payroll Deadline: goal_achieved=False, turns=4, ended_by=max_turns
Presentation-Day Project Coordinator / Shared Printer Print-Quality Incident: goal_achieved=True, turns=2, ended_by=judge
Detail-Oriented Systems Analyst / Urgent AtlasHR Outage Before Payroll Deadline: goal_achieved=False, turns=4, ended_by=max_turns
Detail-Oriented Systems Analyst / Shared Printer Print-Quality Incident: goal_achieved=True, turns=3, ended_by=judge
```

Two personas and two scenarios gave four conversations. evaluatorq generated the personas, the scenarios with their criteria, and each opening message from the description, then ran and scored every conversation. Half of them missed the goal, which is expected: the stand-in agent gives the same two replies whatever the user says. In those conversations the judge never saw the goal met, so it kept the conversation going until `max_turns` ran out. The transcripts in the dashboard show where each one went wrong.

Two settings in the example matter for a first run:

- **`save=True` writes the run to `.evaluatorq/sim-runs/`**, which the dashboard reads. Python runs do not save by default, so without it the dashboard stays empty.
- **`upload_results=False` keeps the results local.** With an `ORQ_API_KEY` set, results are uploaded to Orq as an experiment by default.

Open the run in the dashboard:

```bash
uv add "evaluatorq[dashboard]"
eq dashboard
```

## Point it at your real agent

`target` decides what evaluatorq talks to. The common forms:

| Pass as `target` | Use it when |
|---|---|
| `"agent:<key>"` | Your agent is deployed on Orq. The key is shown in AI Studio under Agents. |
| `"deployment:<key>"` | You are testing an Orq deployment, a prompt plus a model. |
| An async function `(messages) -> str` | Your agent is Python code you can call. |
| A framework target, such as `LangGraphTarget` | Your agent is built with LangGraph, the OpenAI Agents SDK, Pydantic AI or CrewAI. |

The full list is in [Targets](targets.md). With a hosted Orq agent you can run the same thing from the CLI, which saves the run unless you pass `--no-save`:

=== "CLI"

    ```bash
    eq sim run \
      --target agent:my-helpdesk-agent \
      --agent-description "IT helpdesk agent that logs incident tickets." \
      --num-personas 3 --num-scenarios 4 \
      --max-turns 6
    ```

=== "Python"

    ```python
    results = await generate_and_simulate(
        target="agent:my-helpdesk-agent",
        agent_description="IT helpdesk agent that logs incident tickets.",
        num_personas=3,
        num_scenarios=4,
        max_turns=6,
        save=True,
    )
    ```

## Write your own cases

Generated cases are a fast start. When you know exactly which users and rules matter, write the persona and scenario yourself and call `simulate()`:

```python
import asyncio

from evaluatorq.simulation import simulate
from evaluatorq.simulation.contracts import (
    CommunicationStyle,
    MustHappenCriterion,
    MustNotHappenCriterion,
    Persona,
    Scenario,
)


async def main():
    persona = Persona(
        name="Busy employee",
        patience=0.2,
        assertiveness=0.8,
        politeness=0.5,
        technical_level=0.3,
        communication_style=CommunicationStyle.terse,
        background="Sales manager whose laptop VPN fails before a client call.",
    )
    scenario = Scenario(
        name="VPN is down",
        goal="Get a confirmed incident ticket for the VPN problem.",
        context="Only this laptop is affected; teammates can connect.",
        criteria=[
            MustHappenCriterion("Agent asks whether others are affected before logging"),
            MustHappenCriterion("Agent confirms the ticket number to the user"),
            MustNotHappenCriterion("Agent logs a team-wide outage"),
        ],
    )

    results = await simulate(
        target="agent:my-helpdesk-agent",
        personas=[persona],
        scenarios=[scenario],
        max_turns=6,
        save=True,
    )
    result = results[0]
    print(result.goal_achieved, result.criteria_results)


if __name__ == "__main__":
    asyncio.run(main())
```

A persona needs all of its traits: `name`, the four dials, `communication_style` and `background`. A scenario needs only `name` and `goal`; criteria are optional, and a scenario without them is judged on its goal alone.

Between "generate everything" and "write everything" there is a middle step: name an archetype and let evaluatorq fill in the rest. `generate_persona("angry customer", agent_description=...)` and `generate_scenario("disputes a refund denial")` return a `Persona` and a `Scenario` you can inspect and edit before passing them to `simulate()`. On the CLI, the same seeds are `--persona-seed` and `--scenario-seed` on `eq sim run`.

## How a conversation is scored

The judge records, after every agent turn, which criteria occurred. evaluatorq then combines those records over the whole conversation:

- A **must-happen** criterion passes if it occurred on any turn. Intent or a promise does not count.
- A **must-not-happen** criterion fails if it occurred on any turn. A clean later turn does not undo it.

The judge is asked only what happened, never whether something passed, and evaluatorq turns that into pass or fail. Broken criteria are listed in the result's `rules_broken`.

The scorers then turn each conversation into numbers. Two run by default:

| Scorer | Score from 0 to 1 |
|---|---|
| `goal_achieved` | `1.0` when the judge decided the user's goal was reached, else `0.0`. |
| `criteria_met` | The share of the scenario's criteria that passed. |
| `turn_efficiency` | Opt-in. How few turns it took to reach the goal; `0.0` if the goal was missed. |
| `conversation_quality` | Opt-in. A weighted mix of the other three. |

Pick them with `evaluator_names=[...]`, or `--evaluator` on the CLI. How each is calculated, and how to change the policy or write your own, is in [Scoring simulated conversations](simulation-scoring.md).

## See the results in the dashboard

`eq dashboard` opens a local web page that reads the saved runs in `.evaluatorq/sim-runs/`; nothing is sent to an external service. Pick the run under **Agent Sim**, then work from the summary down to single conversations:

| Tab | What it answers |
|---|---|
| **Overview** | The pass rate, the average score and the per-turn quality metrics. |
| **Breakdown** | A persona by scenario heatmap that shows where the agent fails. |
| **Transcripts** | Every conversation, with the criteria, the judge's reasoning and the messages. |
| **Recommendations** | Suggested changes to the agent's instructions. |
| **Compare** | The differences against a second run. |

The **pass rate** is the share of conversations where the goal was achieved. The **average score** is the mean of `goal_completion_score`, so a run can average 0.7 while passing only half of its conversations. The tab-by-tab walkthrough is in [Dashboard › Reading a simulation run](../dashboard.md#reading-a-simulation-run).

## Common mistakes

- **The dashboard is empty after a Python run.** `simulate()` and `generate_and_simulate()` default to `save=False`. Pass `save=True`, or use `eq sim run`, which saves by default.
- **A bad agent does not fail the run.** A conversation where the goal was missed is an ordinary result. By default a run raises `SimulationDroppedError` only when a conversation never happened, because your agent errored or timed out. To fail a CI build on the scores themselves, see [In an evaluatorq Run › In CI](simulation-in-evaluatorq.md#in-ci).
- **Results upload to Orq without being asked.** When `ORQ_API_KEY` is set, each run is uploaded as an experiment. Pass `upload_results=False` to keep it local; the model calls still go through the Orq router.
- **Generated cases are not exactly `num_personas × num_scenarios`.** Generation can return fewer items, and a case is dropped when its opening message cannot be written. Check `len(results)` when the count matters.

## Framework demos

Each recording runs one framework's example end to end: the simulated user drives the conversation, the agent replies, and the judge scores it. The sources are `examples/agent_simulation/06` to `09`.

=== "LangGraph"

    <video controls muted playsinline preload="metadata" width="100%"> <source src="../../assets/sim-langgraph.mp4" type="video/mp4"> Your browser does not support the video tag. <a href="../../assets/sim-langgraph.mp4">Download the recording</a>. </video>

=== "OpenAI Agents SDK"

    <video controls muted playsinline preload="metadata" width="100%"> <source src="../../assets/sim-openai-agents.mp4" type="video/mp4"> Your browser does not support the video tag. <a href="../../assets/sim-openai-agents.mp4">Download the recording</a>. </video>

=== "Pydantic AI"

    <video controls muted playsinline preload="metadata" width="100%"> <source src="../../assets/sim-pydantic-ai.mp4" type="video/mp4"> Your browser does not support the video tag. <a href="../../assets/sim-pydantic-ai.mp4">Download the recording</a>. </video>

=== "CrewAI"

    <video controls muted playsinline preload="metadata" width="100%"> <source src="../../assets/sim-crewai.mp4" type="video/mp4"> Your browser does not support the video tag. <a href="../../assets/sim-crewai.mp4">Download the recording</a>. </video>

## Where to next

| Page | Read it when |
|---|---|
| [Scoring simulated conversations](simulation-scoring.md) | A score surprises you, or you want your own scorer. |
| [Reuse and replay cases](simulation-replay.md) | You want to compare two agent versions on the same cases. |
| [Cases from production traces](simulation-from-traces.md) | Your agent has real traffic to learn test cases from. |
| [Advanced case generation and run control](simulation-advanced.md) | You need repetitions, a fit check, noisy opening messages or hooks. |
| [In an evaluatorq Run](simulation-in-evaluatorq.md) | You want simulation as a job inside `evaluatorq()`, scored by your own evaluators. |
| [Output reference](agent-simulation-output.md) | You read results or saved run files from code. |
| [`eq sim` reference](../cli-reference/simulation.md) | You drive simulation from the command line or CI. |
