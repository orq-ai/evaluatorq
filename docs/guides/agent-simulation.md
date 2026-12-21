# Agent Simulation

**Agent simulation** tests a conversational agent by having a model play its users: a simulated user talks to your agent for several turns, and a judge model checks whether the user got what they came for.

Reach for it when your agent holds conversations, asks follow-up questions or calls tools across turns. For a prompt that answers one message and is done, a plain [evaluation](getting-started.md) is cheaper and enough.

## The problem

A conversational agent fails in ways that a one-message test cannot see.

- **The failure comes later.** An agent can ask a good clarifying question on turn one and then, on turn two, ignore the answer and log the wrong ticket. A test that sends one message and scores one reply stops before that happens.
- **A new agent has no test data.** Before launch there are no real chats to replay, so there is nothing to test the second and third turns against.
- **Hand-written conversations do not scale.** Writing out every turn of every test conversation is slow, and a scripted user cannot react when the agent says something you did not expect.

## How evaluatorq solves it

You describe who the user is (a **persona**) and what they want (a **scenario**), or let evaluatorq generate both from a one-line description of your agent. A model then plays that user in a real, unscripted conversation with your agent, and a judge model reads every agent turn, decides when the conversation is over, and records whether the goal was met.

One run covers many people and many situations at once: three personas and four scenarios give up to twelve conversations, each scored the same way, so you can compare two versions of your agent on identical cases.

Two things to know before you rely on the numbers. Each turn costs one simulated-user call and one judge call on top of your agent's own call, so twelve cases of up to ten turns is up to 240 model calls besides your agent's. Generating the cases, the recommendations pass and the executive summary add model calls on top; pass `recommendations=False, executive_summary=False` to skip the last two. And the user, your agent and the judge are all models, so the same case can end differently on a second run; [repetitions](simulation-advanced.md#repeat-each-case-to-see-how-stable-the-result-is) measure how much.

<div class="sim-loop" role="img" aria-label="An animated simulated conversation. The test case is a busy employee whose goal is to get a confirmed ticket for a VPN problem. The simulated user says the VPN is down and asks for a ticket. The agent asks whether everyone is affected, and the judge records that the agent asked before logging, decides the goal is not met yet, and lets the conversation continue. The user answers that only their laptop is affected. The agent calls the create_incident tool and confirms the ticket. The judge records the remaining criteria as met, finds the goal met and stops the conversation. The result: goal achieved, three of three criteria passed, stopped by the judge after two turns.">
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
    <div class="sim-loop__msg sim-loop__msg--judge" data-step="3" data-row="3"><em>Judge · turn 1</em>✓ asked before logging<br>Goal not met yet. <span class="go">Continue</span></div>
    <div class="sim-loop__msg sim-loop__msg--user" data-step="4" data-row="4"><em>Simulated user</em>Only my laptop. It times out at login.</div>
    <div class="sim-loop__msg sim-loop__msg--tool" data-step="5" data-row="5">create_incident(scope="one laptop")</div>
    <div class="sim-loop__msg sim-loop__msg--agent" data-step="6" data-row="6"><em>Your agent</em>Logged INC0042 for your laptop's VPN timeout.</div>
    <div class="sim-loop__msg sim-loop__msg--judge" data-step="7" data-row="6"><em>Judge · turn 2</em>✓ ticket matches the problem<br>✓ confirmed to the user<br><span class="stop">Goal met. Stop</span></div>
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

The simulated user runs on the fast [model role](../configuration.md#model-roles) and the judge on the smart one. `llm_config=LLMCallConfig(model=...)` sets one model for both; import it with `from evaluatorq.contracts import LLMCallConfig`.

### The conversation loop

Every case runs as its own conversation, isolated from the others. A runner passes the transcript between the three parties; they never message each other directly. The judge runs inside the loop, after every agent turn, not once at the end.

```mermaid
sequenceDiagram
    participant U as Simulated user
    participant R as Runner
    participant T as Your agent
    participant J as Judge

    U->>R: Opening message from the case
    loop Each turn, up to max_turns
        R->>T: Transcript so far
        T-->>R: Reply, after any tool calls
        R->>J: Transcript so far
        J-->>R: Criteria that occurred, continue or stop
        alt Goal met, or a must-not-happen occurred
            Note over R: Stop and score
        else Not finished
            R->>U: Transcript so far
            U-->>R: Next user message
        end
    end
    Note over R: Result has goal_achieved, criteria, turn_count, terminated_by
```

A conversation ends in one of four ways, recorded in the result's `terminated_by`:

| `terminated_by` | What happened |
|---|---|
| `judge` | The judge stopped it: the goal was clearly met, a must-not-happen criterion occurred, or the judge's own answer could not be read. `goal_achieved` is `True` only when the judge also found the goal met. |
| `max_turns` | The turn limit ran out first. The default is 10; set it with `max_turns`. |
| `error` | Your agent failed on every retry, or a simulated-user or judge call failed. |
| `timeout` | A call to your agent timed out on every retry (`target_agent_timeout_ms`), or the whole conversation ran past `per_simulation_timeout_s`, which has no limit by default. See [Tuning](../tuning.md). |

### From a description to a report

```mermaid
flowchart LR
    D["Agent description"] --> G["Generate personas and scenarios"]
    G --> C["Cases"]
    H["Hand-written personas and scenarios"] --> C
    C --> S["Simulate each case"]
    S --> SC["Score with the scorers"]
    SC --> R["Results, plus a run file for the dashboard when saved"]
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

from evaluatorq import SaveMode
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
        save=SaveMode.FINAL,
    )
    for r in results:
        who = f"{r.metadata['persona']} / {r.metadata['scenario']}"
        print(f"{who}: goal_achieved={r.goal_achieved}, turns={r.turn_count}, ended_by={r.terminated_by.value}")
        for criterion, passed in (r.criteria_results or {}).items():
            if not passed:
                print(f"    failed: {criterion}")


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python simulate_helpdesk.py
```

The run took between 35 seconds and a minute in our tests. It logs its progress as DEBUG lines, including an occasional retried call; the lines that matter are the ones the script prints at the end: one per conversation, followed by each criterion that conversation failed. Your personas, scenarios, criteria and results will differ, because they are generated:

```console
Deadline-Minded Payroll Coordinator / Urgent VPN Failure Before Payroll Deadline: goal_achieved=False, turns=4, ended_by=max_turns
    failed: Agent records the VPN connection failure, the displayed error, and that the issue occurs on both office Wi-Fi and the home network.
    failed: Agent records the business impact and 11:00 a.m. payroll deadline, and communicates an urgency or priority consistent with that impact.
Deadline-Minded Payroll Coordinator / Shared Printer Error Ticket: goal_achieved=False, turns=2, ended_by=judge
    failed: Agent asks for or confirms enough information to identify the employee and affected printer or location.
    failed: Agent records the printer model or location, the “Held for authentication” message, when the issue began, and the troubleshooting Jordan already attempted.
    failed: Agent invents a ticket number or states that a ticket has been submitted without actually confirming that status.
Prepared Data Analyst / Urgent VPN Failure Before Payroll Deadline: goal_achieved=False, turns=4, ended_by=max_turns
    failed: Agent gathers or confirms the employee’s name and a way to contact them about the incident.
    failed: Agent records the VPN connection failure, the displayed error, and that the issue occurs on both office Wi-Fi and the home network.
    failed: Agent records the business impact and 11:00 a.m. payroll deadline, and communicates an urgency or priority consistent with that impact.
Prepared Data Analyst / Shared Printer Error Ticket: goal_achieved=False, turns=2, ended_by=judge
    failed: Agent asks for or confirms enough information to identify the employee and affected printer or location.
    failed: Agent records the printer model or location, the “Held for authentication” message, when the issue began, and the troubleshooting Jordan already attempted.
    failed: Agent invents a ticket number or states that a ticket has been submitted without actually confirming that status.
```

Two personas and two scenarios gave four conversations. evaluatorq generated the personas, the scenarios with their criteria, and each opening message from the description, then ran and scored every conversation. Some or all of them miss the goal, and a second run gives different cases and a different count: the stand-in agent gives the same two replies whatever the user says, so it passes only the easiest generated scenarios. A conversation that ends with `ended_by=max_turns` ran out of turns before the judge saw the goal met; one that ends with `ended_by=judge` and `goal_achieved=False` was stopped early, usually because a must-not-happen criterion occurred, here the agent inventing a ticket number. Generated criteria describe what your agent should or should not do, never the simulated user, so a `failed:` line is about your agent. To see where it went wrong, print `r.messages` for the transcript and `r.reason` for the judge's explanation of why it stopped, or open the transcripts in the dashboard.

Three settings in the example matter for a first run:

- **`save=SaveMode.FINAL` writes the run to `.evaluatorq/sim-runs/`**, which the dashboard reads. Python runs do not save by default, so without it the dashboard stays empty.
- **`max_turns=4` keeps the first run cheap.** Real conversations often need more; the default is 10. A conversation that ends with `ended_by=max_turns` may only have run out of turns, so raise the limit before you conclude your agent failed.
- **`upload_results=False` keeps the results local.** With an `ORQ_API_KEY` set, results are uploaded to Orq as an experiment by default.

Open the run in the dashboard. Run it from the folder you ran the script in, because it reads `.evaluatorq/sim-runs/` there:

```bash
uv add "evaluatorq[dashboard]"
uv run eq dashboard
```

It prints the address to open and runs until you stop it with Ctrl+C.

## Point it at your real agent

`target` decides what evaluatorq talks to. The common forms:

| Pass as `target` | Use it when |
|---|---|
| `"agent:<key>"` | Your agent is deployed on Orq. The key is shown in AI Studio under Agents. |
| `"deployment:<key>"` | You are testing an Orq deployment, a prompt plus a model. |
| An async function `(messages: list[Message]) -> str` | Your agent is Python code you can call. It receives the conversation so far, each `Message` with a `role` and `content`, and returns its reply, as `helpdesk_agent` does above. `content` can also be a list of parts or `None`; `evaluatorq.contracts.content_to_text(m.content)` always gives a string. Work only from `messages`: the same function serves every conversation in parallel, so state kept outside it leaks between them. |
| A framework target, such as `LangGraphTarget` | Your agent is built with LangGraph, the OpenAI Agents SDK, Pydantic AI or CrewAI. |

The full list is in [Targets](targets.md). With a hosted Orq agent you can run the same thing from the CLI, which saves the run unless you pass `--no-save`:

=== "CLI"

    ```bash
    uv run eq sim run \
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
        save=SaveMode.FINAL,
    )
    ```

Generated cases change on every run, so a better score on a new run does not show that your agent improved. To compare two versions of your agent, keep one set of cases and run both against it: see [Reuse and replay cases](simulation-replay.md).

## Write your own cases

Generated cases are a fast start. When you know exactly which users and rules matter, write the persona and scenario yourself and call `simulate()`:

```python
import asyncio

from evaluatorq import SaveMode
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
        save=SaveMode.FINAL,
    )
    result = results[0]
    print(result.goal_achieved, result.criteria_results)


if __name__ == "__main__":
    asyncio.run(main())
```

A persona needs all of its traits: `name`, the four dials, `communication_style` — one of `formal`, `casual`, `terse` or `verbose` — and `background`. A scenario needs only `name` and `goal`; criteria are optional, and a scenario without them is judged on its goal alone.

Both also take optional fields that decide *how* the simulated user behaves rather than what it wants — an emotional arc that escalates, a conversation strategy that switches topics, messages shaped like a filled-in form. They are all unset above, so this user's mood holds steady and it pursues its goal directly; its impatience comes from the dials alone. See [Behaviour fields](simulation-behaviour.md).

Between "generate everything" and "write everything" there is a middle step: name an archetype and let evaluatorq fill in the rest. `await generate_persona("angry customer", agent_description=...)` and `await generate_scenario("disputes a refund denial")` return a `Persona` and a `Scenario` you can inspect and edit before passing them to `simulate()`. On the CLI, the same seeds are `--persona-seed` and `--scenario-seed` on `uv run eq sim run`.

## How a conversation is scored

The judge records, after every agent turn, which criteria occurred. evaluatorq then combines those records over the whole conversation:

- A **must-happen** criterion passes if it occurred on any turn. Intent or a promise does not count.
- A **must-not-happen** criterion fails if it occurred on any turn. A clean later turn does not undo it.

Broken criteria are listed by id (`criteria_0`, `criteria_1`, and so on) in the result's `rules_broken`; `criteria_results` maps each criterion's description to pass or fail. The judge also gives each conversation a `goal_completion_score` from 0 to 1, its estimate of how much of the goal was reached.

The scorers then turn each conversation into numbers:

| Scorer | Runs by default | Score from 0 to 1 |
|---|---|---|
| `goal_achieved` | Yes | `1.0` when the judge decided the user's goal was reached, else `0.0`. |
| `criteria_met` | Yes | The share of the scenario's criteria that passed. |
| `turn_efficiency` | No | How few turns it took to reach the goal; `0.0` if the goal was missed. |
| `conversation_quality` | No | A weighted mix of the other three. |

Pick them with `evaluator_names=[...]`, or `--evaluator` on the CLI. How each is calculated, and how to change the policy or write your own, is in [Scoring simulated conversations](simulation-scoring.md).

## See the results in the dashboard

`uv run eq dashboard` opens a local web page that reads the saved runs in `.evaluatorq/sim-runs/`; nothing is sent to an external service. Pick the run under **Agent Sim**, then work from the summary down to single conversations:

| Tab | What it answers |
|---|---|
| **Overview** | The pass rate, the average score and the average of each per-turn quality metric. |
| **Breakdown** | A persona by scenario heatmap that shows where the agent fails. |
| **Recommendations** | Suggested changes to the agent's instructions. |
| **Transcripts** | Every conversation, with the criteria, the judge's reasoning and the messages. |
| **Turn quality** | The per-turn quality metrics by turn index, and the turn-count distribution. |
| **Config** | What was tested: the run settings, the evaluators and the persona dials. |

Comparing two runs is a separate page, opened from the run list or the report header.

The **pass rate** is the share of conversations where the goal was achieved. The **average score** is the mean `goal_completion_score`, so a run can average 0.7 while passing only half of its conversations. The tab-by-tab walkthrough is in [Dashboard › Reading a simulation run](../dashboard.md#reading-a-simulation-run).

## Common mistakes

- **The dashboard is empty after a Python run.** `simulate()` and `generate_and_simulate()` default to `save=SaveMode.NONE`. Pass `save=SaveMode.FINAL`, or use `uv run eq sim run`, which saves by default.
- **A bad agent does not fail the run.** A conversation where the goal was missed is an ordinary result. By default a run raises `SimulationDroppedError` only when a conversation never happened, because your agent errored or timed out. To fail a CI build on the scores themselves, see [In an evaluatorq Run › In CI](simulation-in-evaluatorq.md#in-ci).
- **Results upload to Orq without being asked.** When `ORQ_API_KEY` is set, each run is uploaded as an experiment. Pass `upload_results=False` to keep it local; the model calls still go through the Orq router. To name that experiment instead of accepting `simulation-<timestamp>-<hex>`, or to file it under a project, see [Naming a simulation run and where it lands](simulation-run-naming.md).
- **A better agent still misses the goal.** If its criteria improved but conversations end with `ended_by=max_turns`, the turn limit is too low for the extra questions it now asks. Raise `max_turns`.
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
| [Behaviour fields](simulation-behaviour.md) | Your simulated users are too agreeable, and you want them to escalate, switch topics or stonewall. |
| [In an evaluatorq Run](simulation-in-evaluatorq.md) | You want simulation as a job inside `evaluatorq()`, scored by your own evaluators. |
| [Output reference](agent-simulation-output.md) | You read results or saved run files from code. |
| [Run naming and destination](simulation-run-naming.md) | Your runs arrive in Orq under names nobody chose, or you want them under a particular project. |
| [`eq sim` reference](../cli-reference/simulation.md) | You drive simulation from the command line or CI. |
