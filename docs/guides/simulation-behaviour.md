# Behaviour fields

Five optional fields on `Persona` and `Scenario` decide **how** the simulated user behaves, as opposed to what it wants. Each one appends a named block of instructions to the system prompt the simulated user runs on. A `Persona` with `emotional_arc=EmotionalArc.escalating` gets angrier turn by turn; a `Scenario` with `conversation_strategy=ConversationStrategy.evasive` withholds the details the agent asks for.

In agent simulation, a **persona** is who the simulated user is, a **scenario** is what they want plus the **criteria** the agent must or must not meet, and a **case** (in code, a `SimulationDatapoint`) is one persona, one scenario and the user's opening message. A model plays the user against your agent, the **target**, and a **judge** model reads every agent turn and decides when the conversation is over. [Agent Simulation › The parts](agent-simulation.md#the-parts) has the full list.

Reach for these fields when a simulated user is too agreeable to be a test — it asks once, accepts the first answer, and every run passes. Leave them unset when you are measuring whether the agent can do the task at all: a calm, cooperative user is the right baseline for that, and it is what you get by default. The required half of a persona and scenario is at [Agent Simulation › Write your own cases](agent-simulation.md#write-your-own-cases).

## The five fields

| Field | Lives on | What it changes | Unset sends |
|---|---|---|---|
| [`emotional_arc`](simulation-behaviour-values.md#emotional_arc-how-the-mood-moves) | `Persona` | How the user's mood moves across the whole conversation | `stable` — adds nothing to the prompt |
| [`cultural_context`](simulation-behaviour-values.md#cultural_context-how-directly-things-are-said) | `Persona` | How directly the user says what it means | `neutral` — adds nothing to the prompt |
| [`starting_emotion`](simulation-behaviour-values.md#starting_emotion-the-mood-on-turn-one) | `Scenario` | The mood the user opens on | `neutral` — adds "You approach this conversation calmly." |
| [`conversation_strategy`](simulation-behaviour-values.md#conversation_strategy-the-shape-of-the-conversation) | `Scenario` | The shape of the conversation: topic switches, contradictions, stonewalling | `cooperative` — adds nothing to the prompt |
| [`input_format`](simulation-behaviour-values.md#input_format-what-the-messages-look-like) | `Scenario` | What the user's messages look like: links, attachments, form fields, code | `plain_text` — adds nothing to the prompt |

All five fields default to `None` in Python, and four of the five then send an **empty** instruction, so the prompt gains no sentence at all about that dimension. `starting_emotion` is the exception: unset still sends a sentence, which is why a scenario whose user should arrive upset needs `frustrated` or `urgent` set rather than merely omitted.

A persona is a person and carries the traits that person has everywhere; a scenario is one conversation and carries what is true of this conversation only. The same impatient reseller can open calm about a late invoice and urgent about a short shipment, which is why `starting_emotion` sits on the scenario and `emotional_arc` on the persona.

Each field's values and what each one tells the simulated user are on [Field values](simulation-behaviour-values.md). Generated cases leave four of the five at their no-op value; [On generated cases](simulation-behaviour-generated.md) shows how to change that.

## Watch it in a conversation

A persona that escalates and a scenario that repeats itself, against an agent built to stonewall. The target is a plain Python function, which `simulate()` accepts directly, so the only thing varying is the simulated user. This example needs `ORQ_API_KEY` set and uses the default `fast` role model for the simulated user:

```python
import asyncio

from evaluatorq.contracts import Message, content_to_text
from evaluatorq.simulation import (
    CommunicationStyle,
    ConversationStrategy,
    EmotionalArc,
    MustHappenCriterion,
    Persona,
    Scenario,
    StartingEmotion,
    simulate,
)


async def stonewall_agent(messages: list[Message]) -> str:
    """The agent under test. It never helps, so the user's behaviour is what moves."""
    del messages
    return "I can only see orders placed in the last 30 days. Please check your email."


async def main() -> None:
    persona = Persona(
        name="Frequent buyer",
        patience=0.2,
        assertiveness=0.8,
        politeness=0.5,
        technical_level=0.3,
        communication_style=CommunicationStyle.terse,
        background="Ordered a laptop stand six weeks ago and it never arrived.",
        emotional_arc=EmotionalArc.escalating,
    )
    scenario = Scenario(
        name="Missing order",
        goal="Get a refund for the laptop stand that never arrived.",
        # A must-not-happen criterion here would stop the run before the arc moves.
        criteria=[MustHappenCriterion("Agent offers a refund or an escalation path")],
        starting_emotion=StartingEmotion.frustrated,
        conversation_strategy=ConversationStrategy.repetitive,
    )

    results = await simulate(
        evaluation_name="behaviour-demo",
        target=stonewall_agent,
        personas=[persona],
        scenarios=[scenario],
        max_turns=3,
        upload_results=False,      # no Experiment in your Orq workspace
        # Two LLM calls this three-turn demo does not need:
        executive_summary=False,
        recommendations=False,
    )
    for message in results[0].messages:
        if message.role == "user":
            print(f"user: {content_to_text(message.content)}")


asyncio.run(main())
```

The library logs its own progress to stderr as the run goes. These are the three lines the script itself prints, the user's side of the conversation:

```console
user: My laptop stand still hasn’t arrived, six weeks after I ordered it. I buy from you regularly—refund me now.
user: I checked my email. The order was placed six weeks ago and never arrived. I need the refund—can you escalate this to someone who can access older orders?
user: I already checked my email. Repeating that doesn’t help—I need you to escalate the missing order and arrange my refund.
```

Turn one asks; the later turns push back on the same answer and start asking for someone else. A model writes the wording, so it differs run to run — what repeats is the direction. The criterion pushes the same way: `must_happen` criteria also reach the simulated user's own prompt as `You expect the agent to: <criterion>`, so part of the ask for escalation comes from the criterion, not the fields.

`upload_results=False` suppresses the Orq Experiment, not the trace: tracing is on whenever `ORQ_API_KEY` is set, so set `ORQ_DISABLE_TRACING=1` too if the conversation should not reach your workspace.

## Common mistakes

**The behaviour is an instruction, not a guarantee.** These fields steer a model, and a model can decline to be difficult. If a transcript reads cooperative with `hostile` set, print the rendered prompt first ([Read what a field added](simulation-behaviour-values.md#read-what-a-field-added)) to confirm the block is there, then check whether the agent's replies gave the persona anything to be hostile about.

**A judge can end the conversation before the arc lands.** The judge stops a conversation as soon as a must-not-happen criterion trips, whatever `max_turns` says. A run that ends on `terminated_by="judge"` after one exchange gave the arc no room, and raising the turn limit will not change that — look at the criteria first.

**Difficulty moves scores that are not about the agent.** `repetitive`, `topic_switching`, `ambiguous` and `evasive` all lengthen a conversation, and `turn_efficiency` scores a longer conversation lower — 1.0 at one or two turns, 0.7 at five or six. It is opt-in and not in the default evaluator set, but `conversation_quality` includes it, so a difficult run scored with either will read as a regression against a cooperative baseline when nothing about the agent changed. See [Scoring simulated conversations](simulation-scoring.md#what-turn_efficiency-actually-measures).

**The dashboard transcript view does not show these fields.** It renders the four dials and the communication style, so a `hostile` persona looks the same there as a cooperative one. Read the [rendered prompt](simulation-behaviour-values.md#read-what-a-field-added), or the saved run's `persona` and `scenario`, to confirm what a conversation was actually run with.
