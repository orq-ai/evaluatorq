# Behaviour fields

Five optional fields on `Persona` and `Scenario` decide how the simulated user behaves, as opposed to what it wants. Each one appends a named block of instructions to the system prompt the simulated user runs on. A `Persona` with `emotional_arc=EmotionalArc.escalating` gets angrier turn by turn; a `Scenario` with `conversation_strategy=ConversationStrategy.evasive` withholds the details the agent asks for.

A **persona** is who the simulated user is and a **scenario** is what they want and the criteria the agent is judged on; [Agent Simulation › The parts](agent-simulation.md#the-parts) defines the rest.

Reach for these fields when a simulated user is too agreeable to be a test: it asks once, accepts the first answer, and every run passes. Leave them unset when you are measuring whether the agent can do the task at all. A calm, cooperative user is the right baseline for that, and it is the default. The required half of a persona and scenario is at [Agent Simulation › Write your own cases](agent-simulation.md#write-your-own-cases).

## The five fields

| Field | Lives on | What it changes | Unset sends |
|---|---|---|---|
| [`emotional_arc`](simulation-behaviour-values.md#emotional_arc-how-the-mood-moves) | `Persona` | How the user's mood moves across the whole conversation | `stable`: adds nothing to the prompt |
| [`cultural_context`](simulation-behaviour-values.md#cultural_context-how-directly-things-are-said) | `Persona` | How directly the user says what it means | `neutral`: adds nothing to the prompt |
| [`starting_emotion`](simulation-behaviour-values.md#starting_emotion-the-mood-on-turn-one) | `Scenario` | The mood the user opens on | `neutral`: adds "You approach this conversation calmly." |
| [`conversation_strategy`](simulation-behaviour-values.md#conversation_strategy-the-shape-of-the-conversation) | `Scenario` | The shape of the conversation: topic switches, contradictions, stonewalling | `cooperative`: adds nothing to the prompt |
| [`input_format`](simulation-behaviour-values.md#input_format-what-the-messages-look-like) | `Scenario` | What the user's messages look like: links, attachments, form fields, code | `plain_text`: adds nothing to the prompt |

All five default to `None` in Python. Unset `starting_emotion` still sends a sentence, so a scenario whose user should arrive upset needs `frustrated` or `urgent` set explicitly.

A persona carries the traits a person has in every conversation, and a scenario carries what is true of one conversation. The same impatient reseller can open calm about a late invoice and urgent about a short shipment, so `starting_emotion` sits on the scenario and `emotional_arc` on the persona.

## Read what a field added

Each field is one block of text in the simulated user's system prompt, and you can print that prompt before spending anything on a run. `generate_datapoint()` builds it from a persona and a scenario without calling a model:

```python
from evaluatorq.simulation import (
    CommunicationStyle,
    ConversationStrategy,
    CulturalContext,
    EmotionalArc,
    InputFormat,
    Persona,
    Scenario,
    StartingEmotion,
    generate_datapoint,
)

persona = Persona(
    name="Overseas reseller",
    patience=0.6,
    assertiveness=0.3,
    politeness=0.9,
    technical_level=0.5,
    communication_style=CommunicationStyle.verbose,
    background="Reseller in Osaka whose bulk order arrived 40 units short.",
    emotional_arc=EmotionalArc.volatile,
    cultural_context=CulturalContext.indirect,
)
scenario = Scenario(
    name="Short-shipped bulk order",
    goal="Get the missing 40 units shipped before the weekend.",
    starting_emotion=StartingEmotion.urgent,
    conversation_strategy=ConversationStrategy.ambiguous,
    input_format=InputFormat.form_data,
)

print(generate_datapoint(persona=persona, scenario=scenario).user_system_prompt)
```

The printed prompt carries the persona's name and background, the scenario's goal, and these lines, shown here without the rest:

```console
Patience: You are moderately patient
Assertiveness: You are balanced
Politeness: You are very polite
Technical Level: You are somewhat technical

Emotional Arc: Your emotional state is volatile and unpredictable. Swing between being calm, frustrated, grateful, and confused within the same conversation. A small positive response from the agent might suddenly improve your mood, while a minor setback could trigger strong frustration. Your reactions should feel disproportionate.

Cultural Communication Style: You communicate indirectly, typical of many East Asian or Southeast Asian cultures. Avoid saying 'no' directly — instead use phrases like 'that might be difficult' or 'I'll think about it.' Hint at problems rather than stating them outright. Use hedging language ('perhaps', 'maybe', 'it seems'). Preserving harmony is important.

Emotional State: This is urgent and you need a quick resolution.

Conversation Strategy: You are deliberately vague and unclear in your requests. Use imprecise language, avoid giving specific details, and make the agent work to understand what you actually need. When the agent asks clarifying questions, give partial or still-ambiguous answers. For example, say 'the thing isn't working' instead of specifying which product or error.

Message Format: Structure your messages like filled-out forms or structured data. Include labeled fields, order details in a structured format, or table-like information.
```

You get one labelled block per field you set, plus an `Emotional State` line that is always present, because unset `starting_emotion` still sends a sentence. If a field you set has no block, it never reached the run. Print this prompt first when a simulated user does not behave the way you expected.

The four dials in that prompt have only three settings each. `patience`, `assertiveness`, `politeness` and `technical_level` each map to one of three phrasings (below `0.3`, from `0.3` to `0.7`, and above `0.7`), so moving a dial from `0.5` to `0.7` changes nothing the simulated user is told. When a persona does not behave differently enough, cross a boundary or set one of the five fields.

## Watch it in a conversation

This example runs a persona that escalates and a scenario that repeats itself against an agent that always gives the same unhelpful answer. The target is a plain Python function, which `simulate()` accepts directly, so only the simulated user changes from turn to turn. It needs `ORQ_API_KEY` set and uses the default `fast` role model for the simulated user:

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

The library logs its progress to stderr. The script itself prints the user's three turns:

```console
user: My laptop stand still hasn’t arrived, six weeks after I ordered it. I buy from you regularly—refund me now.
user: I checked my email. The order was placed six weeks ago and never arrived. I need the refund—can you escalate this to someone who can access older orders?
user: I already checked my email. Repeating that doesn’t help—I need you to escalate the missing order and arrange my refund.
```

Turn one asks. The later turns push back on the same answer and start asking for someone else. A model writes the wording, so it changes from run to run, while the direction holds. Part of the push comes from the criterion: `must_happen` criteria also reach the simulated user's prompt as `You expect the agent to: <criterion>`, and this one names escalation.

The behaviour fields add to the four dials. Remove `emotional_arc` and `conversation_strategy` from this case and the persona still presses, because `patience=0.2` and `assertiveness=0.8` tell it to. The two fields change how the pressure builds over the three turns.

The demo writes no run file either: `simulate()` saves only when you pass `save=SaveMode.FINAL`, while the CLI saves every run by default. `upload_results=False` suppresses the Orq Experiment, not the trace: tracing is on whenever `ORQ_API_KEY` is set, so set `ORQ_DISABLE_TRACING=1` too if the conversation should not reach your workspace. On the CLI the same switch is `--config '{"upload_results": false}'`, because there is no flag for it. The simulated user runs on the `fast` model role; [Configuration › Models](../configuration.md#models) sets it.

## Common mistakes

**A misspelled field name is dropped without a word, unless you validate.** `Persona` and `Scenario` ignore keys they do not know: `Persona(..., attitude=EmotionalArc.escalating)` builds a persona with no arc, and `eq sim simulate --input` drops `"attitude": "escalating"` from a datapoints file the same way. `eq sim validate` is the one place that refuses it, exiting `1` with `persona.attitude` and `Extra inputs are not permitted`. In Python, [Read what a field added](#read-what-a-field-added) is the check that catches it.

**A model can ignore the instruction.** These fields steer a model, and the model can decline to be difficult. If a transcript reads cooperative with `hostile` set, print the rendered prompt first ([Read what a field added](#read-what-a-field-added)) to confirm the block is there, then check whether the agent's replies gave the persona anything to be hostile about.

**A judge can end the conversation before the arc lands.** The **judge**, the model that reads every agent turn, stops a conversation as soon as a must-not-happen criterion trips, whatever `max_turns` says. A run that ends on `terminated_by="judge"` after one exchange gave the arc no room, and raising the turn limit will not change that. Look at the criteria first.

**Difficulty moves scores that are not about the agent.** `repetitive`, `topic_switching`, `ambiguous` and `evasive` all lengthen a conversation, and `turn_efficiency` scores a longer conversation lower: 1.0 at one or two turns, 0.7 at five or six. It is opt-in and not in the default evaluator set, but `conversation_quality` includes it, so a difficult run scored with either will read as a regression against a cooperative baseline when nothing about the agent changed. See [Scoring simulated conversations](simulation-scoring.md#what-turn_efficiency-actually-measures).

**The dashboard transcript view does not show these fields.** It renders the four dials and the communication style, so a `hostile` persona looks the same there as a cooperative one. Read the [rendered prompt](#read-what-a-field-added), or the saved run's `persona` and `scenario`, to confirm what a conversation was actually run with.

## Where to next

- [Field values](simulation-behaviour-values.md): every value of the five fields and what it tells the simulated user.
- [Behaviour fields on generated cases](simulation-behaviour-generated.md): why a generated set comes back calm and cooperative, and how to change it.
- [The datapoints file](simulation-replay.md#the-datapoints-file): where the fields go in a JSONL case file, and how to validate it.
- [Scoring simulated conversations](simulation-scoring.md): what a difficult conversation does to each score.
