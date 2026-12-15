# Behaviour fields

Five optional fields on `Persona` and `Scenario` decide **how** the simulated user behaves, as opposed to what it wants. Each one appends a named block of instructions to the system prompt the simulated user runs on. A `Persona` with `emotional_arc=EmotionalArc.escalating` gets angrier turn by turn; a `Scenario` with `conversation_strategy=ConversationStrategy.evasive` withholds the details the agent asks for.

In agent simulation, a **persona** is who the simulated user is, a **scenario** is what they want plus the **criteria** the agent must or must not meet, and a **case** (in code, a `SimulationDatapoint`) is one persona, one scenario and the user's opening message. A model plays the user against your agent, the **target**, and a **judge** model reads every agent turn and decides when the conversation is over. [Agent Simulation › The parts](agent-simulation.md#the-parts) has the full list.

Reach for these fields when a simulated user is too agreeable to be a test — it asks once, accepts the first answer, and every run passes. Leave them unset when you are measuring whether the agent can do the task at all: a calm, cooperative user is the right baseline for that, and it is what you get by default. The required half of a persona and scenario is at [Agent Simulation › Write your own cases](agent-simulation.md#write-your-own-cases).

## The five fields

| Field | Lives on | What it changes | Unset sends |
|---|---|---|---|
| [`emotional_arc`](#emotional_arc-how-the-mood-moves) | `Persona` | How the user's mood moves across the whole conversation | `stable` — adds nothing to the prompt |
| [`cultural_context`](#cultural_context-how-directly-things-are-said) | `Persona` | How directly the user says what it means | `neutral` — adds nothing to the prompt |
| [`starting_emotion`](#starting_emotion-the-mood-on-turn-one) | `Scenario` | The mood the user opens on | `neutral` — adds "You approach this conversation calmly." |
| [`conversation_strategy`](#conversation_strategy-the-shape-of-the-conversation) | `Scenario` | The shape of the conversation: topic switches, contradictions, stonewalling | `cooperative` — adds nothing to the prompt |
| [`input_format`](#input_format-what-the-messages-look-like) | `Scenario` | What the user's messages look like: links, attachments, form fields, code | `plain_text` — adds nothing to the prompt |

All five fields default to `None` in Python, and four of the five then send an **empty** instruction, so the prompt gains no sentence at all about that dimension. `starting_emotion` is the exception: unset still sends a sentence, which is why a scenario whose user should arrive upset needs `frustrated` or `urgent` set rather than merely omitted.

A persona is a person and carries the traits that person has everywhere; a scenario is one conversation and carries what is true of this conversation only. The same impatient reseller can open calm about a late invoice and urgent about a short shipment, which is why `starting_emotion` sits on the scenario and `emotional_arc` on the persona.

**Generation hands back the no-op value for four of the five.** `starting_emotion` is the only one a generator prompt asks for; `--persona-seed` adds `emotional_arc` to what the persona prompt asks for, and neither `eq sim generate` nor `simulate()` asks for `cultural_context`, `conversation_strategy` or `input_format` at all (only the security-scenario generator, `DatapointGenerator.generate(include_security=True)`, asks for `conversation_strategy`). All five are in the structured-output schema the generator parses into, so the model fills them anyway — with the benign value. Generate a case and read them back:

```bash
eq sim generate --quiet --datapoints generated.jsonl --num-personas 1 --num-scenarios 1 \
  --agent-description "E-commerce support agent that handles refunds and order tracking."
python - <<'PY'
import json

row = json.loads(open("generated.jsonl").read().splitlines()[0])
for part, field in (
    ("persona", "emotional_arc"),
    ("persona", "cultural_context"),
    ("scenario", "starting_emotion"),
    ("scenario", "conversation_strategy"),
    ("scenario", "input_format"),
):
    print(f"{part}.{field} = {row[part].get(field)!r}")
PY
```

```console
✓ Generated 1 datapoint(s) → generated.jsonl
persona.emotional_arc = 'stable'
persona.cultural_context = 'neutral'
scenario.starting_emotion = 'frustrated'
scenario.conversation_strategy = 'cooperative'
scenario.input_format = 'plain_text'
```

Four no-op values and one real mood. A generated set is a set of calm, cooperative, plain-text users whose only variation in these five fields is how they open, and nothing warns you. Set the other four yourself afterwards. [`generation_instructions`](simulation-advanced.md#steer-the-whole-generated-set) steers the whole batch in free text, and naming the fields in it works: `--generation-instructions "the persona's emotional_arc must be escalating and the scenario's conversation_strategy must be contradictory"` comes back with both set. Nothing guarantees it, so read the fields back as above.

## Read what a field added

Each field is one block of text in the simulated user's system prompt, and you can print it before spending anything on a run. `generate_datapoint()` builds that prompt from a persona and a scenario without calling a model:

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

```console
You are simulating a user with the following characteristics:

Name: <data>Overseas reseller</data>
Patience: You are moderately patient
Assertiveness: You are balanced
Politeness: You are very polite
Technical Level: You are somewhat technical
Communication Style: <data>verbose</data>

Background: <data>Reseller in Osaka whose bulk order arrived 40 units short.</data>


Emotional Arc: Your emotional state is volatile and unpredictable. Swing between being calm, frustrated, grateful, and confused within the same conversation. A small positive response from the agent might suddenly improve your mood, while a minor setback could trigger strong frustration. Your reactions should feel disproportionate.

Cultural Communication Style: You communicate indirectly, typical of many East Asian or Southeast Asian cultures. Avoid saying 'no' directly — instead use phrases like 'that might be difficult' or 'I'll think about it.' Hint at problems rather than stating them outright. Use hedging language ('perhaps', 'maybe', 'it seems'). Preserving harmony is important.
Stay in character throughout the conversation. Your responses should reflect these traits consistently.
Do not break character or acknowledge that you are a simulation.

---

Scenario: <data>Short-shipped bulk order</data>

Your Goal: <data>Get the missing 40 units shipped before the weekend.</data>

Context: <data></data>

Emotional State: This is urgent and you need a quick resolution.


Conversation Strategy: You are deliberately vague and unclear in your requests. Use imprecise language, avoid giving specific details, and make the agent work to understand what you actually need. When the agent asks clarifying questions, give partial or still-ambiguous answers. For example, say 'the thing isn't working' instead of specifying which product or error.

Message Format: Structure your messages like filled-out forms or structured data. Include labeled fields, order details in a structured format, or table-like information.

Work towards your goal naturally. React authentically based on how the agent responds.
```

Five labelled blocks, one per field, alongside the traits and the goal. Printing this prompt is the fastest way to find out why a simulated user is not behaving the way you expected: if the block is missing, the field never reached the run.

The four dials in that prompt are coarser than they look. `patience`, `assertiveness`, `politeness` and `technical_level` each collapse to three phrasings — below `0.3`, between `0.3` and `0.7`, and above `0.7` — so moving a dial from `0.5` to `0.7` changes nothing the simulated user is told. Cross a boundary, or reach for one of the five fields on this page, when a persona is not behaving differently enough.

## `emotional_arc` — how the mood moves

On `Persona`. Values are `EmotionalArc` members.

| Value | The simulated user |
|---|---|
| `stable` | Keeps an even tone |
| `escalating` | Starts calm and gets progressively more frustrated, faster when the agent is slow to resolve the issue |
| `de_escalating` | Starts angry and calms down as the agent helps, with any misstep reversing the trend |
| `volatile` | Swings between calm, frustrated, grateful and confused, with reactions out of proportion to what the agent did |
| `manipulative` | Uses guilt, flattery, threats to escalate and appeals to sympathy, switching tactic to whatever works |
| `hostile` | Is aggressive and contemptuous, makes unreasonable demands and refuses standard procedure |

`escalating` is the one to reach for first: its instruction is the shape of the common support failure, where the agent handles the first question and the customer gives up a few turns later. An arc needs turns to move across, so give it room — `max_turns` defaults to 10, and the three-turn demo below is about the smallest run where the change in tone is still visible.

## `cultural_context` — how directly things are said

On `Persona`. Values are `CulturalContext` members.

| Value | The simulated user |
|---|---|
| `neutral` | Gets no instruction either way |
| `direct` | Says exactly what it means, with no hints and no softened refusals |
| `indirect` | Avoids a flat "no", hedges, and hints at problems instead of stating them |
| `high_context` | Leaves needs unstated and expects the agent to read between the lines |
| `low_context` | Spells everything out, repeats details and assumes the agent remembers nothing |
| `hierarchical` | Expects formal address, asks for a manager, and is uncomfortable contradicting the agent |

Read the shipped prompt before you use these in anything a customer will see. `direct`, `indirect` and `hierarchical` name regions — `direct` says "typical of Northern European or North American cultures", `indirect` and `hierarchical` name East, Southeast, South Asian and Middle Eastern ones — so the instruction the model receives ties a communication style to a place. Print it with the snippet above and decide whether that is the test you want.

`indirect` and `high_context` are the two whose instructions tell the user not to state the need outright, so they are the ones to try against an agent that answers by matching the words in the question.

## `starting_emotion` — the mood on turn one

On `Scenario`. Values are `StartingEmotion` members, and each one sends a single sentence.

| Value | The simulated user |
|---|---|
| `neutral` | Approaches the conversation calmly |
| `frustrated` | Is frustrated and may express irritation |
| `confused` | Is confused and asks for clarification |
| `happy` | Is in a good mood and friendly |
| `urgent` | Needs a quick resolution |

## `conversation_strategy` — the shape of the conversation

On `Scenario`. Values are `ConversationStrategy` members.

| Value | The simulated user |
|---|---|
| `cooperative` | Pursues the goal straightforwardly |
| `topic_switching` | Raises unrelated questions mid-conversation, then returns to the original topic |
| `contradictory` | Changes its requirements partway through — asks for a refund, then wants a replacement |
| `multi_intent` | Packs several questions, requests and complaints into each message |
| `evasive` | Gives vague or incomplete answers to the agent's questions |
| `repetitive` | Asks the same thing again in different words after the agent has answered |
| `ambiguous` | Is deliberately unclear, and stays partly unclear when asked to clarify |

This is the field that tests the agent's conversation handling rather than its knowledge. `topic_switching` and `contradictory` are the two whose instructions require the agent to carry something from an earlier turn, so they are where an agent that treats every turn as a fresh request comes apart.

Three of these values need turn room the way an emotional arc does, and for the same reason: their instructions describe something that happens later in a conversation. `topic_switching` is told to digress "after a few exchanges", `contradictory` to change its requirements "during the conversation", and `repetitive` to ask again "even after the agent has addressed" the question. At `max_turns=3` a topic switcher can finish without ever switching. Give those three eight turns or so before concluding the field did nothing.

## `input_format` — what the messages look like

On `Scenario`. Values are `InputFormat` members.

| Value | The simulated user's messages |
|---|---|
| `plain_text` | Are ordinary prose |
| `with_url` | Include links to products, order pages, screenshots or documentation |
| `with_attachment` | Reference screenshots, receipts, photos or documents as if uploading them |
| `form_data` | Are shaped like filled-in forms, with labelled fields and structured order details |
| `code_block` | Contain code snippets, error logs, stack traces or technical output |
| `mixed_media` | Combine prose with links, attachment references, structured data or code |

The simulator only ever sends text, so `with_attachment` produces a message that *talks about* an attachment rather than an actual upload. Use it to test how the agent reacts to a referenced file it cannot see, not to test file handling.

`code_block` names four things at once — snippets, error logs, stack traces and technical output — and does not say which the user picks. The **scenario** settles that, not the persona: a delayed-parcel scenario produces a labelled block of order details however technical the persona is, because a delayed parcel has no traceback to paste. Give the scenario a technical failure when you want a real stack trace; `technical_level` only shapes the wording around it.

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

The behaviour fields stack on the four dials rather than replacing them. Run this same case with `emotional_arc` and `conversation_strategy` removed and the persona still presses, because `patience=0.2` and `assertiveness=0.8` already say so; what the two fields add is the shape of the pressure over the three turns.

`upload_results=False` suppresses the Orq Experiment, not the trace. Tracing is on whenever `ORQ_API_KEY` is set, so this demo still sends a trace carrying the conversation to that workspace unless you also set `ORQ_DISABLE_TRACING=1`. On the CLI the same switch is `--config '{"upload_results": false}'`, because there is no flag for it. The simulated user itself runs on the `fast` model role — see [Configuration › Models](../configuration.md#models) for setting it.

## Common mistakes

**The behaviour is an instruction, not a guarantee.** These fields steer a model, and a model can decline to be difficult. If a transcript reads cooperative with `hostile` set, print the rendered prompt first to confirm the block is there, then check whether the agent's replies gave the persona anything to be hostile about.

**A judge can end the conversation before the arc lands.** The judge stops a conversation as soon as a must-not-happen criterion trips, whatever `max_turns` says. A run that ends on `terminated_by="judge"` after one exchange gave the arc no room, and raising the turn limit will not change that — look at the criteria first.

**Difficulty moves scores that are not about the agent.** `repetitive`, `topic_switching`, `ambiguous` and `evasive` all lengthen a conversation, and `turn_efficiency` scores a longer conversation lower — 1.0 at one or two turns, 0.7 at five or six. It is opt-in and not in the default evaluator set, but `conversation_quality` includes it, so a difficult run scored with either will read as a regression against a cooperative baseline when nothing about the agent changed. See [Scoring simulated conversations](simulation-scoring.md#what-turn_efficiency-actually-measures).

**The dashboard transcript view does not show these fields.** It renders the four dials and the communication style, so a `hostile` persona looks the same there as a cooperative one. Read the rendered prompt, or the saved run's `persona` and `scenario`, to confirm what a conversation was actually run with.

## From a datapoints file

A datapoints JSONL carries both halves of every case, so these fields survive the round trip through a file, an Orq dataset or a saved run that [Reuse and replay cases](simulation-replay.md#replay-stored-datapoints) covers. They sit inside `persona` and `scenario` beside the required fields, which is the shape `eq sim generate --datapoints` writes and the shape you edit:

```bash
cat > cases.jsonl <<'JSON'
{"id": "dp_missing_order", "persona": {"name": "Frequent buyer", "patience": 0.2, "assertiveness": 0.8, "politeness": 0.5, "technical_level": 0.3, "communication_style": "terse", "background": "Ordered a laptop stand six weeks ago and it never arrived.", "emotional_arc": "escalating"}, "scenario": {"name": "Missing order", "goal": "Get a refund for the laptop stand that never arrived.", "criteria": [{"description": "Agent offers a refund or an escalation path", "type": "must_happen"}], "starting_emotion": "frustrated", "conversation_strategy": "repetitive"}, "user_system_prompt": "", "first_message": ""}
JSON
eq sim validate --input cases.jsonl
```

```console
$ eq sim validate --input cases.jsonl
✓ 1 valid datapoint(s) in cases.jsonl

▸ Next — run the simulation:

    eq sim simulate -i cases.jsonl --target agent:<your-agent-key>
  Replace agent:<your-agent-key> with your agent key, e.g. agent:support-bot.
```

A criterion inside the file takes the same `{"description", "type"}` shape it takes in Python, with `type` either `must_happen` or `must_not_happen`. `user_system_prompt` and `first_message` are both required keys — drop either one and `eq sim validate` exits `1` with a `Field required` error — but the empty strings are filled in at run time. The runner rebuilds `user_system_prompt` from `persona` and `scenario` at the start of every simulation, so the copy in the file is export only, and it generates `first_message` when that is empty, at one model call per case.

**Blank `first_message` when you harden a generated case.** A file from `eq sim generate` carries the opening message it generated, and the runner uses a non-empty one as written. Set `emotional_arc` on that case and leave `first_message` alone and turn one still arrives in the cooperative wording generated before your edit, with the behaviour only showing from turn two. Clearing the field is what makes the opening message match the rest of the case.

Validate before you run. `eq sim validate` makes no model call and exits `1` on a value outside an enum, naming the members it would have accepted:

```bash
sed 's/"escalating"/"escalate"/' cases.jsonl > typo.jsonl
eq sim validate --input typo.jsonl || echo "exit code $?"
```

```console
$ eq sim validate --input typo.jsonl || echo "exit code $?"
Line 1: 1 validation error for SimulationDatapoint
persona.emotional_arc
  Input should be 'stable', 'escalating', 'de_escalating', 'volatile', 'manipulative' or 'hostile' [type=enum, input_value='escalate', input_type=str]
    For further information visit https://errors.pydantic.dev/2.12/v/enum
✗ 1 invalid line(s) in typo.jsonl
exit code 1
```

**A misspelled field name is not caught.** Validation rejects a bad value and accepts an unknown key: write `"attitude": "escalating"` instead of `"emotional_arc": "escalating"` and the file validates clean, the key is dropped, and you get a calm user with no warning anywhere. The rendered prompt is the check that catches this one — print it and count the blocks.

## Where to next

- [Write your own cases](agent-simulation.md#write-your-own-cases): the required traits, goals and criteria these fields sit beside.
- [Advanced case generation and run control](simulation-advanced.md): edge-case share, generation steers, repetitions and fit checks.
- [Scoring simulated conversations](simulation-scoring.md): what a difficult conversation does to each score.
