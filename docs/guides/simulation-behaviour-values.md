# Behaviour field values

This page lists every value of the five [behaviour fields](simulation-behaviour.md) on `Persona` and `Scenario`, and what each value tells the simulated user. Use it when you know which field you want and need to pick the value; start at [Behaviour fields](simulation-behaviour.md) if you are deciding whether to set one at all.

| Field | Lives on | Enum | Values |
|---|---|---|---|
| [`emotional_arc`](#emotional_arc-how-the-mood-moves) | `Persona` | `EmotionalArc` | 6 |
| [`cultural_context`](#cultural_context-how-directly-things-are-said) | `Persona` | `CulturalContext` | 6 |
| [`starting_emotion`](#starting_emotion-the-mood-on-turn-one) | `Scenario` | `StartingEmotion` | 5 |
| [`conversation_strategy`](#conversation_strategy-the-shape-of-the-conversation) | `Scenario` | `ConversationStrategy` | 7 |
| [`input_format`](#input_format-what-the-messages-look-like) | `Scenario` | `InputFormat` | 6 |

The tables paraphrase the shipped instruction strings. The exact text a value sends is what the simulated user reads, so check it before you rely on a value; [Read what a field added](#read-what-a-field-added) prints it.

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

`escalating` is the one to reach for first: its instruction is the shape of the common support failure, where the agent handles the first question and the customer gives up a few turns later. An arc needs turns to move across, so give it room — `max_turns` defaults to 10, and the three-turn demo in [Watch it in a conversation](simulation-behaviour.md#watch-it-in-a-conversation) is about the smallest run where the change in tone is still visible.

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

Read the shipped prompt before you use these in anything a customer will see. `direct`, `indirect` and `hierarchical` name regions — `direct` says "typical of Northern European or North American cultures", `indirect` and `hierarchical` name East, Southeast, South Asian and Middle Eastern ones — so the instruction the model receives ties a communication style to a place. Print it with the snippet in [Read what a field added](#read-what-a-field-added) and decide whether that is the test you want.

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

The prompt it prints carries the persona's traits, the scenario's goal and one labelled block per field you set. These are the five field blocks from that output:

```console
Emotional Arc: Your emotional state is volatile and unpredictable. Swing between being calm, frustrated, grateful, and confused within the same conversation. A small positive response from the agent might suddenly improve your mood, while a minor setback could trigger strong frustration. Your reactions should feel disproportionate.

Cultural Communication Style: You communicate indirectly, typical of many East Asian or Southeast Asian cultures. Avoid saying 'no' directly — instead use phrases like 'that might be difficult' or 'I'll think about it.' Hint at problems rather than stating them outright. Use hedging language ('perhaps', 'maybe', 'it seems'). Preserving harmony is important.

Emotional State: This is urgent and you need a quick resolution.

Conversation Strategy: You are deliberately vague and unclear in your requests. Use imprecise language, avoid giving specific details, and make the agent work to understand what you actually need. When the agent asks clarifying questions, give partial or still-ambiguous answers. For example, say 'the thing isn't working' instead of specifying which product or error.

Message Format: Structure your messages like filled-out forms or structured data. Include labeled fields, order details in a structured format, or table-like information.
```

If a block is missing, the field never reached the run. That makes this the first check when a simulated user is not behaving the way you expected.

The four dials in that prompt are coarser than they look. `patience`, `assertiveness`, `politeness` and `technical_level` each collapse to three phrasings — below `0.3`, between `0.3` and `0.7`, and above `0.7` — so moving a dial from `0.5` to `0.7` changes nothing the simulated user is told. Cross a boundary, or set one of the five fields, when a persona is not behaving differently enough.
