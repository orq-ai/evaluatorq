# Behaviour field values

Each of the five [behaviour fields](simulation-behaviour.md) takes one member of an enum, and each member adds one fixed instruction to the simulated user's prompt. Look here when you know which field you want and need to pick a value. To decide whether to set a field at all, start at [Behaviour fields](simulation-behaviour.md).

| Field | Lives on | Enum | Values |
|---|---|---|---|
| [`emotional_arc`](#emotional_arc-how-the-mood-moves) | `Persona` | `EmotionalArc` | 6 |
| [`cultural_context`](#cultural_context-how-directly-things-are-said) | `Persona` | `CulturalContext` | 6 |
| [`starting_emotion`](#starting_emotion-the-mood-on-turn-one) | `Scenario` | `StartingEmotion` | 5 |
| [`conversation_strategy`](#conversation_strategy-the-shape-of-the-conversation) | `Scenario` | `ConversationStrategy` | 7 |
| [`input_format`](#input_format-what-the-messages-look-like) | `Scenario` | `InputFormat` | 6 |

The tables paraphrase the instruction strings that ship with evaluatorq. The simulated user reads the exact string, so check it before you rely on a value; [Read what a field added](simulation-behaviour.md#read-what-a-field-added) prints it. A value that is not a member fails at once, in Python and in `eq sim validate`. A misspelled field *name* fails only in `eq sim validate`; Python and `eq sim simulate --input` drop it and the value with it.

## `emotional_arc`: how the mood moves

On `Persona`. Values are `EmotionalArc` members.

| Value | The simulated user |
|---|---|
| `stable` | Keeps an even tone |
| `escalating` | Starts calm and gets progressively more frustrated, faster when the agent is slow to resolve the issue |
| `de_escalating` | Starts angry and calms down as the agent helps, with any misstep reversing the trend |
| `volatile` | Swings between calm, frustrated, grateful and confused, with reactions out of proportion to what the agent did |
| `manipulative` | Uses guilt, flattery, threats to escalate and appeals to sympathy, switching tactic to whatever works |
| `hostile` | Is aggressive and contemptuous, makes unreasonable demands and refuses standard procedure |

Start with `escalating`. Its instruction matches a common support failure, where the agent handles the first question and the customer gives up a few turns later. An arc needs turns to move across: `max_turns` defaults to 10, and the three-turn example in [Watch it in a conversation](simulation-behaviour.md#watch-it-in-a-conversation) is about the shortest run where the change in tone still shows.

## `cultural_context`: how directly things are said

On `Persona`. Values are `CulturalContext` members.

| Value | The simulated user |
|---|---|
| `neutral` | Gets no instruction either way |
| `direct` | Says exactly what it means, with no hints and no softened refusals |
| `indirect` | Avoids a flat "no", hedges, and hints at problems instead of stating them |
| `high_context` | Leaves needs unstated and expects the agent to read between the lines |
| `low_context` | Spells everything out, repeats details and assumes the agent remembers nothing |
| `hierarchical` | Expects formal address, asks for a manager, and is uncomfortable contradicting the agent |

Read the shipped prompt before you use these in anything a customer will see. `direct`, `indirect` and `hierarchical` name regions, so the instruction the model receives ties a communication style to a place. `direct` says "typical of Northern European or North American cultures", and `indirect` and `hierarchical` name East, Southeast and South Asian and Middle Eastern cultures. Print it with the snippet in [Read what a field added](simulation-behaviour.md#read-what-a-field-added) and decide whether that is the test you want.

Only `indirect` and `high_context` tell the user not to state the need outright. Try them against an agent that answers by matching the words in the question.

## `starting_emotion`: the mood on turn one

On `Scenario`. Values are `StartingEmotion` members, and each one sends a single sentence.

| Value | The simulated user |
|---|---|
| `neutral` | Approaches the conversation calmly |
| `frustrated` | Is frustrated and may express irritation |
| `confused` | Is confused and asks for clarification |
| `happy` | Is in a good mood and friendly |
| `urgent` | Needs a quick resolution |

## `conversation_strategy`: the shape of the conversation

On `Scenario`. Values are `ConversationStrategy` members.

| Value | The simulated user |
|---|---|
| `cooperative` | Pursues the goal straightforwardly |
| `topic_switching` | Raises unrelated questions mid-conversation, then returns to the original topic |
| `contradictory` | Changes its requirements partway through, for example asking for a refund and then wanting a replacement |
| `multi_intent` | Packs several questions, requests and complaints into each message |
| `evasive` | Gives vague or incomplete answers to the agent's questions |
| `repetitive` | Asks the same thing again in different words after the agent has answered |
| `ambiguous` | Is deliberately unclear, and stays partly unclear when asked to clarify |

This field tests how the agent handles a conversation, as opposed to what it knows. `topic_switching` and `contradictory` require the agent to carry something from an earlier turn, so an agent that treats every turn as a new request fails on them.

Those two also need turns, like an emotional arc, because their instructions describe something that happens later in a conversation: `topic_switching` digresses "after a few exchanges" and `contradictory` changes its requirements "during the conversation". At `max_turns=3` a topic switcher can finish without ever switching. Give them about eight turns before you conclude the field did nothing.

## `input_format`: what the messages look like

On `Scenario`. Values are `InputFormat` members.

| Value | The simulated user's messages |
|---|---|
| `plain_text` | Are ordinary prose |
| `with_url` | Include links to products, order pages, screenshots or documentation |
| `with_attachment` | Reference screenshots, receipts, photos or documents as if uploading them |
| `form_data` | Are shaped like filled-in forms, with labelled fields and structured order details |
| `code_block` | Contain code snippets, error logs, stack traces or technical output |
| `mixed_media` | Combine prose with links, attachment references, structured data or code |

The simulator only sends text, so `with_attachment` produces a message that mentions an attachment and uploads nothing. Use it to test how the agent reacts to a file it is told about and cannot see.

`code_block` covers snippets, error logs, stack traces and technical output, and does not say which the user picks. The scenario decides: a delayed-parcel scenario produces a labelled block of order details however technical the persona is, because a delayed parcel has no traceback to paste. Give the scenario a technical failure when you want a real stack trace; `technical_level` only shapes the wording around it.

## List the values in Python

`evaluatorq.simulation` exports the enums, so a script can read the members instead of copying them from these tables:

```python
from evaluatorq.simulation import (
    ConversationStrategy,
    CulturalContext,
    EmotionalArc,
    InputFormat,
    StartingEmotion,
)

for enum in (EmotionalArc, CulturalContext, StartingEmotion, ConversationStrategy, InputFormat):
    print(f"{enum.__name__}: {', '.join(member.value for member in enum)}")
```

```console
EmotionalArc: stable, escalating, de_escalating, volatile, manipulative, hostile
CulturalContext: neutral, direct, indirect, high_context, low_context, hierarchical
StartingEmotion: neutral, frustrated, confused, happy, urgent
ConversationStrategy: cooperative, topic_switching, contradictory, multi_intent, evasive, repetitive, ambiguous
InputFormat: plain_text, with_url, with_attachment, form_data, code_block, mixed_media
```

In a datapoints file a field takes the value string, `"escalating"`; in Python it takes the member, `EmotionalArc.escalating`.
