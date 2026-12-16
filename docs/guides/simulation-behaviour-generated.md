# Behaviour fields on generated cases

`eq sim generate` and `generate()` fill all five [behaviour fields](simulation-behaviour.md), but four of the five come back at the value that adds nothing to the prompt. Read this page when you generate cases and want the simulated users to be anything other than calm and cooperative; if you write every persona and scenario yourself, the generator never touches these fields and you can skip it.

## What generation sets

`starting_emotion` is the only one a generator prompt asks for; `--persona-seed` adds `emotional_arc` to what the persona prompt asks for, and neither `eq sim generate` nor `simulate()` asks for `cultural_context`, `conversation_strategy` or `input_format` at all (only the security-scenario generator, `DatapointGenerator.generate(include_security=True)`, asks for `conversation_strategy`). All five are in the structured-output schema the generator parses into, so the model fills them anyway — with the benign value. Generate a case and read them back:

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

A generated set is therefore a set of calm, cooperative, plain-text users whose only variation in these five fields is how they open, and nothing warns you.

## Set them on a generated set

There are two ways in, and you can combine them.

[`generation_instructions`](simulation-advanced.md#steer-the-whole-generated-set) steers the whole batch in free text, and naming the fields in it works: `--generation-instructions "the persona's emotional_arc must be escalating and the scenario's conversation_strategy must be contradictory"` comes back with both set. Nothing guarantees it, so read the fields back with the script above.

Or edit the cases after generating them. The fields sit inside `persona` and `scenario` in the datapoints file; [The datapoints file](simulation-replay.md#the-datapoints-file) shows one full line and how to validate it.

## Blank `first_message` when you harden a case

A file from `eq sim generate` carries the opening message it generated, and the runner uses a non-empty one as written. Set `emotional_arc` on that case and leave `first_message` alone and turn one still arrives in the cooperative wording generated before your edit, with the behaviour only showing from turn two. Clearing the field is what makes the opening message match the rest of the case.

In the datapoints file, set `"first_message": ""` on every case you edit. The runner generates a new opening message for an empty one, at one model call per case, from the edited persona and scenario.
