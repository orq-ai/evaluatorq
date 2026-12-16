# Behaviour fields on generated cases

Generated cases come back with calm, cooperative, plain-text simulated users unless you change them. This page covers what `eq sim generate` and `generate()` put in the five [behaviour fields](simulation-behaviour.md) and how to set them on a generated set; if you write every persona and scenario yourself, skip it.

## What generation sets

The generators fill all five fields, but the prompts that drive them ask for only one. All five are in the structured-output schema the generator parses into, so the model fills the four nobody asked for anyway, with the value that adds nothing to the prompt.

- `starting_emotion` is asked for by every scenario prompt, so it comes back with a real mood.
- `emotional_arc` is asked for only when you pass persona seeds: `--persona-seed` on the CLI, `persona_seeds=` in Python.
- `conversation_strategy` is asked for only by the security-scenario generator, `DatapointGenerator.generate(include_security=True)`, which `eq sim generate` and `generate()` do not use.
- `cultural_context` and `input_format` are never asked for.

Generate a case and read them back:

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

[`generation_instructions`](simulation-advanced.md#steer-the-whole-generated-set) steers the whole batch in free text, and naming the fields in it works: `--generation-instructions "the persona's emotional_arc must be escalating and the scenario's conversation_strategy must be contradictory"` comes back with both set. Nothing guarantees it, so read the fields back with the script above.

Or edit the cases after generating them. The fields sit inside `persona` and `scenario` in the datapoints file; [The datapoints file](simulation-replay.md#the-datapoints-file) shows one full line and how to validate it.

## Blank `first_message` when you harden a case

A file from `eq sim generate` carries the opening message it generated, and the runner uses a non-empty one as written. Set `emotional_arc` on that case and leave `first_message` alone and turn one still arrives in the cooperative wording generated before your edit, with the behaviour only showing from turn two. Clearing the field is what makes the opening message match the rest of the case.

Set `"first_message": ""` on every case you edit; the runner then writes a new opening message from the edited persona and scenario, at one model call per case.
