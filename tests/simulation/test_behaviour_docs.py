"""The behaviour-field value tables in the docs are a hand-kept copy of the enums.

Nothing else fails when a member is added, renamed or removed, so these tests compare
each table on `docs/guides/simulation-behaviour-values.md`, the field list on
`docs/guides/simulation-behaviour.md` and the `communication_style` sentence on
`docs/guides/agent-simulation.md` with the enums they document.
"""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path

import pytest

from evaluatorq.simulation.contracts import (
    CommunicationStyle,
    ConversationStrategy,
    CulturalContext,
    EmotionalArc,
    InputFormat,
    StartingEmotion,
)

_DOCS = Path(__file__).resolve().parents[2] / 'docs' / 'guides'
_BEHAVIOUR = _DOCS / 'simulation-behaviour.md'
_VALUES = _DOCS / 'simulation-behaviour-values.md'

_FIELD_ENUMS: dict[str, type[Enum]] = {
    'emotional_arc': EmotionalArc,
    'cultural_context': CulturalContext,
    'starting_emotion': StartingEmotion,
    'conversation_strategy': ConversationStrategy,
    'input_format': InputFormat,
}


def _section(text: str, field: str) -> str:
    match = re.search(rf'^## `{field}`: .*?$(.*?)(?=^## |\Z)', text, flags=re.MULTILINE | re.DOTALL)
    assert match is not None, f'no "## `{field}`: ..." section on {_VALUES.name}'
    return match.group(1)


def _table_values(section: str) -> list[str]:
    """First-column backticked values of the section's table, header row excluded."""
    return re.findall(r'^\| `([a-z_]+)` \|', section, flags=re.MULTILINE)


@pytest.mark.parametrize('field', list(_FIELD_ENUMS))
def test_value_table_lists_exactly_the_enum_members(field: str) -> None:
    documented = _table_values(_section(_VALUES.read_text(encoding='utf-8'), field))
    declared = [member.value for member in _FIELD_ENUMS[field]]
    assert sorted(documented) == sorted(declared), (
        f'{_VALUES.name} `{field}` table: missing {sorted(set(declared) - set(documented))}, '
        f'not in {_FIELD_ENUMS[field].__name__}: {sorted(set(documented) - set(declared))}'
    )
    assert len(documented) == len(set(documented)), f'`{field}` table repeats a value'


def test_overview_table_lists_the_five_fields() -> None:
    overview = re.search(
        r'^## The five fields$(.*?)(?=^## )', _BEHAVIOUR.read_text(encoding='utf-8'), flags=re.MULTILINE | re.DOTALL
    )
    assert overview is not None
    fields = re.findall(r'^\| \[`([a-z_]+)`\]', overview.group(1), flags=re.MULTILINE)
    assert fields == list(_FIELD_ENUMS)


def test_agent_simulation_names_every_communication_style() -> None:
    text = (_DOCS / 'agent-simulation.md').read_text(encoding='utf-8')
    sentence = re.search(r'`communication_style` — one of (.*?) —', text)
    assert sentence is not None, 'agent-simulation.md no longer lists the communication_style values'
    assert sorted(re.findall(r'`([a-z_]+)`', sentence.group(1))) == sorted(m.value for m in CommunicationStyle)
