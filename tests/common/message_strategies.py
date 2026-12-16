"""Hypothesis strategies for transcripts with tool calls, shared by the pairing and Responses-input property tests.

Call ids come from a tiny pool so that repeated ids, results before their call, results after a later user turn and
orphan results all turn up in the first few dozen examples.
"""

from __future__ import annotations

from hypothesis import strategies as st

from evaluatorq.contracts import (
    FunctionCall,
    InputFileContent,
    InputImageContent,
    InputTextContent,
    Message,
    StrategyToolCall,
)

CALL_IDS = st.sampled_from(['call_a', 'call_b', 'call_c'])
ROLES = ('user', 'assistant', 'tool', 'system')

_text = st.text(max_size=12)
_parts = st.lists(
    st.one_of(
        st.builds(InputTextContent, type=st.just('input_text'), text=_text),
        st.builds(InputImageContent, type=st.just('input_image'), image_url=st.just('https://example.com/a.png')),
        st.builds(InputFileContent, type=st.just('input_file'), file_id=st.just('file_1')),
    ),
    max_size=3,
)
contents = st.none() | _text | _parts

_arguments = st.sampled_from(['', '{}', '{"city": "Paris"}', '[1, 2]', '{"cut": ', 'not json'])
tool_calls = st.builds(
    StrategyToolCall,
    id=CALL_IDS,
    function=st.builds(FunctionCall, name=st.sampled_from(['search', 'lookup']), arguments=_arguments),
    item_id=st.sampled_from([None, 'fc_123', 'toolu_123']),
)

user_messages = st.builds(Message, role=st.just('user'), content=contents)
system_messages = st.builds(Message, role=st.just('system'), content=_text)
assistant_messages = st.builds(
    Message,
    role=st.just('assistant'),
    content=contents,
    tool_calls=st.none() | st.lists(tool_calls, max_size=3),
)
tool_messages = st.builds(Message, role=st.just('tool'), content=contents, tool_call_id=st.none() | CALL_IDS)

transcripts = st.lists(
    st.one_of(user_messages, system_messages, assistant_messages, assistant_messages, tool_messages, tool_messages),
    max_size=10,
)

# The raw rows `match_tool_results` reads: (role, ids of the row's calls, id a tool row answers). Unlike a
# `Message`, a call here may have no string id at all.
pairing_rows = st.lists(
    st.tuples(
        st.sampled_from(ROLES),
        st.lists(st.none() | CALL_IDS, max_size=3),
        st.none() | CALL_IDS,
    ),
    max_size=12,
)
