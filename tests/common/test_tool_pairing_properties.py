"""Property tests for tool-call pairing: `match_tool_results` and `drop_unreplayable_tool_records`."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from evaluatorq.common.messages import coerce_content_text, drop_unreplayable_tool_records, match_tool_results
from tests.common.message_strategies import pairing_rows, transcripts


@given(rows=pairing_rows, tolerant=st.booleans())
def test_pairing_accounts_for_every_tool_row_once_and_never_pairs_across_ids_or_turns(rows, tolerant):
    pairs, orphans = match_tool_results(rows, tolerant=tolerant)

    paired = [result for results in pairs.values() for result in results]
    # Every tool row is either a result or an orphan, exactly once; nothing else is either.
    assert sorted(paired + orphans) == [index for index, (role, _, _) in enumerate(rows) if role == 'tool']
    for (row, position), results in pairs.items():
        role, call_ids, _ = rows[row]
        assert role == 'assistant'
        assert call_ids[position] is not None
        if not tolerant:
            assert len(results) == 1, 'strict pairing gives a call at most one result'
        for result in results:
            assert rows[result][2] == call_ids[position], 'a result only answers a call with its own id'
            assert row < result, 'a result never answers a call that comes after it'
            assert all(rows[between][0] != 'user' for between in range(row + 1, result)), 'nor one before a user turn'


def _assert_replayable(messages):
    """Every call is followed directly by its one result, in call order, and no other tool row exists."""
    index = 0
    while index < len(messages):
        message = messages[index]
        assert message.role != 'tool', f'tool row {index} does not directly follow the call it answers'
        index += 1
        if message.role != 'assistant':
            continue
        calls = message.tool_calls or []
        assert calls or coerce_content_text(message.content).strip(), 'an assistant turn is never left empty'
        assert len({call.id for call in calls}) == len(calls)
        results = messages[index : index + len(calls)]
        assert [(m.role, m.tool_call_id) for m in results] == [('tool', call.id) for call in calls]
        index += len(calls)


@given(messages=transcripts, incomplete_as_text=st.booleans())
def test_the_replay_copy_pairs_every_call_with_one_result_and_keeps_every_other_turn(messages, incomplete_as_text):
    before = [m.model_dump() for m in messages]

    replay = drop_unreplayable_tool_records(messages, incomplete_as_text=incomplete_as_text)

    assert [m.model_dump() for m in messages] == before, 'the recorded transcript is never mutated'
    _assert_replayable(replay)
    # User and system turns survive as the same objects, in order; assistant turns are never dropped.
    assert [id(m) for m in replay if m.role in ('user', 'system')] == [
        id(m) for m in messages if m.role in ('user', 'system')
    ]
    assert sum(m.role == 'assistant' for m in replay) == sum(m.role == 'assistant' for m in messages)
    # Kept results are recorded rows, each used once.
    kept_results = [id(m) for m in replay if m.role == 'tool']
    assert len(set(kept_results)) == len(kept_results)
    assert set(kept_results) <= {id(m) for m in messages if m.role == 'tool'}
    if not incomplete_as_text:  # the judge's copy notes unknown arguments in text each pass, by design
        # Cleaning a clean copy changes nothing.
        again = drop_unreplayable_tool_records(replay)
        assert [m.model_dump() for m in again] == [m.model_dump() for m in replay]
