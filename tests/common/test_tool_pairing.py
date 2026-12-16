"""Tool pairing rules that decide what a target and a judge see of a transcript.

Added for surviving mutants in the weekly mutation run (mutation-weekly.yml). A wrong pairing is
silent: a dropped result makes an agent that acted look like it did nothing, and a kept orphan gets
the whole replay rejected by the provider.
"""

from __future__ import annotations

from evaluatorq.common.messages import EMPTY_ASSISTANT_TEXT, drop_unreplayable_tool_records, match_tool_results
from evaluatorq.contracts import FunctionCall, InputTextContent, StrategyToolCall
from evaluatorq.simulation.contracts import Message


def _call(call_id: str, *, args: str = '{}', incomplete: bool = False) -> StrategyToolCall:
    return StrategyToolCall(id=call_id, function=FunctionCall(name='f', arguments=args), incomplete=incomplete)


def _tool(call_id: str) -> Message:
    return Message(role='tool', tool_call_id=call_id, content='r')


# match_tool_results, strict (replay) mode


def test_strict_duplicate_result_is_an_orphan_at_its_row_index() -> None:
    rows = [('assistant', ['a'], None), ('tool', [], 'a'), ('tool', [], 'a')]

    assert match_tool_results(rows) == ({(0, 0): [1]}, [2])


def test_strict_first_unanswered_call_keeps_its_id_against_a_later_row() -> None:
    rows = [('assistant', ['a'], None), ('assistant', ['a'], None), ('tool', [], 'a')]

    assert match_tool_results(rows) == ({(0, 0): [2]}, [])


def test_a_call_without_an_id_does_not_hide_the_calls_after_it() -> None:
    rows = [('assistant', [None, 'a'], None), ('tool', [], 'a')]

    assert match_tool_results(rows) == ({(0, 1): [1]}, [])


# match_tool_results, tolerant (display) mode


def test_tolerant_surplus_result_attaches_to_the_call_it_answered() -> None:
    rows = [('assistant', ['a'], None), ('tool', [], 'a'), ('tool', [], 'a')]

    assert match_tool_results(rows, tolerant=True) == ({(0, 0): [1, 2]}, [])


def test_tolerant_surplus_result_is_keyed_by_its_own_id() -> None:
    rows = [('assistant', ['a', 'b'], None), ('tool', [], 'a'), ('tool', [], 'b'), ('tool', [], 'a')]

    assert match_tool_results(rows, tolerant=True) == ({(0, 0): [1, 3], (0, 1): [2]}, [])


def test_tolerant_later_row_replaces_an_unanswered_call() -> None:
    rows = [('assistant', ['x', 'a'], None), ('assistant', ['a'], None), ('tool', [], 'a')]

    assert match_tool_results(rows, tolerant=True) == ({(1, 0): [2]}, [])


def test_tolerant_repeated_id_in_one_row_queues_up() -> None:
    rows = [('assistant', ['a', 'a'], None), ('tool', [], 'a'), ('tool', [], 'a')]

    assert match_tool_results(rows, tolerant=True) == ({(0, 0): [1], (0, 1): [2]}, [])


# drop_unreplayable_tool_records


def test_replay_is_strict_by_default_so_a_repeated_id_keeps_the_first_call() -> None:
    messages = [
        Message(role='assistant', tool_calls=[_call('a')]),
        Message(role='assistant', tool_calls=[_call('a')]),
        _tool('a'),
    ]

    replay = drop_unreplayable_tool_records(messages)

    assert [(m.role, [tc.id for tc in m.tool_calls or []]) for m in replay] == [
        ('assistant', ['a']),
        ('tool', []),
        ('assistant', []),
    ]
    assert replay[2].content == EMPTY_ASSISTANT_TEXT


def test_rows_that_need_no_change_are_the_same_objects() -> None:
    messages = [
        Message(role='user', content='hi'),
        Message(role='assistant', content='hello'),
        Message(role='assistant', content='checking', tool_calls=[_call('a')]),
        _tool('a'),
    ]

    for incomplete_as_text in (False, True):
        replay = drop_unreplayable_tool_records(messages, incomplete_as_text=incomplete_as_text)
        assert all(out is original for out, original in zip(replay, messages, strict=True))


def test_judge_copy_marks_a_lost_call_and_a_kept_unknown_call_on_separate_lines() -> None:
    # The kept call carries a stale incomplete flag; its real tool row wins, so it gets no suffix.
    messages = [
        Message(role='assistant', content='', tool_calls=[_call('a'), _call('b', args='', incomplete=True)]),
        _tool('b'),
    ]

    judge_copy = drop_unreplayable_tool_records(messages, incomplete_as_text=True)

    assert judge_copy[0].content == '[tool_call: f({}) -> no result recorded]\n[tool_call: f(arguments unavailable)]'
    assert [tc.id for tc in judge_copy[0].tool_calls or []] == ['b']


def test_judge_copy_appends_the_marker_as_a_text_part_to_list_content() -> None:
    text = InputTextContent(type='input_text', text='Checking.')
    messages = [Message(role='assistant', content=[text], tool_calls=[_call('a')])]

    judge_copy = drop_unreplayable_tool_records(messages, incomplete_as_text=True)

    assert judge_copy[0].content == [
        text,
        InputTextContent(type='input_text', text='[tool_call: f({}) -> no result recorded]'),
    ]
