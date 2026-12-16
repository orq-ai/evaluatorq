"""Tests for extract_json utility."""

from evaluatorq.simulation.utils.extract_json import extract_json_from_response


def test_extract_from_code_block():
    content = '```json\n[{"name": "test"}]\n```'
    result = extract_json_from_response(content)
    assert result == '[{"name": "test"}]'


def test_extract_from_code_block_no_lang():
    content = '```\n[{"name": "test"}]\n```'
    result = extract_json_from_response(content)
    assert result == '[{"name": "test"}]'


def test_skips_non_json_fence_before_json_fence():
    content = '```python\nprint(1)\n```\n```json\n{"a": 1}\n```'
    result = extract_json_from_response(content)
    assert result == '{"a": 1}'


def test_extract_plain_array():
    content = 'Here is the result: [{"name": "test"}]'
    result = extract_json_from_response(content)
    assert result == '[{"name": "test"}]'


def test_extract_plain_object():
    content = 'The result: {"name": "test"}'
    result = extract_json_from_response(content)
    assert result == '{"name": "test"}'


def test_extract_empty_string():
    assert extract_json_from_response("") == ""


def test_extract_no_json():
    result = extract_json_from_response("just some text")
    assert result == "just some text"


def test_extract_nested_brackets():
    content = '[{"criteria": [{"type": "must_happen"}]}]'
    result = extract_json_from_response(content)
    assert '"must_happen"' in result


def test_extract_with_surrounding_text():
    content = (
        'Here are the personas:\n```json\n[{"name": "Alice"}]\n```\nHope that helps!'
    )
    result = extract_json_from_response(content)
    assert result == '[{"name": "Alice"}]'


def test_prefers_code_block_over_bare():
    content = '{"bare": true}\n```json\n{"block": true}\n```'
    result = extract_json_from_response(content)
    assert result == '{"block": true}'


def test_handles_escaped_quotes():
    content = '{"key": "value with \\"quotes\\""}'
    result = extract_json_from_response(content)
    assert '"key"' in result
    assert "quotes" in result


def test_returns_trimmed_fallback():
    result = extract_json_from_response("  no json here  ")
    assert result == "no json here"


def test_extracts_first_valid_json():
    content = 'start {"a": 1} middle {"b": 2} end'
    result = extract_json_from_response(content)
    assert result == '{"a": 1}'


def test_object_containing_array_extracts_the_object():
    # Array-before-object precedence used to pull the inner array out of an
    # unfenced object payload — the exact shape of a json_object fallback
    # response like {"recommendations": [...]}.
    content = 'Here you go: {"recommendations": [1, "ok"], "patterns_observed": "x"}'
    result = extract_json_from_response(content)
    assert result == '{"recommendations": [1, "ok"], "patterns_observed": "x"}'


def test_array_before_object_still_extracts_the_array():
    content = '[{"a": 1}, {"b": 2}] trailing {"c": 3}'
    result = extract_json_from_response(content)
    assert result == '[{"a": 1}, {"b": 2}]'


# The tests below were added for surviving mutants in the weekly mutation run (mutation-weekly.yml).
# Each pins one branch of the extractor that no other test reached.


def test_tagged_json_fence_wins_over_an_earlier_untagged_one():
    content = '```\n[1, 2]\n```\nand the answer:\n```JSON\n{"answer": 1}\n```'
    assert extract_json_from_response(content) == '{"answer": 1}'


def test_invalid_fence_falls_through_to_the_next_fence():
    content = '```\n{oops}\n```\n```\n[1, 2]\n```'
    assert extract_json_from_response(content) == '[1, 2]'


def test_object_wins_when_its_array_holds_objects():
    assert extract_json_from_response('{"a": [{"b": 1}]}') == '{"a": [{"b": 1}]}'


def test_array_wins_when_its_object_holds_arrays():
    assert extract_json_from_response('[{"a": [1]}]') == '[{"a": [1]}]'


def test_object_after_one_leading_character_still_wins_over_its_inner_array():
    assert extract_json_from_response('>{"a": [1]}') == '{"a": [1]}'


def test_array_at_index_one_wins_over_a_later_object():
    assert extract_json_from_response('>[1] {"a": 1}') == '[1]'


def test_brackets_inside_a_string_are_not_structure():
    assert extract_json_from_response('note: {"a": "}"}') == '{"a": "}"}'


def test_escaped_quote_keeps_the_string_open():
    content = 'note: {"a": "say \\"}\\" ok"}'
    assert extract_json_from_response(content) == '{"a": "say \\"}\\" ok"}'


def test_a_quote_before_the_json_does_not_shift_string_tracking():
    content = 'He said "use {"a": 1}'
    assert extract_json_from_response(content) == '{"a": 1}'


def test_nested_object_is_extracted_whole():
    content = 'result {"a": {"b": 1}, "c": 2}'
    assert extract_json_from_response(content) == '{"a": {"b": 1}, "c": 2}'


def test_invalid_balanced_candidate_is_skipped_for_a_later_valid_one():
    assert extract_json_from_response('see {x} and {"a": 1}') == '{"a": 1}'


def test_invalid_candidate_directly_wrapping_a_valid_one():
    assert extract_json_from_response('{{"a": 1}}') == '{"a": 1}'


def test_unclosed_opener_is_skipped_for_the_next_one():
    assert extract_json_from_response('{{"a": 1}') == '{"a": 1}'


def test_unclosed_opener_further_back_is_skipped():
    assert extract_json_from_response('x { unclosed {"a": 1}') == '{"a": 1}'


def test_only_invalid_balanced_candidate_is_returned_as_is():
    assert extract_json_from_response('only {not json} here') == '{not json}'


def test_a_bracketed_aside_before_an_object_does_not_hide_the_object():
    # Found by the Hypothesis property in tests/common/test_extract_json_properties.py: the first opener
    # decided the bracket kind, so after "[Note]" failed to parse the inner ["ok"] array was returned.
    content = '[Note] {"verdict": "pass", "reasons": ["ok"]}'
    result = extract_json_from_response(content)
    assert result == '{"verdict": "pass", "reasons": ["ok"]}'
