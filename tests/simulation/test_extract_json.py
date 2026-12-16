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


def test_a_bracketed_aside_before_an_object_does_not_hide_the_object():
    # Found by the Hypothesis property in tests/common/test_extract_json_properties.py: the first opener
    # decided the bracket kind, so after "[Note]" failed to parse the inner ["ok"] array was returned.
    content = '[Note] {"verdict": "pass", "reasons": ["ok"]}'
    result = extract_json_from_response(content)
    assert result == '{"verdict": "pass", "reasons": ["ok"]}'
