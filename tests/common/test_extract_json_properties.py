"""Property tests for `extract_json_from_response`: a JSON document an LLM wraps in prose comes back intact."""

from __future__ import annotations

import json

from hypothesis import given
from hypothesis import strategies as st

from evaluatorq.common.extract_json import extract_json_from_response

_scalars = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text()
_json_values = st.recursive(
    _scalars,
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=8), children, max_size=4),
    max_leaves=12,
)
# Only containers are extracted from prose; a bare scalar in a sentence is not a JSON document.
_json_documents = st.lists(_json_values, max_size=4) | st.dictionaries(st.text(max_size=8), _json_values, max_size=4)

# Prose the way models write it around an answer: words, punctuation, line breaks and bracketed asides such as
# "[Note]". No braces or backticks, and every word is capitalised (so never `true`, `false` or `null`), so the prose
# itself never parses as JSON.
_word = st.builds(
    lambda head, tail: head + tail,
    st.sampled_from('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
    st.text(alphabet='abcdefghijklmnopqrstuvwxyz', max_size=7),
)
_prose_token = _word | _word.map(lambda word: f'[{word}]') | st.sampled_from([' ', '\n', '.', ',', ':', '!', '"', "'"])
_prose = st.lists(_prose_token, max_size=12).map(''.join)


@given(document=_json_documents, before=_prose, after=_prose, indent=st.sampled_from([None, 2]))
def test_a_fenced_json_block_round_trips_whatever_prose_surrounds_it(document, before, after, indent):
    text = f'{before}\n```json\n{json.dumps(document, indent=indent)}\n```\n{after}'

    assert json.loads(extract_json_from_response(text)) == document


@given(document=_json_documents, before=_prose, after=_prose, indent=st.sampled_from([None, 2]))
def test_an_unfenced_json_document_round_trips_whatever_prose_surrounds_it(document, before, after, indent):
    text = f'{before} {json.dumps(document, indent=indent)} {after}'

    assert json.loads(extract_json_from_response(text)) == document


@given(content=st.text())
def test_any_text_yields_a_string_without_raising(content):
    assert isinstance(extract_json_from_response(content), str)
