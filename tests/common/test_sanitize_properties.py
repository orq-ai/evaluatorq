"""Property tests for `delimit`: untrusted text can never open or close the boundary it is wrapped in."""

from __future__ import annotations

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evaluatorq.common.sanitize import delimit

_tags = st.from_regex(r'[a-zA-Z][a-zA-Z0-9_-]{0,6}', fullmatch=True)


@st.composite
def _hostile_text(draw, tag):
    """Text built from the pieces of a breakout: angle brackets, slashes, whitespace and the tag in any case."""
    cased_tag = st.lists(st.booleans(), min_size=len(tag), max_size=len(tag)).map(
        lambda upper: ''.join(ch.upper() if up else ch.lower() for ch, up in zip(tag, upper, strict=True))
    )
    fragment = st.one_of(
        st.text(max_size=6),
        st.sampled_from(['<', '</', '>', '/', ' ', '\n', '\t', '&', '&lt;', '="x"', '-', '_']),
        cased_tag,
    )
    return ''.join(draw(st.lists(fragment, max_size=16)))


@given(data=st.data(), tag=_tags)
def test_delimited_text_cannot_open_or_close_its_own_boundary(data, tag):
    text = data.draw(_hostile_text(tag))

    wrapped = delimit(text, tag=tag)

    opening, closing = f'<{tag}>', f'</{tag}>'
    assert wrapped.startswith(opening) and wrapped.endswith(closing)
    inner = wrapped[len(opening) : -len(closing)]
    # No tag-shaped run survives inside: not `</tag>`, `< / TAG >`, `<tag attr>` nor an unterminated `<tag`.
    assert re.search(rf'<\s*/?\s*{re.escape(tag)}(?![a-zA-Z0-9_-])', inner, flags=re.IGNORECASE) is None


@given(text=st.text().filter(lambda text: '<' not in text and '&' not in text), tag=_tags)
def test_text_without_markup_passes_through_unchanged(text, tag):
    assert delimit(text, tag=tag) == f'<{tag}>{text}</{tag}>'


@given(tag=st.text().filter(lambda tag: re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_-]*', tag) is None))
def test_a_tag_that_is_not_a_plain_name_is_refused(tag):
    with pytest.raises(ValueError, match='Invalid tag name'):
        delimit('x', tag=tag)
