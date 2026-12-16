"""Property test for `resolve_save_mode`: every input resolves to the mode it names or is refused with a ValueError."""

from __future__ import annotations

import warnings

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evaluatorq.common.save_mode import resolve_save_mode
from evaluatorq.contracts import SaveMode

_values = [mode.value for mode in SaveMode]
_saves = st.one_of(
    st.sampled_from(list(SaveMode)),
    st.sampled_from(_values),
    st.booleans(),
    st.sampled_from([value.upper() for value in _values] + [f' {value}' for value in _values]),
    st.text(max_size=10),
)


def _expected(save, *, allow_detail):
    """The mode `save` names, or None when it must be refused."""
    if isinstance(save, bool):
        return SaveMode.FINAL if save else SaveMode.NONE
    if save not in _values:
        return None
    mode = SaveMode(save)
    return None if mode == SaveMode.DETAIL and not allow_detail else mode


@given(save=_saves, allow_detail=st.booleans())
def test_save_resolves_to_the_mode_it_names_or_raises_value_error(save, allow_detail):
    expected = _expected(save, allow_detail=allow_detail)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if expected is None:
            with pytest.raises(ValueError):
                resolve_save_mode(save=save, allow_detail=allow_detail)
            return
        resolved = resolve_save_mode(save=save, allow_detail=allow_detail)

    assert resolved is expected
    # Only the deprecated bool spelling warns.
    assert [w.category for w in caught] == ([DeprecationWarning] if isinstance(save, bool) else [])
