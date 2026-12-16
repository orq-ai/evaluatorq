"""is_errored_result decides which simulation results count as errored on every surface.

A wrong answer here is silent: an errored conversation scored as a clean one inflates the pass rate in
the saved report, the console summary and the dashboard alike.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from evaluatorq.simulation.contracts import TerminatedBy
from evaluatorq.simulation.metrics import is_errored_result


@pytest.mark.parametrize(
    'result',
    [
        {'metadata': {'error': 'target timed out'}, 'terminated_by': 'judge'},
        {'metadata': {'criteria_errors': ['judge call failed']}, 'terminated_by': 'judge'},
        {'metadata': {}, 'terminated_by': 'error'},
        {'terminated_by': 'error'},
    ],
    ids=['error-key', 'criteria-errors', 'terminated-by-error', 'no-metadata'],
)
def test_saved_dict_with_any_error_signal_is_errored(result: dict[str, object]) -> None:
    assert is_errored_result(result=result) is True


@pytest.mark.parametrize(
    'result',
    [
        {'metadata': {}, 'terminated_by': 'judge'},
        {'metadata': {'error': None, 'criteria_errors': []}, 'terminated_by': 'max_turns'},
        {'metadata': {'error': ''}, 'terminated_by': 'timeout'},
        {'metadata': {'criteria_errors': 'not a list'}, 'terminated_by': 'judge'},
        {'metadata': 'not a mapping', 'terminated_by': 'judge'},
        {},
    ],
    ids=['clean', 'empty-error-fields', 'blank-error', 'criteria-errors-not-list', 'metadata-not-mapping', 'empty'],
)
def test_saved_dict_without_error_signal_is_not_errored(result: dict[str, object]) -> None:
    assert is_errored_result(result=result) is False


def test_typed_result_reads_attributes_and_enum_value() -> None:
    errored = SimpleNamespace(metadata={}, terminated_by=TerminatedBy.error)
    clean = SimpleNamespace(metadata={}, terminated_by=TerminatedBy.judge)

    assert is_errored_result(result=errored) is True
    assert is_errored_result(result=clean) is False


def test_typed_result_reads_metadata_errors() -> None:
    with_error = SimpleNamespace(metadata={'error': 'boom'}, terminated_by=TerminatedBy.max_turns)
    with_criteria_errors = SimpleNamespace(metadata={'criteria_errors': ['x']}, terminated_by=TerminatedBy.judge)

    assert is_errored_result(result=with_error) is True
    assert is_errored_result(result=with_criteria_errors) is True


def test_object_without_fields_is_not_errored() -> None:
    assert is_errored_result(result=object()) is False
