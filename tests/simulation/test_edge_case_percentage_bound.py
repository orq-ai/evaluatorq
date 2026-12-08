"""`edge_case_percentage` is bounded to 0..1 at the SDK, not only on the CLI."""
# ruff: noqa: S101

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from evaluatorq import SaveMode
from evaluatorq.simulation import api


@pytest.mark.parametrize("value", [1.5, -0.1])
@pytest.mark.asyncio
async def test_generate_rejects_out_of_range_edge_case_percentage_before_any_llm_call(value: float) -> None:
    with (
        patch("evaluatorq.simulation.api.require_sim_models_served"),
        patch("evaluatorq.simulation.generators.PersonaGenerator.generate", new_callable=AsyncMock) as persona_gen,
        patch("evaluatorq.simulation.generators.ScenarioGenerator.generate", new_callable=AsyncMock) as scenario_gen,
        pytest.raises(ValueError, match="edge_case_percentage must be between 0 and 1"),
    ):
        await api.generate(agent_description="A helpful bot", edge_case_percentage=value)

    persona_gen.assert_not_called()
    scenario_gen.assert_not_called()


@pytest.mark.asyncio
async def test_generate_and_simulate_rejects_out_of_range_value_before_saving_anything(tmp_path: Path) -> None:
    report = tmp_path / "run.json"
    with (
        patch("evaluatorq.simulation.api.require_sim_models_served") as served,
        patch("evaluatorq.openresponses.client.build_simulation_client") as build_client,
        patch("evaluatorq.simulation.utils.run_store.get_sim_runs_dir", return_value=tmp_path / "runs"),
        pytest.raises(ValueError, match="edge_case_percentage must be between 0 and 1"),
    ):
        await api.generate_and_simulate(
            target=object(),  # ty: ignore[invalid-argument-type]
            agent_description="A helpful bot",
            edge_case_percentage=1.5,
            save=SaveMode.FINAL,
            report_path=report,
        )

    assert list(tmp_path.iterdir()) == []
    served.assert_not_called()
    build_client.assert_not_called()


def _generator_method(name: str) -> object:
    from evaluatorq.simulation.generators.datapoint_generator import DatapointGenerator
    from evaluatorq.simulation.generators.persona_generator import PersonaGenerator
    from evaluatorq.simulation.generators.scenario_generator import ScenarioGenerator

    cls_name, method = name.split(".")
    cls = {"PersonaGenerator": PersonaGenerator, "ScenarioGenerator": ScenarioGenerator, "DatapointGenerator": DatapointGenerator}[
        cls_name
    ]
    # `__new__` skips the constructor, so the instance holds no client: reaching any LLM call
    # would raise AttributeError, not the ValueError asserted below.
    return getattr(cls.__new__(cls), method)


@pytest.mark.parametrize("value", [1.5, -0.1])
@pytest.mark.parametrize(
    "name",
    [
        "PersonaGenerator.generate",
        "PersonaGenerator.generate_with_coverage",
        "ScenarioGenerator.generate",
        "ScenarioGenerator.generate_with_coverage",
        "DatapointGenerator.generate_from_description",
    ],
)
@pytest.mark.asyncio
async def test_generators_reject_out_of_range_edge_case_percentage(name: str, value: float) -> None:
    method = _generator_method(name)
    with pytest.raises(ValueError, match="edge_case_percentage must be between 0 and 1"):
        await method(agent_description="A helpful bot", edge_case_percentage=value)  # ty: ignore[call-non-callable]


@pytest.mark.asyncio
async def test_generate_and_simulate_rejects_bad_repetitions_before_the_model_availability_check() -> None:
    with (
        patch("evaluatorq.simulation.api.require_sim_models_served") as served,
        patch("evaluatorq.openresponses.client.build_simulation_client") as build_client,
        pytest.raises(ValueError, match="repetitions must be an integer of at least 1"),
    ):
        await api.generate_and_simulate(
            target=object(),  # ty: ignore[invalid-argument-type]
            agent_description="A helpful bot",
            repetitions=0,
            save=SaveMode.NONE,
        )

    served.assert_not_called()
    build_client.assert_not_called()
