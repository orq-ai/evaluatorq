"""`edge_case_percentage` is bounded to 0..1 at the SDK, not only on the CLI."""
# ruff: noqa: S101

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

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
