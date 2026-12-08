"""SimulationDatapoint generator for creating test datasets.

Combines personas and scenarios into complete datapoints with first messages.
"""

from __future__ import annotations

import asyncio
import logging
from itertools import starmap
from typing import TYPE_CHECKING, Any

from evaluatorq.common.llm_limit import active_llm_parallelism
from evaluatorq.contracts import LLMCallConfig  # noqa: TC001
from evaluatorq.simulation._config import check_edge_case_percentage
from evaluatorq.simulation.generators.first_message_generator import (
    FirstMessageGenerator,
    is_recoverable_first_message_failure,
)
from evaluatorq.simulation.generators.persona_generator import PersonaGenerator
from evaluatorq.simulation.generators.scenario_generator import ScenarioGenerator
from evaluatorq.simulation.quality.message_perturbation import apply_random_perturbation
from evaluatorq.simulation.utils.prompt_builders import generate_datapoint

if TYPE_CHECKING:
    from evaluatorq.simulation.contracts import (
        Persona,
        Scenario,
        SimulationDatapoint,
    )

logger = logging.getLogger(__name__)


class DatapointGenerator:
    """Generates complete datapoints for simulation.

    Orchestrates persona, scenario, and first message generation
    to produce ready-to-use test datapoints. An explicit Orq key routes generation
    through Orq unless ``config.client`` supplies a client, which takes precedence.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        config: LLMCallConfig | None = None,
        orq_api_key: str | None = None,
    ) -> None:
        from evaluatorq.simulation._config import resolve_sim_llm_config, sim_role_config

        self._config = sim_role_config(
            resolve_sim_llm_config(model=model, llm_config=config, caller=type(self).__name__), 'sim.generator'
        )
        self._model = self._config.model

        from evaluatorq.openresponses.client import build_simulation_client

        self._shared_client, self._client_owned = build_simulation_client(
            self._config.client, extra_api_key=orq_api_key, max_retries=0
        )
        self._persona_generator = PersonaGenerator(client=self._shared_client, config=self._config)
        self._scenario_generator = ScenarioGenerator(client=self._shared_client, config=self._config)
        self._first_message_generator = FirstMessageGenerator(client=self._shared_client, config=self._config)

    async def close(self) -> None:
        """Close the shared HTTP client (only if this generator owns it)."""
        if self._client_owned:
            await self._shared_client.close()

    async def generate_from_description(
        self,
        *,
        agent_description: str,
        context: str = '',
        num_personas: int = 3,
        num_scenarios: int = 5,
        edge_case_percentage: float = 0.2,
        perturbation_rate: float = 0.0,
        include_boundary: bool = False,
        num_boundary: int = 5,
        include_security: bool = False,
        num_security: int = 5,
        security_seed_examples: list[dict[str, Any]] | None = None,
        security_categories: list[str] | None = None,
    ) -> list[SimulationDatapoint]:
        """Generate datapoints from agent description.

        Creates personas and scenarios, then combines them into datapoints.
        Returns the cartesian product of the personas and scenarios actually
        generated; their counts may differ from the requested counts.
        """
        check_edge_case_percentage(edge_case_percentage)
        logger.info('Generating %d personas and %d scenarios...', num_personas, num_scenarios)

        # Build tasks for parallel generation
        tasks: dict[str, Any] = {
            'personas': self._persona_generator.generate(
                agent_description=agent_description,
                context=context,
                num_personas=num_personas,
                edge_case_percentage=edge_case_percentage,
            ),
            'scenarios': self._scenario_generator.generate(
                agent_description=agent_description,
                context=context,
                num_scenarios=num_scenarios,
                edge_case_percentage=edge_case_percentage,
            ),
        }

        if include_boundary:
            logger.info('Including %d boundary scenarios', num_boundary)
            tasks['boundary'] = self._scenario_generator.generate_boundary_scenarios(
                agent_description=agent_description,
                num_scenarios=num_boundary,
            )

        if include_security:
            logger.info('Including %d security scenarios', num_security)
            tasks['security'] = self._scenario_generator.generate_security_scenarios(
                agent_description=agent_description,
                seed_examples=security_seed_examples,
                categories=security_categories,
                num_scenarios=num_security,
            )

        task_keys = list(tasks.keys())
        raw_results = await asyncio.gather(*tasks.values())
        results = dict(zip(task_keys, raw_results, strict=False))

        personas: list[Persona] = results['personas']
        scenarios: list[Scenario] = results['scenarios']

        # Merge additional scenario types
        if 'boundary' in results:
            boundary: list[Scenario] = results['boundary']
            logger.info('Generated %d boundary scenarios', len(boundary))
            scenarios = [*scenarios, *boundary]
        if 'security' in results:
            security: list[Scenario] = results['security']
            logger.info('Generated %d security scenarios', len(security))
            scenarios = [*scenarios, *security]

        if not personas:
            raise RuntimeError(
                'Persona generation failed: no personas were produced. Check LLM connectivity and response parsing.'
            )

        if not scenarios:
            raise RuntimeError(
                'Scenario generation failed: no scenarios were produced. Check LLM connectivity and response parsing.'
            )

        # Generate datapoints from all combinations
        datapoints = await self.generate_from_combinations(personas, scenarios)

        # Apply message perturbations for robustness testing
        if perturbation_rate > 0.0:
            datapoints = self._apply_perturbations(datapoints, perturbation_rate)

        return datapoints

    async def generate_from_combinations(
        self,
        personas: list[Persona],
        scenarios: list[Scenario],
    ) -> list[SimulationDatapoint]:
        """Generate datapoints from persona-scenario combinations."""
        combinations = [(p, s) for p in personas for s in scenarios]

        logger.info(
            'Generating %d datapoints from %d personas x %d scenarios',
            len(combinations),
            len(personas),
            len(scenarios),
        )
        if not combinations:
            return []

        # A failed opening fails its datapoint only; a canned stand-in would be
        # simulated and judged as if it were real.
        limit = active_llm_parallelism()
        batch_size = len(combinations) if limit is None else limit * 2
        datapoints: list[SimulationDatapoint] = []
        for start in range(0, len(combinations), batch_size):
            batch = combinations[start : start + batch_size]
            outcomes = await asyncio.gather(
                *starmap(self._first_message_generator.generate, batch),
                return_exceptions=True,
            )
            for (persona, scenario), outcome in zip(batch, outcomes, strict=True):
                if isinstance(outcome, BaseException):
                    if not isinstance(outcome, Exception) or not is_recoverable_first_message_failure(outcome):
                        raise outcome
                    logger.warning(
                        'First-message generation failed for persona=%r scenario=%r (%s); dropping this datapoint',
                        persona.name,
                        scenario.name,
                        outcome,
                    )
                    continue
                datapoints.append(generate_datapoint(persona, scenario, outcome))

        if not datapoints:
            raise RuntimeError(
                f'First-message generation failed for all {len(combinations)} persona x scenario pairs; '
                'the warnings above name each one.'
            )
        if len(datapoints) < len(combinations):
            logger.warning(
                'Generated %d of %d datapoints; %d failed first-message generation and were dropped',
                len(datapoints),
                len(combinations),
                len(combinations) - len(datapoints),
            )
        else:
            logger.info('Generated %d datapoints', len(datapoints))
        return datapoints

    @staticmethod
    def _apply_perturbations(
        datapoints: list[SimulationDatapoint],
        perturbation_rate: float,
    ) -> list[SimulationDatapoint]:
        """Apply random input perturbations to first messages for robustness testing."""
        import random

        perturbed_count = 0
        result = []
        for dp in datapoints:
            if dp.first_message and random.random() < perturbation_rate:
                perturbed_msg, p_type = apply_random_perturbation(dp.first_message)
                perturbed_count += 1
                logger.debug('Applied %s perturbation to: %s', p_type, dp.scenario.name)
                result.append(dp.model_copy(update={'first_message': perturbed_msg}))
            else:
                result.append(dp)

        if perturbed_count > 0:
            logger.info(
                'Applied perturbations to %d/%d first messages',
                perturbed_count,
                len(datapoints),
            )

        return result
