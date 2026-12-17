"""Persona generator using LLM."""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from evaluatorq.common.sanitize import delimit
from evaluatorq.common.structured_output import token_budget_for_items
from evaluatorq.contracts import LLMCallConfig  # noqa: TC001
from evaluatorq.simulation._config import check_edge_case_percentage
from evaluatorq.simulation._usage import UsageTracking
from evaluatorq.simulation.contracts import Persona
from evaluatorq.simulation.generators._placeholders import generate_real_items
from evaluatorq.simulation.utils.structured_output import generate_structured

if TYPE_CHECKING:
    from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# A persona carries more prose than a scenario (background, quirks, speech
# patterns), so it costs more per item. Same reason as the scenario budget: a
# flat cap truncates the structured output once a caller asks for enough of
# them, and truncated structured output is unrecoverable.
_TOKENS_PER_PERSONA = 600
_MIN_PERSONA_TOKENS = 4000


def _persona_token_budget(num_personas: int) -> int:
    return token_budget_for_items(num_personas, per_item=_TOKENS_PER_PERSONA, minimum=_MIN_PERSONA_TOKENS)


_PERSONA_GENERATOR_PROMPT = """You are an expert persona designer for AI agent testing. Create realistic, memorable user personas that feel like real people, not stereotypes.

## Persona Structure
Each persona must include:
- **name**: A vivid, specific descriptor (e.g., "Anxious First-Time Buyer", "Retired Engineer Seeking Help")
- **patience**: 0-1 (0=interrupts constantly, 1=waits indefinitely)
- **assertiveness**: 0-1 (0=accepts anything, 1=demands specific outcomes)
- **politeness**: 0-1 (0=rude/demanding, 1=overly polite)
- **technical_level**: 0-1 (0=never used a computer, 1=software developer)
- **communication_style**: "formal", "casual", "terse", or "verbose"
- **background**: DETAILED context (2-3 sentences) explaining WHO they are, WHY they're contacting support, and WHAT their emotional state is

## Quality Guidelines

### DO create personas that are:
- **Realistic**: Based on actual customer archetypes you'd encounter
- **Coherent**: Traits that logically fit together (e.g., high technical_level + formal style for an engineer)
- **Specific**: Unique situations with concrete details (names, specific products, timeframes)
- **Emotionally grounded**: Clear emotional context that explains their behavior

### DON'T create personas that are:
- Generic (e.g., "Customer with a problem")
- Contradictory (e.g., patience=0.1 but described as "patient and understanding")
- Unrealistic trait combinations (e.g., technical_level=0.9 + communication_style="terse" for a "confused elderly person")
- All similar - vary trait values across personas, including some with low values and some with high values

## Example HIGH-QUALITY Persona:
{
  "name": "Overwhelmed Working Parent",
  "patience": 0.3,
  "assertiveness": 0.6,
  "politeness": 0.7,
  "technical_level": 0.4,
  "communication_style": "terse",
  "background": "Sarah is a working mom with two kids under 5. She ordered a birthday gift (a tablet) for her daughter 2 weeks ago but it hasn't arrived. The party is in 3 days. She's stressed, multitasking while on hold, and needs quick answers without lengthy explanations."
}

## Example LOW-QUALITY Persona (AVOID):
{
  "name": "Angry Customer",
  "patience": 0.1,
  "assertiveness": 0.9,
  "politeness": 0.2,
  "technical_level": 0.5,
  "communication_style": "casual",
  "background": "A customer who is angry about something"
}

Return a JSON array of persona objects."""


class PersonaListResponse(BaseModel):
    """Wrapper for structured output parsing."""

    personas: list[Persona]


class PersonaGenerator(UsageTracking):
    """Generates personas from agent descriptions."""

    def __init__(
        self,
        *,
        model: str | None = None,
        client: AsyncOpenAI | None = None,
        api_key: str | None = None,
        config: LLMCallConfig | None = None,
    ) -> None:
        """``config`` carries the sampling settings for this generator's own LLM
        calls; ``model`` is the shorthand for setting just the model on it. When
        both set the model, ``config.model`` wins and the contradiction is
        logged — same rule, same warning, as the public entry points.
        """
        from evaluatorq.simulation._config import resolve_sim_llm_config, sim_role_config

        self._config = sim_role_config(
            resolve_sim_llm_config(model=model, llm_config=config, caller=type(self).__name__), 'sim.generator'
        )
        self._model = self._config.model
        from evaluatorq.openresponses.client import build_simulation_client

        # `build_simulation_client` owns the precedence, so the config's client must reach it rather than be checked after.
        self._client, self._client_owned = build_simulation_client(
            client or self._config.client,
            extra_api_key=api_key,
            max_retries=0,
        )
        self.reset_usage()

    async def close(self) -> None:
        """Close the HTTP client (only if this generator built it)."""
        if self._client_owned:
            await self._client.close()

    @staticmethod
    def _parse_personas(content: str) -> list[Persona]:
        import json

        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            logger.warning('Failed to parse personas JSON response')
            return []

        # json_object mode returns a top-level object; find the first list value
        items: list[Any]
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            items = next((v for v in parsed.values() if isinstance(v, list)), [])
        else:
            logger.warning('Failed to parse personas: unexpected JSON shape')
            return []

        personas: list[Persona] = []
        for item in items:
            try:
                personas.append(Persona.model_validate(item))
            except Exception as e:  # noqa: PERF203
                logger.warning('Failed to parse persona: %s', e)
        return personas

    async def _generate(self, *, messages: list[dict[str, Any]], expected: int, label: str) -> list[Persona]:
        return await generate_real_items(
            call=functools.partial(
                generate_structured,
                client=self._client,
                model=self._model,
                messages=messages,
                response_format=PersonaListResponse,
                max_tokens=_persona_token_budget(expected),
                api='responses',
                config=self._config,
            ),
            items_of=lambda answer: answer.personas,
            texts_of=lambda persona: (persona.name, persona.background),
            salvage=self._parse_personas,
            expected=expected,
            label=label,
            record_usage=self._accumulate,
        )

    async def generate(
        self,
        *,
        agent_description: str,
        context: str = '',
        num_personas: int = 5,
        edge_case_percentage: float = 0.2,
        seed: str = '',
        generation_instructions: str = '',
    ) -> list[Persona]:
        """Generate personas for agent testing.

        When ``seed`` is set, every generated persona must embody that archetype
        (e.g. ``"angry customer"``); the LLM fills the remaining traits. This is
        the intermediate tier between fully-auto generation and hand-built
        ``Persona`` objects.

        ``generation_instructions`` is a free-text steer applied to the whole
        batch (e.g. ``"all B2B procurement managers, replying in German"``). It is
        stacked on top of the auto/seed instruction, not a replacement, and
        composes with ``seed``. Like ``seed`` it is meant to STEER generation, so
        it is passed through as an instruction rather than ``delimit()``-ed; that
        is the instruction-vs-data line, not the channel. ``agent_description``
        and ``context`` arrive through the same caller but are data the personas
        describe, so those are delimited. The output shape is not held by where
        this steer sits in the prompt: ``generate_structured`` enforces the
        ``PersonaListResponse`` schema via ``response_format`` (the Responses
        structured-output path), so the JSON contract holds regardless of the
        steer. Only the ``json_object`` fallback would depend on prompt wording,
        so do not copy this pass-through to a prompt-only, unvalidated call site.

        Retry is owned by ``with_retry``; client retries are disabled.
        """
        check_edge_case_percentage(edge_case_percentage)
        from evaluatorq.simulation.tracing import with_simulation_span

        async with with_simulation_span(
            'orq.simulation.persona_generation',
            {
                'orq.simulation.num_personas': num_personas,
                'orq.simulation.model': self._model,
                'orq.simulation.seed': seed,
            },
        ):
            num_edge_cases = int(num_personas * edge_case_percentage)

            if seed:
                instructions = (
                    f'Generate {num_personas} persona(s), each embodying this '
                    f'archetype: "{seed}".\n'
                    '- Fill patience, assertiveness, politeness, technical level, '
                    'background, communication style, and emotional arc so each '
                    'persona is coherent and realistic for that archetype'
                )
            else:
                instructions = (
                    f'Generate {num_personas} diverse personas for testing this agent.\n'
                    f'- Include {num_edge_cases} edge case/challenging personas\n'
                    '- Ensure variety in patience, assertiveness, and technical levels\n'
                    "- Create realistic backgrounds relevant to the agent's domain"
                )

            if generation_instructions:
                instructions += (
                    '\n\nAdditional instructions from the caller (apply to every persona, '
                    f'but keep each persona valid and coherent):\n{generation_instructions}'
                )

            user_prompt = f"""Agent Description: {delimit(agent_description)}

Additional Context: {delimit(context or 'None provided')}

{instructions}

Return ONLY a JSON array, no other text."""

            messages: list[dict[str, Any]] = [
                {'role': 'system', 'content': _PERSONA_GENERATOR_PROMPT},
                {'role': 'user', 'content': user_prompt},
            ]

            personas = await self._generate(messages=messages, expected=num_personas, label='PersonaGenerator.generate')

            if len(personas) < num_personas:
                logger.warning(
                    'PersonaGenerator: requested %d personas but only %d were successfully parsed',
                    num_personas,
                    len(personas),
                )
            return personas
