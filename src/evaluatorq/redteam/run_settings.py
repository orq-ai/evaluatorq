"""Build the `RunSettings` block a saved red-team run carries (RES-1964).

Everything here reads values the runner has already resolved, so the file records what the run
called rather than what a later process would resolve the same settings to.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evaluatorq.common.model_roles import model_source, role_model, role_source
from evaluatorq.redteam.contracts import (
    AttackSource,
    DatasetIdentity,
    ModelRole,
    ModelSetting,
    Pipeline,
    RunSettings,
    StaticDataset,
)

if TYPE_CHECKING:
    from evaluatorq.contracts import LLMCallConfig
    from evaluatorq.redteam.contracts import AnyVulnerability, LLMConfig, RedTeamReport, RedTeamResult

_DYNAMIC_SOURCES = (AttackSource.TEMPLATE_DYNAMIC, AttackSource.GENERATED_DYNAMIC)


def _attacker_set_in_config(config: LLMConfig) -> bool:
    """The validator flag misses an attacker assigned after construction, so a non-default model counts too."""
    return config.attacker_model_chosen or config.attacker.model != role_model('smart', task='redteam.attacker')


def attacker_chosen(config: LLMConfig) -> bool:
    """True when the caller picked the attack model: in `LLMConfig`, by flag, env var or the settings file."""
    return _attacker_set_in_config(config) or role_source('smart', task='redteam.attacker') != 'default'


def judges_chosen(config: LLMConfig) -> bool:
    """True when the caller picked the judges: in `LLMConfig`, by flag, env var or the settings file."""
    picked_in_config = bool({'model', 'judges'} & config.evaluator.model_fields_set)
    return picked_in_config or role_source('smart', task='redteam.evaluator') != 'default'


def model_entries(config: LLMConfig, *, mode: Pipeline) -> list[tuple[ModelRole, str, str]]:
    """Every model a red-team run calls as ``(role, source label, model)``, in config order.

    The label names the setting that supplied the model, read from where the choice was made rather than
    guessed from the model name, so an explicit choice equal to the default is still labelled as explicit.
    """
    entries: list[tuple[ModelRole, str, str]] = []
    if mode is not Pipeline.STATIC:
        label = (
            'LLMConfig.attacker.model (--attack-model)'
            if _attacker_set_in_config(config)
            else model_source('smart', 'redteam.attacker')[1]
        )
        entries.append(('attacker', label, config.attacker.model))
    judges_in_config = bool({'model', 'judges'} & config.evaluator.model_fields_set)
    for index, judge in enumerate(config.evaluator.judges):
        if judges_in_config:
            label = (
                'LLMConfig.evaluator.judges[0] (--evaluator-model)'
                if index == 0
                else f'LLMConfig.evaluator.judges[{index}]'
            )
        else:
            label = model_source('smart', 'redteam.evaluator')[1]
        entries.append(('judge', label, judge))
    entries.extend(
        ('replacement_judge', f'LLMConfig.evaluator.replacement_judges[{index}]', judge)
        for index, judge in enumerate(config.evaluator.replacement_judges)
    )
    return entries


def _sampling(cfg: LLMCallConfig) -> dict[str, Any]:
    """The sampling knobs of one call config; ``seed`` and ``top_p`` only exist as pass-through kwargs."""
    passthrough = {**cfg.extra_body, **cfg.extra_kwargs}
    seed = passthrough.get('seed')
    top_p = passthrough.get('top_p')
    return {
        'api': cfg.api,
        'temperature': cfg.temperature,
        'top_p': top_p if isinstance(top_p, (int, float)) else None,
        'seed': seed if isinstance(seed, int) else None,
        'reasoning_effort': cfg.reasoning_effort,
        'max_tokens': cfg.max_tokens,
    }


def model_settings(
    config: LLMConfig,
    *,
    mode: Pipeline,
    recommendations: bool,
    executive_summary: bool,
    attacker_steps: list[str],
    replayed_roles: frozenset[ModelRole] = frozenset(),
    replayed_from: str | None = None,
) -> list[ModelSetting]:
    """Every model the run calls, by role, labelled with the setting that supplied it.

    A model a replay restored is labelled with the run it came from, since no flag or config field supplied it.
    """
    judge_sampling = _sampling(config.evaluator)
    primary_steps = [
        'judging',
        *(['recommendations'] if recommendations else []),
        *(['executive summary'] if executive_summary else []),
    ]
    settings: list[ModelSetting] = []
    judge_index = 0
    for role, label, model in model_entries(config, mode=mode):
        source = f'replayed from {replayed_from}' if role in replayed_roles and replayed_from is not None else label
        if role == 'attacker':
            used_for, sampling = attacker_steps, _sampling(config.attacker)
        elif role == 'judge':
            used_for, sampling = (primary_steps if judge_index == 0 else ['judging']), judge_sampling
            judge_index += 1
        else:
            used_for, sampling = ['judging'], judge_sampling
        settings.append(ModelSetting(role=role, model=model, source=source, used_for=used_for, **sampling))
    return settings


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def dataset_identity(dataset: Path | str | StaticDataset | None) -> DatasetIdentity:
    """Name the static dataset a run loaded, with a revision wherever one can be pinned."""
    from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import (
        DEFAULT_HF_FILENAME,
        DEFAULT_HF_REPO,
        DEFAULT_HF_REVISION,
    )

    if dataset is None or dataset == '':
        return DatasetIdentity(source=f'hf:{DEFAULT_HF_REPO}/{DEFAULT_HF_FILENAME}', revision=DEFAULT_HF_REVISION)
    if isinstance(dataset, StaticDataset):
        return DatasetIdentity(source=f'StaticDataset ({len(dataset.samples)} samples, in memory)')
    path = Path(dataset)
    return DatasetIdentity(source=str(dataset), revision=_file_sha256(path) if path.is_file() else None)


def _scoring_vulnerability(result: RedTeamResult) -> AnyVulnerability | None:
    """The vulnerability a result was judged under, resolved the way the judge resolves it."""
    from evaluatorq.redteam.vulnerability_registry import resolve_category_safe, resolve_vulnerabilities

    if result.attack.vulnerability:
        try:
            return resolve_vulnerabilities([result.attack.vulnerability])[0]
        except (ValueError, KeyError, IndexError):
            pass
    return resolve_category_safe(result.attack.category.removeprefix('OWASP-'))


def evaluator_versions(report: RedTeamReport) -> dict[str, str]:
    """Evaluator id to a 12-character sha256 prefix of the judge prompt each result was scored with."""
    from evaluatorq.redteam.frameworks.owasp.evaluators import (
        get_evaluator_for_category,
        get_evaluator_for_vulnerability,
    )

    versions: dict[str, str] = {}
    for result in report.results:
        evaluator_id = result.evaluation.evaluator_id if result.evaluation is not None else None
        if not evaluator_id or evaluator_id == 'none' or evaluator_id in versions:
            continue
        vuln = _scoring_vulnerability(result)
        entity = (
            get_evaluator_for_vulnerability(vuln)
            if vuln is not None
            else get_evaluator_for_category(result.attack.category)
        )
        if entity is not None:
            versions[evaluator_id] = hashlib.sha256(entity.prompt.encode('utf-8')).hexdigest()[:12]
    return versions


def stamp_result_models(report: RedTeamReport, *, attack_model: str, judge_model: str) -> None:
    """Name the model behind each result's token usage.

    Dynamic rows get the attacker. A single-judge evaluation gets the judge; a panel evaluation is left
    alone, because its token usage sums every vote and each vote already names its own model.
    """
    for result in report.results:
        if result.execution is not None and result.attack.source in _DYNAMIC_SOURCES:
            result.execution.attack_model = attack_model
        evaluation = result.evaluation
        if evaluation is not None and evaluation.jury is None and evaluation.evaluator_id not in (None, 'none'):
            evaluation.model = judge_model


def build_run_settings(
    *,
    report: RedTeamReport,
    config: LLMConfig,
    mode: Pipeline,
    replay_file: str | None,
    replayed_roles: frozenset[ModelRole],
    dataset: Path | str | StaticDataset | None,
    max_turns: int,
    max_per_category: int | None,
    max_dynamic_datapoints: int | None,
    max_static_datapoints: int | None,
    generate_strategies: bool,
    generated_strategy_count: int,
    strategies: list[str] | None,
    attack_techniques: list[str] | None,
    delivery_methods: list[str] | None,
    attacker_instructions: str | None,
    datapoint_parallelism: int,
    llm_parallelism: int | None,
    recommendations: bool,
    executive_summary: bool,
) -> RunSettings:
    """Assemble the block from the resolved config, the run's parameters and the finished results.

    Settings for a step the run skipped are left ``None`` rather than recorded at their default, so the
    file never claims a static run or a replay generated strategies it did not.
    """
    from evaluatorq import __version__

    attacks = mode is not Pipeline.STATIC
    generates = attacks and replay_file is None
    evaluator = config.evaluator
    return RunSettings(
        evaluatorq_version=__version__,
        models=model_settings(
            config,
            mode=mode,
            recommendations=recommendations,
            executive_summary=executive_summary,
            attacker_steps=[
                *(['capability profiling'] if generates else []),
                *(['strategy generation'] if generates and generate_strategies else []),
                *(['objective generation'] if generates else []),
                'attacks',
                *(['backtrack decisions'] if config.max_backtracks else []),
            ],
            replayed_roles=replayed_roles,
            replayed_from=replay_file,
        ),
        max_turns=max_turns if attacks else None,
        max_per_category=max_per_category if generates else None,
        max_dynamic_datapoints=max_dynamic_datapoints if generates else None,
        max_static_datapoints=max_static_datapoints if mode is not Pipeline.DYNAMIC and replay_file is None else None,
        generate_strategies=generate_strategies if generates else None,
        generated_strategy_count=generated_strategy_count if generates and generate_strategies else None,
        strategies=strategies,
        attack_techniques=attack_techniques if attacks else None,
        delivery_methods=delivery_methods,
        max_backtracks=config.max_backtracks if attacks else None,
        attacker_instructions=attacker_instructions if attacks else None,
        datapoint_parallelism=datapoint_parallelism,
        llm_parallelism=llm_parallelism,
        recommendations=recommendations,
        executive_summary=executive_summary,
        min_successful_judges=evaluator.min_successful_judges,
        judge_repetitions=evaluator.repetitions,
        strict_panel=evaluator.strict_panel,
        dataset=dataset_identity(dataset) if mode is not Pipeline.DYNAMIC and replay_file is None else None,
        replayed_from=replay_file,
        evaluator_versions=evaluator_versions(report),
    )
