"""The drift report against hand-built gardens (RES-1346). No network."""

from datetime import datetime, timezone

import pytest

from evaluatorq.common.model_frontier import MIN_SEAT_INDEX, ScoredModel
from evaluatorq.jury_presets import MAX_SEAT_AGE_DAYS, PRESETS, all_router_ids, judge_family
from evaluatorq.preset_drift import DriftReport, Finding, PresetSnapshot, drift_report, earliest_listing, render_summary, snapshot_presets

UTC = timezone.utc
DAY_MS = 86_400_000
NOW = datetime(2026, 11, 12, tzinfo=UTC)


def _card(
    router_id: str,
    index: float = 40.0,
    input_price: float = 1.0,
    output_price: float = 4.0,
    region: str | None = None,
) -> ScoredModel:
    return ScoredModel(
        router_id=router_id,
        intelligence_index=index,
        input_price=input_price,
        output_price=output_price,
        headline_effort=None,
        region=region,
    )


def _garden() -> dict[str, ScoredModel]:
    return {router_id: _card(router_id) for router_id in all_router_ids()}


def _everything_listed(age_days: int = 10) -> dict[str, int | None]:
    stamp = int(NOW.timestamp() * 1000) - age_days * DAY_MS
    return {router_id: stamp for router_id in all_router_ids()}


def _retire(garden: dict[str, ScoredModel], listed: dict[str, int | None], router_id: str) -> None:
    """Retire a model the way the live catalogue does: no listing, and no card either."""
    garden.pop(router_id, None)
    listed.pop(router_id, None)


def _add(garden: dict[str, ScoredModel], listed: dict[str, int | None], card: ScoredModel) -> None:
    garden[card.router_id] = card
    listed[card.router_id] = int(NOW.timestamp() * 1000)


def _finding(report: DriftReport, kind: str, subject: str, preset: str | None = None) -> Finding:
    return next(
        f
        for f in report.findings
        if f.kind == kind and f.subject == subject and (preset is None or f.held_by == [preset])
    )


def _named(options: list[str]) -> set[str]:
    """The router ids an option list proposes, read off the 'with <id> (index' and 'take <id> (index' text."""
    return {part.split(' (index')[0].rsplit(' ', 1)[-1] for part in options}


def test_a_retired_judge_is_replaced_by_its_reserve_and_needs_no_person():
    preset = PRESETS['balanced-trio']
    seat, reserve = preset.judges[0], preset.reserve_judges[0]
    garden, listed = _garden(), _everything_listed()
    _retire(garden, listed, seat)
    _add(garden, listed, _card('zz-host/deepseek-v4.1-flash-1017'))

    report = drift_report(garden, listed, now=NOW)

    finding = _finding(report, 'not_served', seat)
    assert finding.held_by == ['balanced-trio']
    assert finding.auto_apply and not finding.needs_human
    assert finding.options[0].startswith(f'promote reserve {reserve}, and take ')
    # A retired seat has no card either, and that must not raise a second, human-only finding.
    assert not [f for f in report.findings if f.subject == seat and f.kind != 'not_served']
    assert not report.needs_human


def test_a_retired_seat_with_no_reserve_and_no_same_lineage_model_needs_a_human(monkeypatch):
    seat = PRESETS['eu-region'].judges[0]
    family = judge_family(seat)
    garden = {r: c for r, c in _garden().items() if judge_family(r) != family}
    listed = {r: stamp for r, stamp in _everything_listed().items() if judge_family(r) != family}
    monkeypatch.setattr(PRESETS['eu-region'], 'reserve_judges', ())

    report = drift_report(garden, listed, now=NOW)

    finding = _finding(report, 'not_served', seat)
    assert finding.needs_human and not finding.auto_apply
    assert report.needs_human


def test_a_seat_held_by_two_presets_gets_one_finding_each_with_options_that_fit():
    seat = 'wafer/GLM-5.3-Flash'
    assert seat in PRESETS['cheap-aggregate'].reserve_judges
    assert seat in PRESETS['open-weight-portable'].judges
    garden, listed = _garden(), _everything_listed()
    _retire(garden, listed, seat)
    _add(garden, listed, _card('zz-host/glm-5.3-flash', input_price=0.1, output_price=0.2))

    report = drift_report(garden, listed, now=NOW)

    as_reserve = _finding(report, 'not_served', seat, 'cheap-aggregate')
    as_judge = _finding(report, 'not_served', seat, 'open-weight-portable')
    assert not any(o.startswith('promote reserve') for o in as_reserve.options)
    assert as_reserve.options[0].startswith(f'replace {seat} with zz-host/glm-5.3-flash')
    assert as_judge.options


def test_a_retired_reserve_is_replaced_by_the_same_weights_on_another_host_first():
    preset = PRESETS['balanced-trio']
    reserve = preset.reserve_judges[0]
    garden, listed = _garden(), _everything_listed()
    _retire(garden, listed, reserve)
    # Named so that alphabetical order disagrees with index order: only the index may rank them.
    weaker_host, stronger_host = 'aa-host/deepseek-v4.1-flash-1017', 'zz-host/deepseek-v4.1-flash-1017'
    stronger_kin = 'deepseek/deepseek-v9'
    _add(garden, listed, _card(weaker_host, index=45.0))
    _add(garden, listed, _card(stronger_host, index=50.0))
    _add(garden, listed, _card(stronger_kin, index=60.0))

    report = drift_report(garden, listed, now=NOW)

    finding = _finding(report, 'not_served', reserve)
    assert finding.auto_apply
    ids = [next(iter(_named([o]))) for o in finding.options]
    # Hosts of the same weights first, strongest first; a stronger model of the lineage only after them.
    assert ids.index(stronger_host) < ids.index(weaker_host)
    assert stronger_kin not in ids[: ids.index(weaker_host)]


def test_replacements_are_seatable_and_within_the_seat_price_tier():
    preset = PRESETS['balanced-trio']
    reserve = preset.reserve_judges[0]
    garden, listed = _garden(), _everything_listed()
    _retire(garden, listed, reserve)
    fair = _card('zz-host/deepseek-v5', index=45.0)
    free = _card('free-host/deepseek-v9', index=80.0, input_price=0.0, output_price=0.0)
    floored = _card('weak-host/deepseek-v9-tiny', index=MIN_SEAT_INDEX - 1)
    premium = _card('deepseek/deepseek-v9-pro', index=90.0, input_price=30.0, output_price=120.0)
    for card in (fair, free, floored, premium):
        _add(garden, listed, card)

    report = drift_report(garden, listed, now=NOW)

    named = _named(_finding(report, 'not_served', reserve).options)
    assert fair.router_id in named
    assert not {free.router_id, floored.router_id, premium.router_id} & named


def test_an_eu_seat_is_only_offered_eu_replacements_even_with_no_card_left():
    preset = PRESETS['eu-region']
    seat = preset.judges[0]
    garden, listed = _garden(), _everything_listed()
    for judge in preset.judges:
        garden[judge] = _card(judge, region='europe')
    _retire(garden, listed, seat)
    eu = _card('aws/eu.anthropic.claude-haiku-9', region='europe')
    us = _card('anthropic/claude-haiku-9', index=60.0)
    _add(garden, listed, eu)
    _add(garden, listed, us)

    report = drift_report(garden, listed, now=NOW)

    named = _named(_finding(report, 'not_served', seat).options)
    assert eu.router_id in named
    assert us.router_id not in named


def test_an_under_floor_judge_is_unseated_by_promoting_its_reserve():
    preset = PRESETS['strong-jury']
    seat, reserve = preset.judges[0], preset.reserve_judges[0]
    garden, listed = _garden(), _everything_listed()
    garden[seat] = _card(seat, index=MIN_SEAT_INDEX - 1)
    _add(garden, listed, _card('zz-host/deepseek-v4.1-flash'))

    report = drift_report(garden, listed, now=NOW)

    finding = _finding(report, 'unseatable', seat)
    assert finding.auto_apply and not finding.needs_human
    # The promotion names the reserve's successor, so the preset never ends up without one.
    assert finding.options[0] == (
        f'promote reserve {reserve}, and take zz-host/deepseek-v4.1-flash (index 40.0, blend $1.300) as the new reserve'
    )


def test_a_reserve_is_not_promoted_when_nothing_can_take_its_place():
    preset = PRESETS['strong-jury']
    seat, reserve = preset.judges[0], preset.reserve_judges[0]
    garden = _garden()
    garden[seat] = _card(seat, index=MIN_SEAT_INDEX - 1)
    listed = {r: s for r, s in _everything_listed().items() if r == reserve or judge_family(r) != judge_family(reserve)}

    report = drift_report(garden, listed, now=NOW)

    assert not any(o.startswith('promote reserve') for o in _finding(report, 'unseatable', seat).options)


@pytest.mark.parametrize('broken', ['retired', 'under_floor'])
def test_a_reserve_that_is_itself_unusable_is_not_promoted(broken):
    preset = PRESETS['strong-jury']
    seat, reserve = preset.judges[0], preset.reserve_judges[0]
    garden, listed = _garden(), _everything_listed()
    garden[seat] = _card(seat, index=MIN_SEAT_INDEX - 1)
    _add(garden, listed, _card('zz-host/deepseek-v4.1-flash'))
    if broken == 'retired':
        _retire(garden, listed, reserve)
    else:
        garden[reserve] = _card(reserve, index=MIN_SEAT_INDEX - 1)

    report = drift_report(garden, listed, now=NOW)

    assert not any(o.startswith('promote reserve') for o in _finding(report, 'unseatable', seat).options)


def test_a_reserve_from_another_region_is_not_promoted():
    preset = PRESETS['eu-region']
    seat, reserve = preset.judges[0], preset.reserve_judges[0]
    garden = _garden()
    garden[seat] = _card(seat, index=MIN_SEAT_INDEX - 1, region='europe')
    garden[reserve] = _card(reserve, region=None)

    report = drift_report(garden, _everything_listed(), now=NOW)

    assert not any(o.startswith('promote reserve') for o in _finding(report, 'unseatable', seat).options)


def test_a_reserve_is_not_promoted_onto_a_panel_that_already_seats_its_lineage():
    preset = PRESETS['eu-region']
    seat, reserve = preset.judges[1], preset.reserve_judges[0]
    # The Claude reserve would sit beside the Claude Haiku judge.
    assert judge_family(reserve) == judge_family(preset.judges[0]) != judge_family(seat)
    garden, listed = _garden(), _everything_listed()
    _retire(garden, listed, seat)
    _add(garden, listed, _card('google/eu.claude-sonnet-9'))

    report = drift_report(garden, listed, now=NOW)

    assert not any(o.startswith('promote reserve') for o in _finding(report, 'not_served', seat).options)


def test_single_provider_trio_may_still_promote_within_its_one_lineage():
    preset = PRESETS['single-provider-trio']
    seat, reserve = preset.judges[0], preset.reserve_judges[0]
    garden, listed = _garden(), _everything_listed()
    garden[seat] = _card(seat, index=MIN_SEAT_INDEX - 1)

    report = drift_report(garden, listed, now=NOW)

    assert _finding(report, 'unseatable', seat, preset.name).options[0].startswith(f'promote reserve {reserve}, and take ')


def test_an_under_floor_reserve_is_replaced_not_dropped():
    preset = PRESETS['open-weight-portable']
    reserve = preset.reserve_judges[0]
    garden, listed = _garden(), _everything_listed()
    garden[reserve] = _card(reserve, index=MIN_SEAT_INDEX - 1)
    kin = _card('nebius/MiniMaxAI/MiniMax-M9-Flash')
    _add(garden, listed, kin)

    report = drift_report(garden, listed, now=NOW)

    finding = _finding(report, 'unseatable', reserve)
    assert finding.auto_apply and not finding.needs_human
    assert all(o.startswith(f'replace {reserve} with') for o in finding.options)
    assert kin.router_id in _named(finding.options)


@pytest.mark.parametrize(
    'card',
    [
        {'input_price': 0.0, 'output_price': 0.0},
        # Free and under the floor: the reason given is "free", so it is not the measured case.
        {'input_price': 0.0, 'output_price': 0.0, 'index': MIN_SEAT_INDEX - 1},
    ],
    ids=['free', 'free-and-under-floor'],
)
def test_an_unseatable_seat_for_another_reason_still_needs_a_human(card):
    # A seat whose reserve could be promoted, so an empty option list is the rule at work, not a lack of candidates.
    preset = PRESETS['strong-jury']
    seat = preset.judges[0]
    garden = _garden()
    garden[seat] = _card(seat, **card)

    report = drift_report(garden, _everything_listed(), now=NOW)

    finding = _finding(report, 'unseatable', seat, preset.name)
    assert finding.needs_human and not finding.auto_apply
    assert not finding.options


def test_an_unclassifiable_card_in_the_garden_is_never_offered():
    preset = PRESETS['balanced-trio']
    reserve = preset.reserve_judges[0]
    garden, listed = _garden(), _everything_listed()
    _retire(garden, listed, reserve)
    _add(garden, listed, _card('nebius/reflection/beam', index=99.0))

    report = drift_report(garden, listed, now=NOW)

    assert 'nebius/reflection/beam' not in _named(_finding(report, 'not_served', reserve).options)


def test_the_summary_marks_a_seat_failing_only_in_the_preset_that_needs_a_person():
    snapshot: PresetSnapshot = {
        'a': {'judges': ['x/one', 'y/two', 'z/three'], 'reserve_judges': ['w/four'], 'estimated_cost_per_1k': 1.0},
        'b': {'judges': ['w/four', 'y/two', 'z/three'], 'reserve_judges': ['v/five'], 'estimated_cost_per_1k': 1.0},
    }
    report = DriftReport(
        findings=[Finding(kind='not_served', subject='w/four', held_by=['a'], detail='gone', needs_human=True)]
    )

    rows = {line.split('|')[1].strip(): line for line in render_summary(snapshot, snapshot, report).splitlines()
            if line.startswith('| `')}

    assert '⛔' in rows['`a`']
    assert '⛔' not in rows['`b`']


def test_an_old_seat_without_a_waiver_is_reported_with_the_waiver_as_an_option():
    listed = _everything_listed(age_days=MAX_SEAT_AGE_DAYS + 30)

    report = drift_report(_garden(), listed, pools={}, now=NOW)

    aged = [f for f in report.findings if f.kind == 'aged_seat']
    assert aged
    assert all(any('STALE_SEAT_WAIVERS' in option for option in f.options) for f in aged)


def test_young_seats_raise_no_age_finding():
    report = drift_report(_garden(), _everything_listed(age_days=10), now=NOW)

    assert not [f for f in report.findings if f.kind == 'aged_seat']


def test_the_report_serialises_to_json_an_agent_can_read():
    report = drift_report(_garden(), _everything_listed(), now=NOW)

    assert DriftReport.model_validate_json(report.model_dump_json()) == report


def test_an_undated_listing_does_not_crash():
    listed = _everything_listed()
    listed[PRESETS['strong-jury'].judges[0]] = None

    drift_report(_garden(), listed, now=NOW)


@pytest.mark.parametrize(
    ('stamp', 'expected'), [(1_700_000_000, 1_700_000_000_000), (1_700_000_000_000, 1_700_000_000_000)]
)
def test_seconds_and_milliseconds_stamps_date_the_same(stamp, expected):
    assert earliest_listing({'openai/gpt-6-luna': stamp}) == {'gpt-6-luna': expected}


def test_a_waived_unscored_seat_raises_no_finding(monkeypatch):
    garden = _garden()
    del garden['deepseek/deepseek-flash']
    monkeypatch.setattr('evaluatorq.preset_drift.UNSCORED_SEAT_WAIVERS', {'deepseek/deepseek-flash': 'kept for cost'})

    report = drift_report(garden, _everything_listed(), now=NOW)

    assert not [f for f in report.findings if f.kind == 'unscored_seat']


def test_an_unscored_seat_without_a_waiver_needs_a_human(monkeypatch):
    garden = _garden()
    del garden['deepseek/deepseek-flash']
    monkeypatch.setattr('evaluatorq.preset_drift.UNSCORED_SEAT_WAIVERS', {})

    report = drift_report(garden, _everything_listed(), now=NOW)

    finding = next(f for f in report.findings if f.kind == 'unscored_seat')
    assert finding.subject == 'deepseek/deepseek-flash'
    assert finding.needs_human


def test_a_waiver_for_a_seat_that_is_now_scored_is_reported_as_stale(monkeypatch):
    monkeypatch.setattr('evaluatorq.preset_drift.UNSCORED_SEAT_WAIVERS', {'deepseek/deepseek-flash': 'kept for cost'})
    report = drift_report(_garden(), _everything_listed(), now=NOW)

    stale = [f for f in report.findings if f.kind == 'stale_waiver' and f.subject == 'deepseek/deepseek-flash']
    assert stale
    assert any('UNSCORED_SEAT_WAIVERS' in option for option in stale[0].options)


def _snapshot(judges, reserves=('r/reserve',), cost=1.0):
    return {'trio': {'judges': list(judges), 'reserve_judges': list(reserves), 'estimated_cost_per_1k': cost}}


def test_the_summary_strikes_a_replaced_seat_beside_its_successor():
    before = _snapshot(['a/one', 'b/two', 'c/three'], cost=4.45)
    after = _snapshot(['a/one', 'd/four', 'c/three'], cost=3.75)

    summary = render_summary(before, after, DriftReport())

    assert '~~`b/two`~~ → **`d/four`**' in summary
    assert '4.45 → **3.75**' in summary
    assert 'xychart-beta' in summary


def test_a_seat_that_only_moved_reads_as_kept():
    before = _snapshot(['a/one', 'b/two', 'c/three'])
    after = _snapshot(['a/one', 'c/three', 'b/two'])

    summary = render_summary(before, after, DriftReport())

    assert '~~' not in summary
    assert 'xychart-beta' not in summary, 'no chart when no estimate moved'


def test_a_decision_the_branch_answered_is_ticked_and_an_open_one_is_not():
    before = _snapshot(['a/one', 'b/two', 'c/three'])
    after = _snapshot(['a/one', 'd/four', 'c/three'])
    report = DriftReport(
        findings=[
            Finding(kind='unscored_seat', subject='b/two', held_by=['trio'], detail='gone', needs_human=True),
            Finding(kind='unscored_seat', subject='b/two', held_by=['other'], detail='gone', needs_human=True),
            Finding(kind='unseatable', subject='c/three', held_by=['trio'], detail='disabled', needs_human=True),
        ]
    )

    summary = render_summary(before, after, report)

    assert '- [x] ~~**`b/two`** in `trio`, `other`' in summary
    assert '- [ ] **`c/three`** in `trio`: disabled' in summary
    assert '`c/three` ⛔' in summary


def test_the_snapshot_round_trips_every_shipped_preset():
    snapshot = snapshot_presets()

    assert set(snapshot) == set(PRESETS)
    assert render_summary(snapshot, snapshot, DriftReport()).count('🔁') == 1, 'only the legend line marks a change'
