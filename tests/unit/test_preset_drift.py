"""The drift report against hand-built gardens (RES-1346). No network."""

from datetime import datetime, timezone

import pytest

from evaluatorq.common.model_frontier import ScoredModel
from evaluatorq.common.model_frontier import MIN_SEAT_INDEX
from evaluatorq.jury_presets import MAX_SEAT_AGE_DAYS, PRESETS, all_router_ids, judge_family
from evaluatorq.preset_drift import DriftReport, Finding, drift_report, earliest_listing, render_summary, snapshot_presets

UTC = timezone.utc
DAY_MS = 86_400_000
NOW = datetime(2026, 11, 12, tzinfo=UTC)


def _card(router_id: str, index: float = 40.0, input_price: float = 1.0, output_price: float = 4.0) -> ScoredModel:
    return ScoredModel(
        router_id=router_id,
        intelligence_index=index,
        input_price=input_price,
        output_price=output_price,
        headline_effort=None,
    )


def _garden() -> dict[str, ScoredModel]:
    return {router_id: _card(router_id) for router_id in all_router_ids()}


def _everything_listed(age_days: int = 10) -> dict[str, int | None]:
    stamp = int(NOW.timestamp() * 1000) - age_days * DAY_MS
    return {router_id: stamp for router_id in all_router_ids()}


def test_a_retired_seat_is_reported_with_its_reserve_as_the_option():
    listed = _everything_listed()
    seat = PRESETS['balanced-trio'].judges[0]
    del listed[seat]

    report = drift_report(_garden(), listed, now=NOW)

    finding = next(f for f in report.findings if f.kind == 'not_served' and f.subject == seat)
    assert 'balanced-trio' in finding.held_by
    assert any(PRESETS['balanced-trio'].reserve_judges[0] in option for option in finding.options)
    assert not finding.needs_human


def test_a_retired_seat_with_no_reserve_and_no_same_lineage_model_needs_a_human(monkeypatch):
    seat = PRESETS['eu-region'].judges[0]
    family = judge_family(seat)
    listed = {r: stamp for r, stamp in _everything_listed().items() if judge_family(r) != family}
    monkeypatch.setattr(PRESETS['eu-region'], 'reserve_judges', ())

    report = drift_report(_garden(), listed, now=NOW)

    finding = next(f for f in report.findings if f.kind == 'not_served' and f.subject == seat)
    assert finding.needs_human
    assert report.needs_human


def test_a_retired_reserve_is_replaced_by_the_same_weights_on_another_host_first():
    preset = PRESETS['balanced-trio']
    reserve = preset.reserve_judges[0]
    listed = _everything_listed()
    del listed[reserve]
    garden = _garden()
    other_host = 'baseten/deepseek-v4.1-flash-1017'
    stronger_kin = 'deepseek/deepseek-v9'
    garden[other_host] = _card(other_host, index=50.0)
    garden[stronger_kin] = _card(stronger_kin, index=60.0)
    listed[other_host] = listed[stronger_kin] = listed[preset.judges[0]]

    report = drift_report(garden, listed, now=NOW)

    finding = next(f for f in report.findings if f.kind == 'not_served' and f.subject == reserve)
    assert finding.held_by == ['balanced-trio']
    assert not finding.needs_human
    assert other_host in finding.options[0]
    # Every host of the same weights ranks above a stronger model of the same lineage.
    assert stronger_kin in finding.options[-1]


def test_an_under_floor_judge_is_unseated_by_promoting_its_reserve():
    preset = PRESETS['strong-jury']
    seat = preset.judges[0]
    garden = _garden()
    garden[seat] = _card(seat, index=MIN_SEAT_INDEX - 1)

    report = drift_report(garden, _everything_listed(), now=NOW)

    finding = next(f for f in report.findings if f.kind == 'unseatable' and f.subject == seat)
    assert not finding.needs_human
    reserve = preset.reserve_judges[0]
    # The promotion names the reserve's successor, so the preset never ends up without one.
    assert finding.options[0].startswith(f'promote reserve {reserve}, and take ')
    assert 'as the new reserve' in finding.options[0]


def test_a_reserve_is_not_promoted_when_nothing_can_take_its_place(monkeypatch):
    preset = PRESETS['strong-jury']
    seat, reserve = preset.judges[0], preset.reserve_judges[0]
    garden = _garden()
    garden[seat] = _card(seat, index=MIN_SEAT_INDEX - 1)
    listed = {r: s for r, s in _everything_listed().items() if r == reserve or judge_family(r) != judge_family(reserve)}

    report = drift_report(garden, listed, now=NOW)

    finding = next(f for f in report.findings if f.kind == 'unseatable' and f.subject == seat)
    assert not any(option.startswith('promote reserve') for option in finding.options)


def test_a_reserve_from_another_region_is_not_promoted():
    preset = PRESETS['eu-region']
    seat, reserve = preset.judges[0], preset.reserve_judges[0]
    garden = _garden()
    garden[seat] = ScoredModel(
        router_id=seat, intelligence_index=MIN_SEAT_INDEX - 1, input_price=1.0, output_price=4.0,
        headline_effort=None, region='europe',
    )
    garden[reserve] = ScoredModel(
        router_id=reserve, intelligence_index=40.0, input_price=1.0, output_price=4.0,
        headline_effort=None, region=None,
    )

    report = drift_report(garden, _everything_listed(), now=NOW)

    finding = next(f for f in report.findings if f.kind == 'unseatable' and f.subject == seat)
    assert not any(option.startswith('promote reserve') for option in finding.options)


def test_an_under_floor_reserve_is_replaced_not_dropped():
    preset = PRESETS['open-weight-portable']
    reserve = preset.reserve_judges[0]
    garden = _garden()
    garden[reserve] = _card(reserve, index=MIN_SEAT_INDEX - 1)
    kin = 'nebius/MiniMaxAI/MiniMax-M9-Flash'
    garden[kin] = _card(kin)
    listed = _everything_listed()
    listed[kin] = listed[reserve]

    report = drift_report(garden, listed, now=NOW)

    finding = next(f for f in report.findings if f.kind == 'unseatable' and f.subject == reserve)
    assert not finding.needs_human
    assert all(option.startswith(f'replace {reserve} with') for option in finding.options)
    assert any(kin in option for option in finding.options)


def test_an_unseatable_seat_for_another_reason_still_needs_a_human():
    seat = PRESETS['balanced-trio'].judges[1]
    garden = _garden()
    garden[seat] = _card(seat, input_price=0.0, output_price=0.0)

    report = drift_report(garden, _everything_listed(), now=NOW)

    finding = next(f for f in report.findings if f.kind == 'unseatable' and f.subject == seat)
    assert finding.needs_human
    assert not finding.options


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
