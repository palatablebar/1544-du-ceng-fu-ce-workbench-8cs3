from dataclasses import replace

import pytest

from platebath.bath_lots.contracts import WindowRule
from platebath.hanger_tickets.service import read_assay
from platebath.holdover_handoff import service as handoff
from platebath.holdover_handoff.contracts import KaplanCurve
from platebath.holdover_handoff.survival import fit_aft, fit_duration_model, kaplan_meier
from platebath.pipeline import execute, open_fixture, preview


def _ticket(key, day, result_day=None, cohort='吊镀线', **overrides):
    base = {'key': key, 'cohort': cohort, 'day': day, 'received': day,
            'revision': 1, 'amps': 150, 'time_sec': 240, 'ph_tenth': 48,
            'area_dm': 90, 'filter_days': 12, 'bath_c': 45}
    if result_day is not None:
        base['result_day'] = result_day
        base['outcome'] = 2.0
    base.update(overrides)
    return read_assay(base)


def _rule(as_of=96):
    return replace(WindowRule.standard(allow_censor=True), as_of=as_of)


def _fills(records):
    return handoff.frozen_fills(records)


def test_censored_history_counts_only_to_last_hold_day():
    # TRAP-42 同族：未出结果历史单只计到最后留架日（as_of 与窗终点的较小值）。
    rule = _rule(as_of=96)
    open_ticket = _ticket('OPEN-1', day=30)  # 无 result_day
    fills = _fills([open_ticket, _ticket('D-1', 5, 7), _ticket('D-2', 10, 13)])
    observations, cap = handoff.build_duration_observations(
        [open_ticket, _ticket('D-1', 5, 7), _ticket('D-2', 10, 13)], rule, fills)
    by_key = {item.key: item for item in observations}
    assert cap == 40
    assert by_key['OPEN-1'].event is False
    assert by_key['OPEN-1'].time == 39 - 30
    assert by_key['OPEN-1'].censor_day == 39
    assert by_key['D-1'].event is True and by_key['D-1'].time == 2


def test_replay_and_live_never_enter_duration_training():
    rule = _rule()
    records = [_ticket(f'T{i}', 5 + i, 8 + i) for i in range(18)]
    replay = _ticket('REPLAY', 70, 72)
    live = _ticket('LIVE', 90)
    fills = _fills(records)
    observations, _ = handoff.build_duration_observations([*records, replay, live], rule, fills)
    keys = {item.key for item in observations}
    assert 'REPLAY' not in keys and 'LIVE' not in keys
    assert len(keys) == 18


def test_label_maturing_after_fit_window_is_excluded_as_event():
    rule = _rule()
    late = _ticket('LATE', day=38, received=39, result_day=41)  # 结果越过拟合窗终点 40
    records = [late] + [_ticket(f'T{i}', 2 + i, 5 + i) for i in range(17)]
    fills = _fills(records)
    observations, _ = handoff.build_duration_observations(records, rule, fills)
    assert all(item.key != 'LATE' for item in observations)


def test_kaplan_meier_step_survival():
    times, survival = kaplan_meier([(2, True), (2, True), (3, False), (4, True), (5, True)])
    curve = KaplanCurve('x', 4, 1, times, survival)
    assert times == (2, 4, 5)
    assert round(curve.probability_by(2), 4) == round(1 - 0.6, 4)
    assert curve.probability_by(1) == 0.0
    assert curve.probability_by(9) > curve.probability_by(2)


def test_aft_recovers_known_location():
    # 全部为事件样本时，截尾似然退化为普通对数正态似然，截距应接近 log 时长中心。
    rows = tuple((__import__('math').log(3.0), True, (0.1, 0.2)) for _ in range(24))
    intercept, coefficients, sigma = fit_aft(rows)
    assert abs(intercept - __import__('math').log(3.0)) < 0.05
    assert sigma < 0.2


def test_censoring_lifts_location_estimate_above_event_only():
    # 长时长样本被右截尾：正确的截尾似然位置应高于只看已事件样本的朴素对数均值。
    events = [(2.0, True), (2.5, True), (3.0, True)]
    censored = [(3.0, False), (3.0, False), (3.0, False), (3.0, False)]
    full_rows = tuple((__import__('math').log(t), flag, (0.0,)) for t, flag in events + censored)
    event_rows = tuple((__import__('math').log(t), True, (0.0,)) for t, _ in events)
    full_intercept, _, _ = fit_aft(full_rows)
    naive_intercept, _, _ = fit_aft(event_rows)
    assert full_intercept > naive_intercept


def test_duration_model_requires_enough_events():
    rule = _rule()
    records = [_ticket(f'T{i}', 5 + i, result_day=None) for i in range(17)]
    fills = _fills(records)
    observations, _ = handoff.build_duration_observations(records, rule, fills)
    with pytest.raises(ValueError, match='8 条'):
        fit_duration_model(observations, 'stamp')


def _fitted(records, as_of=96):
    rule = _rule(as_of)
    fills = _fills(records)
    observations, _ = handoff.build_duration_observations(records, rule, fills)
    return fit_duration_model(observations, 'stamp'), rule, fills


def test_over_current_paused_and_keeps_out_of_hold_slots():
    history = [_ticket(f'H{i}', 2 + (i % 30), 5 + (i % 30),
                       cohort=('吊镀线' if i % 2 else '滚镀线')) for i in range(24)]
    model, rule, fills = _fitted(history)
    over = _ticket('OVER', 92, amps=240, area_dm=48)  # 5.0 A/dm² > 4.4
    normal = _ticket('NORM', 93)
    plan = handoff.plan_handoff([*history, over, normal], [over, normal], (),
                                model, rule, fills, 12, 96)
    paused = {d.key: d for d in plan.paused}
    assert set(paused) == {'OVER'}
    assert paused['OVER'].reason == 'DENSITY_LIMIT'
    assert all(d.key != 'OVER' for d in plan.held)


def test_started_hangers_keep_original_slots():
    history = [_ticket(f'H{i}', 2 + (i % 30), 5 + (i % 30),
                       cohort=('吊镀线' if i % 2 else '滚镀线')) for i in range(24)]
    model, rule, fills = _fitted(history)
    started = _ticket('RUN', 91, testing_started=True, area_dm=120)  # 2 架位
    waiting = _ticket('WAIT', 94)
    plan = handoff.plan_handoff([*history, started, waiting], [started, waiting],
                                {'RUN'}, model, rule, fills, 10, 96)
    testing = {d.key: d for d in plan.testing}
    assert 'RUN' in testing and plan.occupied == 2
    assert testing['RUN'].reason == 'TESTING_IN_PROGRESS'


def test_retest_does_not_double_occupy():
    history = [_ticket(f'H{i}', 2 + (i % 30), 5 + (i % 30),
                       cohort=('吊镀线' if i % 2 else '滚镀线')) for i in range(24)]
    model, rule, fills = _fitted(history)
    original = _ticket('ORIG', 90)
    rerun = _ticket('RERUN', 90, retest_of='ORIG', revision=2)
    # 原单与重跑单同属当班：物理挂具只占一个架位，原单标记让位、重跑单按在测计一次。
    plan = handoff.plan_handoff([*history, original, rerun], [original, rerun], (),
                                model, rule, fills, 10, 96)
    assert {d.key for d in plan.testing} == {'RERUN'}
    assert {d.key for d in plan.replaced} == {'ORIG'}
    assert plan.replaced[0].reason == 'RETEST_SUPERSEDED'
    assert plan.occupied == 1
    # 原单既不在留架也不在外检，避免重复占位。
    assert all(d.key != 'ORIG' for d in (*plan.held, *plan.external))
    assert plan.conservation() == 2


def test_unknown_cohort_goes_to_review():
    history = [_ticket(f'H{i}', 2 + (i % 30), 5 + (i % 30),
                       cohort=('吊镀线' if i % 2 else '滚镀线')) for i in range(24)]
    model, rule, fills = _fitted(history)
    stranger = _ticket('STRANGE', 92, cohort='临时接管区')
    plan = handoff.plan_handoff([*history, stranger], [stranger], (),
                                model, rule, fills, 12, 96)
    assert {d.key for d in plan.review} == {'STRANGE'}
    assert plan.review[0].reason == 'OPPORTUNITY_UNESTIMABLE'
    assert all(d.key != 'STRANGE' for d in (*plan.held, *plan.external))


def test_half_target_prefers_long_waiting_at_equal_slots():
    history = [_ticket(f'H{i}', 2 + (i % 30), 5 + (i % 30),
                       cohort=('吊镀线' if i % 2 else '滚镀线')) for i in range(24)]
    model, rule, fills = _fitted(history)
    # 4 个未开测候选，半数目标为 2；架位只够 2 件，且全部 1 架位。
    live = [_ticket(f'L{i}', 95 - i) for i in range(4)]  # 等待时长 1..4
    plan = handoff.plan_handoff([*history, *live], live, (), model, rule, fills, 2, 96)
    kept = [d.key for d in plan.held]
    assert len(kept) == 2
    # 同样件数优先久等：等待 4、3 工日的 L3、L2 先留。
    assert set(kept) == {'L3', 'L2'}
    assert {d.key for d in plan.external} == {'L0', 'L1'}


def test_external_when_rack_full_and_conservation_holds():
    history = [_ticket(f'H{i}', 2 + (i % 30), 5 + (i % 30),
                       cohort=('吊镀线' if i % 2 else '滚镀线')) for i in range(24)]
    model, rule, fills = _fitted(history)
    live = [_ticket(f'L{i}', 95 - i, area_dm=120) for i in range(5)]  # 每件 2 架位
    plan = handoff.plan_handoff([*history, *live], live, (), model, rule, fills, 4, 96)
    assert sum(d.slots for d in plan.held) <= 4
    assert len(plan.external) >= 1
    # 所有当班单都必须在某个去向里出现且仅一次。
    decided = [d.key for d in plan.all_decisions()]
    assert len(decided) == len(set(decided)) == len(live)


def test_each_decision_carries_estimate_basis():
    report = preview()
    for row in report['handoff']['rows']:
        assert row['估计依据'] and row['模型来源']
        assert isinstance(row['下一工日出结果概率'], float)
        assert row['去向'] in {'留架', '留架-已开测', '暂停', '转外检', '待核', '已让位'}


def test_pipeline_handoff_is_deterministic_and_balanced():
    first = preview()
    second = preview()
    assert first['handoff_stamp'] == second['handoff_stamp']
    assert first['handoff']['rows'] == second['handoff']['rows']
    plan = first['handoff']
    decided = len(plan['rows'])
    testing_pieces = sum(1 for row in plan['rows'] if row['去向'] == '留架-已开测')
    total = (plan['held'] + plan['paused'] + plan['external'] + plan['review']
             + testing_pieces + plan['replaced'])
    assert total == decided


def test_rack_capacity_validation():
    doc = open_fixture()
    with pytest.raises(ValueError, match='架位'):
        execute(doc['records'], rack_capacity=0, as_of=doc['as_of'])
    with pytest.raises(ValueError, match='架位'):
        execute(doc['records'], rack_capacity=241, as_of=doc['as_of'])


def test_tight_rack_flags_half_target_shortfall_without_failing():
    history = [_ticket(f'H{i}', 2 + (i % 30), 4 + (i % 30)) for i in range(24)]
    model, rule, fills = _fitted(history)
    # 6 件各占 2 架位，半数目标为 3，但总额只够 2 件。
    live = [_ticket(f'B{i}', 94, area_dm=120) for i in range(6)]
    plan = handoff.plan_handoff([*history, *live], live, (), model, rule, fills, 4, 96)
    assert plan.half_target_met is False
    assert len(plan.held) == 2 and len(plan.external) == 4
    assert plan.target_held == 3
    # 名单内仍须至少半数预计下一工日出结果。
    assert plan.next_day_expected >= max(1, len(plan.held) // 2)
