from collections import Counter
from hashlib import blake2s
from json import dumps

from ..deposit_factors.service import derive, prepare_readings
from ..hanger_tickets.contracts import FIELDS
from .contracts import (DurationForecast, DurationObservation, HandoffPlan, HoldoverDecision,
                        HANDOFF_POLICY_VERSION, MIN_COHORT_EVENTS, MIN_NEXT_DAY_RATIO, OPPORTUNITY_FLOOR)
from .survival import aft_event_probability, aft_median

# 超流暂停规则与台面复测保持同一工艺上限。
DENSITY_LIMIT = 4.4


def emit_bytes(value):
    return dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                 separators=(',', ':')).encode()


def duration_factors(record, fills):
    """留架时长使用与厚差树一致的浸镀物理量，补值口径同样冻结自拟合窗。"""
    values, _ = prepare_readings(record, fills)
    return derive(values), values


def frozen_fills(records):
    from statistics import median

    table = []
    for name in FIELDS:
        series = sorted(getattr(row, name) for row in records if getattr(row, name) is not None)
        if not series:
            raise ValueError(f'{name} 缺少可估计的拟合窗中位数')
        table.append(median(series))
    return tuple(table)


def build_duration_observations(entries, window_rule, fills):
    """仅取拟合窗 [0,40) 的单据；回放/当班绝不进训练，杜绝标签泄漏。

    已出结果：时长 = result_day - day（事件）。
    未出结果：只计到最后留架日，即 as_of 与拟合窗终点的较小值（右截尾）。
    """
    observations = []
    censor_cap = min(window_rule.as_of, window_rule.train.end)
    for record in entries:
        if record.day not in window_rule.train:
            continue
        factors, _ = duration_factors(record, fills)
        if record.result_day is not None and record.outcome is not None:
            if record.result_day < record.day:
                continue
            # 成熟标签保护：结果晚于拟合窗终点的单据不得作为事件样本。
            if max(record.received, record.result_day) >= window_rule.train.end:
                continue
            observations.append(DurationObservation(
                record.key, record.cohort, record.result_day - record.day,
                True, record.result_day, factors))
        else:
            observed_through = min(window_rule.as_of, window_rule.train.end - 1)
            if observed_through <= record.day:
                continue
            observations.append(DurationObservation(
                record.key, record.cohort, observed_through - record.day,
                False, observed_through, factors))
    if not observations:
        raise ValueError('拟合窗内没有可用于留架时长建模的单据')
    return tuple(observations), censor_cap


def forecast_one(model, record, as_of, fills):
    factors, values = duration_factors(record, fills)
    waited = as_of - record.day
    curve = model.curve_for(record.cohort)
    identifiable = curve is not None and curve.events >= MIN_COHORT_EVENTS
    if identifiable:
        survive_now = 1.0 - curve.probability_by(waited)
        # KM 风险集仍覆盖当前等待时长：使用经验条件概率；
        # 久等挂具已越过作业区历史最长事件时间（风险集耗尽），回退到 AFT 尾部估计。
        if survive_now > 1e-9:
            source = 'cohort_kaplan_meier'
            survive_next = 1.0 - curve.probability_by(waited + 1)
            chance = (survive_now - survive_next) / survive_now
        else:
            source = 'aft_tail_beyond_kaplan'
            chance = _aft_conditional_chance(model, factors, waited)
        median_total = curve.median_duration()
        if median_total is None:
            median_total = aft_median(model, factors)
    else:
        source = 'global_lognormal_aft'
        chance = aft_event_probability(model, factors, waited + 1)
        median_total = aft_median(model, factors)
    chance = min(1.0, max(0.0, chance))
    return DurationForecast(record.key, record.cohort, waited,
                            float(median_total), chance, source, identifiable)


def _aft_conditional_chance(model, factors, waited):
    """P(T<=t+1 | T>t)，基于对数正态 AFT 的条件出结果概率。"""
    from .survival import aft_event_probability

    cumulative = aft_event_probability(model, factors, waited)
    next_step = aft_event_probability(model, factors, waited + 1)
    survival = 1.0 - cumulative
    if survival <= 1e-12:
        return 1.0
    return min(1.0, max(0.0, (next_step - cumulative) / survival))


def slot_cost(record):
    area = record.area_dm if record.area_dm is not None else 0.0
    return 1 + int(area >= 100)


def is_over_current(record):
    if record.amps is None or record.area_dm is None:
        return False
    return record.amps / record.area_dm > DENSITY_LIMIT


def classify(forecast, record, started):
    """先按硬规则分类，再给未开测挂具估算留架机会。"""
    slots = slot_cost(record)
    if is_over_current(record):
        return HoldoverDecision(
            forecast.key, forecast.cohort, slots, forecast.waited_days,
            forecast.expected_total, forecast.chance_next_day,
            '暂停', 'DENSITY_LIMIT',
            f"单位电流 {record.amps / record.area_dm:.2f} A/dm² 超工艺上限 {DENSITY_LIMIT}，超流先暂停，不占新留架名额",
            forecast.source)
    if started:
        note = ('重跑单沿用原架位，不重复占位' if record.retest_of is not None
                else '已开测挂具照占原架位，等待本班测厚回执')
        return HoldoverDecision(
            forecast.key, forecast.cohort, slots, forecast.waited_days,
            forecast.expected_total, forecast.chance_next_day,
            '留架-已开测', 'TESTING_IN_PROGRESS', note, forecast.source)
    if not forecast.identifiable:
        # 作业区在拟合窗内事件不足，KM 曲线无法独立估计机会：先待核，不进留架/外检排序。
        return HoldoverDecision(
            forecast.key, forecast.cohort, slots, forecast.waited_days,
            forecast.expected_total, forecast.chance_next_day,
            '待核', 'OPPORTUNITY_UNESTIMABLE',
            f'作业区 {forecast.cohort} 拟合窗成熟事件少于 {MIN_COHORT_EVENTS} 条，'
            '估不出下一工日出结果机会，先待核', forecast.source)
    return HoldoverDecision(
        forecast.key, forecast.cohort, slots, forecast.waited_days,
        forecast.expected_total, forecast.chance_next_day,
        '候选留架', 'HOLDOVER_CANDIDATE',
        f'已等 {forecast.waited_days} 工日，预计全程 {forecast.expected_total:.2f} 工日，'
        f'下一工日出结果概率 {forecast.chance_next_day:.3f}', forecast.source)


def plan_handoff(entries, live_records, testing_keys, model, window_rule, fills,
                 rack_capacity, as_of):
    if type(rack_capacity) is not int or not 1 <= rack_capacity <= 240:
        raise ValueError('留架架位总额须在 1 至 240 之间')
    record_by_key = {row.key: row for row in entries}
    live_keys = {row.key for row in live_records}
    # 重跑单（retest_of 指向同批原单）只能沿用原架位，不允许再占一个新留架位。
    retest_links = {}
    for row in entries:
        if row.retest_of is not None:
            if row.retest_of not in record_by_key:
                raise ValueError(f'重跑单 {row.key} 找不到关联原单 {row.retest_of}')
            if row.retest_of in retest_links:
                raise ValueError(f'原单 {row.retest_of} 关联了多张重跑单，无法确定唯一架位')
            retest_links[row.retest_of] = row.key
    # 原单与重跑单同属当班时，原单视为已让出库位，物理挂具仍只占一个架位。
    superseded = {original for original, rerun in retest_links.items()
                  if original in live_keys and rerun in live_keys}
    testing_keys = frozenset(testing_keys) | {
        row.key for row in live_records
        if (row.testing_started or row.retest_of is not None) and row.key not in superseded}
    forecasts = {row.key: forecast_one(model, row, as_of, fills) for row in live_records}
    decisions = []
    for row in live_records:
        forecast = forecasts[row.key]
        if row.key in superseded:
            rerun_key = retest_links[row.key]
            decisions.append(HoldoverDecision(
                forecast.key, forecast.cohort, slot_cost(row), forecast.waited_days,
                forecast.expected_total, forecast.chance_next_day,
                '已让位', 'RETEST_SUPERSEDED',
                f'原单架位由重跑单 {rerun_key} 沿用，本单不再重复占位', forecast.source))
            continue
        decisions.append(classify(forecast, row, row.key in testing_keys))
    if len({item.key for item in decisions}) != len(decisions):
        raise ValueError('留架交接单号不唯一')

    replaced = tuple(sorted((d for d in decisions if d.disposition == '已让位'),
                            key=lambda d: (-d.waited_days, d.key)))
    paused = tuple(sorted((d for d in decisions if d.disposition == '暂停'),
                          key=lambda d: (-d.waited_days, d.key)))
    testing = tuple(sorted((d for d in decisions if d.disposition == '留架-已开测'),
                           key=lambda d: (-d.waited_days, d.key)))
    occupied = sum(d.slots for d in testing)
    available = rack_capacity - occupied
    if available < 0:
        raise ArithmeticError('已开测挂具占用超出留架架位总额')

    candidates = [d for d in decisions if d.disposition == '候选留架']
    review_pool = [d for d in decisions if d.disposition == '待核']

    # 题述“留架名单预计至少半数能在下一工日出结果”：
    # 半数目标只对可估计机会的未开测候选取上整；待核件不参与去留排序。
    eligible = [d for d in candidates if d.chance_next_day >= OPPORTUNITY_FLOOR]
    target_held = max(1, (len(eligible) + 1) // 2) if eligible else 0

    # 同样件数（架位需求相同）优先久等的；整体按架位升序、已等时长降序、单号决胜，
    # 使小件久等者先得位，并保证可复算。
    ranking = sorted(candidates, key=lambda d: (d.slots, -d.waited_days,
                                                 -d.chance_next_day, d.key))
    kept, turned_away, remaining = [], [], available
    # 第一阶段：优先拿下半数目标；架位或机会不足时先记录未达成，不阻断整班签认。
    for decision in ranking:
        if len(kept) < target_held and decision.slots <= remaining \
                and decision.chance_next_day >= OPPORTUNITY_FLOOR:
            kept.append(decision)
            remaining -= decision.slots
        else:
            turned_away.append(decision)
    half_target_met = len(kept) >= target_held
    # 第二阶段：达成半数目标后仍有余位则尽量多留，直到架位或机会耗尽。
    for decision in list(turned_away):
        if decision.slots <= remaining and decision.chance_next_day >= OPPORTUNITY_FLOOR:
            kept.append(decision)
            turned_away.remove(decision)
            remaining -= decision.slots

    held = tuple(HoldoverDecision(
        d.key, d.cohort, d.slots, d.waited_days, d.expected_total, d.chance_next_day,
        '留架', 'HOLDOVER_KEPT',
        d.basis + '；签认留给下一班，占留架架位', d.estimate_source)
        for d in sorted(kept, key=lambda d: (-d.waited_days, d.key)))
    external = tuple(HoldoverDecision(
        d.key, d.cohort, d.slots, d.waited_days, d.expected_total, d.chance_next_day,
        '转外检', 'RACK_FULL_OR_LOW_CHANCE',
        d.basis + '；未获留架位，转外检排队', d.estimate_source) for d in
        sorted(turned_away, key=lambda d: (-d.waited_days, d.key)))
    review = tuple(sorted(review_pool, key=lambda d: (-d.waited_days, d.key)))

    next_day_expected = sum(1 for d in held if d.chance_next_day >= 0.5)
    # 名单内部仍须满足“至少半数预计下一工日出结果”；架位导致的件数缺口由 half_target_met 标注。
    if held and next_day_expected / len(held) < MIN_NEXT_DAY_RATIO:
        raise ArithmeticError('留架名单无法满足下一工日至少半数出结果的约束')

    payload = {'policy': HANDOFF_POLICY_VERSION, 'as_of': as_of,
               'rack_capacity': rack_capacity, 'model': model.fingerprint,
               'decisions': tuple(sorted((d.key, d.disposition, d.slots, d.waited_days,
                                          round(d.chance_next_day, 6)) for d in decisions))}
    stamp = blake2s(emit_bytes(payload), digest_size=8).hexdigest()
    return HandoffPlan(as_of, rack_capacity, occupied, held, paused, testing,
                       external, review, replaced, target_held, next_day_expected,
                       half_target_met, stamp)


def handoff_evidence(plan):
    counts = Counter(d.disposition for d in plan.all_decisions())
    held_slots = sum(d.slots for d in plan.held)
    return [
        {'核对项': '留架架位总额', '数量': plan.rack_capacity},
        {'核对项': '已开测占用（原架位）', '数量': plan.occupied},
        {'核对项': '本批留架件数', '数量': len(plan.held)},
        {'核对项': '留架占用架位', '数量': held_slots},
        {'核对项': '空闲架位', '数量': plan.rack_capacity - plan.occupied - held_slots},
        {'核对项': '超流暂停', '数量': len(plan.paused)},
        {'核对项': '重跑让位（不重复占位）', '数量': len(plan.replaced)},
        {'核对项': '转外检', '数量': len(plan.external)},
        {'核对项': '待核', '数量': len(plan.review)},
        {'核对项': '半数目标件数', '数量': plan.target_held},
        {'核对项': '半数目标达成', '数量': '是' if plan.half_target_met else '否（架位或机会受限）'},
        {'核对项': '预计下一工日出结果', '数量': plan.next_day_expected},
    ] + [{'核对项': f'去向·{name}', '数量': count} for name, count in sorted(counts.items())]
