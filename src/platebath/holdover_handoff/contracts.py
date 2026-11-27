from dataclasses import dataclass

HANDOFF_POLICY_VERSION = 'holdover.20261127.v1'

# 留架名单中要求下一工日前能出结果的最低比例（题述“至少半数”）。
MIN_NEXT_DAY_RATIO = 0.5
# 估计在下一工日前出结果的概率低于该值时，不再当作可留架机会。
OPPORTUNITY_FLOOR = 0.05
# 每个作业区生存曲线可独立使用所需的最少已观测事件数。
MIN_COHORT_EVENTS = 6


@dataclass(frozen=True, slots=True)
class DurationObservation:
    """拟合窗内一条进槽到出结果的时长样本；右截尾时 event 为 False。"""
    key: str
    cohort: str
    time: int
    event: bool
    censor_day: int
    factors: tuple[float, ...]

    def __post_init__(self):
        if type(self.time) is not int or self.time <= 0:
            raise ValueError('时长必须为正整数工日')
        if type(self.censor_day) is not int or self.censor_day < 0:
            raise ValueError('截尾工日无效')


@dataclass(frozen=True, slots=True)
class KaplanCurve:
    """作业区级 Kaplan–Meier 乘积极限生存曲线。"""
    cohort: str
    events: int
    censorings: int
    times: tuple[int, ...]
    survival: tuple[float, ...]

    def probability_by(self, horizon):
        """在 horizon 工日内发生事件（出结果）的概率 F(horizon)=1-S(horizon)。"""
        if horizon <= 0:
            return 0.0
        alive = 1.0
        for day, survive in zip(self.times, self.survival, strict=True):
            if day <= horizon:
                alive = survive
            else:
                break
        return 1.0 - alive

    def median_duration(self):
        for day, survive in zip(self.times, self.survival, strict=True):
            if survive <= 0.5:
                return day
        return None


@dataclass(frozen=True, slots=True)
class DurationModel:
    """对数正态加速失效时间模型（均值带截尾的 MLE），叠加作业区 KM 校准。"""
    name: str
    fingerprint: str
    intercept: float
    coefficients: tuple[float, ...]
    sigma: float
    curves: tuple[KaplanCurve, ...]
    sample_size: int
    events: int
    censored: int
    feature_stamp: str

    def curve_for(self, cohort):
        for curve in self.curves:
            if curve.cohort == cohort:
                return curve
        return None


@dataclass(frozen=True, slots=True)
class DurationForecast:
    key: str
    cohort: str
    waited_days: int
    expected_total: float
    chance_next_day: float
    source: str
    identifiable: bool


@dataclass(frozen=True, slots=True)
class HoldoverDecision:
    key: str
    cohort: str
    slots: int
    waited_days: int
    expected_total: float
    chance_next_day: float
    disposition: str
    reason: str
    basis: str
    estimate_source: str

    def evidence(self):
        return {'单号': self.key, '作业区': self.cohort, '占用架位': self.slots,
                '已等工日': self.waited_days, '预计全程工日': round(self.expected_total, 2),
                '下一工日出结果概率': round(self.chance_next_day, 4),
                '去向': self.disposition, '原因码': self.reason,
                '估计依据': self.basis, '模型来源': self.estimate_source}


@dataclass(frozen=True, slots=True)
class HandoffPlan:
    as_of: int
    rack_capacity: int
    occupied: int
    held: tuple[HoldoverDecision, ...]
    paused: tuple[HoldoverDecision, ...]
    testing: tuple[HoldoverDecision, ...]
    external: tuple[HoldoverDecision, ...]
    review: tuple[HoldoverDecision, ...]
    replaced: tuple[HoldoverDecision, ...]
    target_held: int
    next_day_expected: int
    half_target_met: bool
    stamp: str

    def all_decisions(self):
        return (*self.paused, *self.testing, *self.replaced, *self.held,
                *self.external, *self.review)

    def conservation(self):
        return len(self.all_decisions())
