from hashlib import sha256
from math import erf, exp, isfinite, log, pi, sqrt

from .contracts import DurationModel, KaplanCurve


def normal_cdf(value):
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def log_normal_pdf(z):
    return -0.5 * (z * z + log(2 * pi))


class _Likelihood:
    """对对数正态 AFT 的截尾负对数似然；参数最后一维为 log(sigma)。"""

    def __init__(self, rows):
        self.rows = rows

    def __call__(self, params):
        log_sigma = params[-1]
        sigma = exp(log_sigma)
        weights = params[:-1]
        total = 0.0
        for log_time, event, factors in self.rows:
            mu = weights[0]
            for weight, factor in zip(weights[1:], factors, strict=True):
                mu += weight * factor
            z = (log_time - mu) / sigma
            if event:
                total += log_sigma - log_normal_pdf(z)
            else:
                survival = 1.0 - normal_cdf(z)
                if survival <= 1e-12:
                    return float('inf')
                total -= log(survival)
        return total


def golden_section(objective, low, high, iterations=48):
    ratio = (sqrt(5.0) - 1.0) / 2.0
    x1 = high - ratio * (high - low)
    x2 = low + ratio * (high - low)
    f1, f2 = objective(x1), objective(x2)
    for _ in range(iterations):
        if f1 <= f2:
            high, x2, f2 = x2, x1, f1
            x1 = high - ratio * (high - low)
            f1 = objective(x1)
        else:
            low, x1, f1 = x1, x2, f2
            x2 = low + ratio * (high - low)
            f2 = objective(x2)
    return (low + high) / 2.0


def fit_aft(rows):
    """坐标下降配合黄金分割搜索，保证只依赖标准库且结果确定。"""
    dimension = len(rows[0][2]) + 2
    params = [0.0] * dimension
    observed_logs = [item[0] for item in rows if item[1]]
    if not observed_logs:
        raise ValueError('拟合窗内缺少已出结果的时长事件')
    params[0] = sum(observed_logs) / len(observed_logs)
    params[-1] = 0.0
    objective = _Likelihood(rows)
    base = objective(params)
    for _ in range(12):
        for index in range(dimension):
            def line(value, fixed_index=index):
                trial = params.copy()
                trial[fixed_index] = value
                return objective(trial)

            span = 6.0 if index == dimension - 1 else 4.0
            params[index] = golden_section(line, params[index] - span, params[index] + span)
        current = objective(params)
        if abs(base - current) < 1e-7 * max(1.0, abs(base)):
            break
        base = current
    if not all(isfinite(value) for value in params):
        raise ValueError('截尾似然优化未收敛')
    return params[0], tuple(params[1:-1]), exp(params[-1])


def kaplan_meier(observations):
    """observations: (time, event)；返回按事件时间排列的 S(t) 阶梯。"""
    timeline = {}
    for time, event in observations:
        at_risk_event, censored = timeline.get(time, (0, 0))
        timeline[time] = (at_risk_event + int(event), censored + int(not event))
    at_risk = len(observations)
    times, survival = [], []
    alive = 1.0
    for day in sorted(timeline):
        events, censored = timeline[day]
        if events:
            alive *= 1.0 - events / at_risk
            times.append(day)
            survival.append(alive)
        at_risk -= events + censored
    return tuple(times), tuple(survival)


def fit_duration_model(observations, feature_stamp):
    events = sum(item.event for item in observations)
    censored = len(observations) - events
    if len(observations) < 16 or events < 8:
        raise ValueError('留架时长模型需要至少 16 条拟合窗样本且其中 8 条已出结果')
    rows = tuple((log(item.time), item.event, item.factors) for item in observations)
    intercept, coefficients, sigma = fit_aft(rows)
    grouped = {}
    for item in observations:
        grouped.setdefault(item.cohort, []).append((item.time, item.event))
    curves = []
    for cohort in sorted(grouped):
        times, survival = kaplan_meier(grouped[cohort])
        curve_events = sum(event for time, event in grouped[cohort] if event)
        curves.append(KaplanCurve(cohort, curve_events,
                                  sum(1 for _, event in grouped[cohort] if not event),
                                  times, survival))
    signature = tuple(sorted((item.key, item.cohort, item.time, item.event, item.censor_day, item.factors)
                             for item in observations))
    digest = sha256(repr((feature_stamp, intercept, coefficients, sigma, signature)).encode()).hexdigest()[:16]
    return DurationModel('对数正态留架时长 AFT', digest, intercept, coefficients, sigma,
                         tuple(curves), len(observations), events, censored, feature_stamp)


def aft_median(model, factors):
    """对数正态分布的中位数即 exp(mu)。"""
    mu = model.intercept
    for weight, factor in zip(model.coefficients, factors, strict=True):
        mu += weight * factor
    return exp(mu)


def aft_event_probability(model, factors, horizon):
    mu = model.intercept
    for weight, factor in zip(model.coefficients, factors, strict=True):
        mu += weight * factor
    return normal_cdf((log(horizon) - mu) / model.sigma)
