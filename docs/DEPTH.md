# 镀层复测工作台验证目录

AI/ML · 传统ML · 中型

修改业务链路时先检查受影响模块的测试，再运行整套 `pytest`。回归记录须能够定位到具体单据或计算值。

## 功能模块

| 编号 | 功能 | 核对内容 | 核心文件 | 独立测试 |
|---|---|---|---|---|
| M1 | 挂具批录入 | 单据版次与隔离 | `src/platebath/hanger_tickets/service.py` | `tests/test_hanger_tickets.py` |
| M2 | 槽液批窗 | 截止日和成熟标签 | `src/platebath/bath_lots/service.py` | `tests/test_bath_lots.py` |
| M3 | 浸镀因素 | 原始数据到特征 | `src/platebath/deposit_factors/service.py` | `tests/test_deposit_factors.py` |
| M4 | 厚差树 | 训练及可重复推断 | `src/platebath/thickness_tree/service.py` | `tests/test_thickness_tree.py` |
| M5 | 测厚核验 | 回放误差及可信区间 | `src/platebath/gauge_bands/service.py` | `tests/test_gauge_bands.py` |
| M6 | 槽液变化 | 差异定位和外推审查 | `src/platebath/solution_mix/service.py` | `tests/test_solution_mix.py` |
| M7 | 台面复测 | 硬规则与额度分配 | `src/platebath/retest_bench/service.py` | `tests/test_retest_bench.py` |
| M8 | 镀层签认 | 单据及额度证据 | `src/platebath/coating_disposition/service.py` | `tests/test_coating_disposition.py` |
| M9 | 留架交接 | 截尾时长模型与逐件去留 | `src/platebath/holdover_handoff/service.py` | `tests/test_holdover_handoff.py` |

## 深度登记

| 编号 | 边界 | 判断 | 处理位置 | 测试定位 |
|---|---|---|---|---|
| TRAP-14 | 同版不同读数 | 两条都隔离，换序结论一致 | `src/platebath/hanger_tickets/service.py` | `tests/test_hanger_tickets.py::test_conflicting_same_version_is_order_independent` |
| TRAP-19 | 多个规则或外推标记重叠 | 硬约束优先，保留全部命中码 | `src/platebath/retest_bench/service.py` | `tests/test_retest_bench.py::test_hard_rule_precedes_outside_reference` |
| TRAP-23 | 标签落在窗口的终点 | 终点进入隔离段，窗口为半开区间 | `src/platebath/bath_lots/service.py` | `tests/test_bath_lots.py::test_half_open_days` |
| TRAP-32 | 大偏移细方差与常数列 | 中心化后累加，常数列尺度为一 | `src/platebath/deposit_factors/service.py` | `tests/test_deposit_factors.py::test_cancellation_safe_scaling` |
| TRAP-42 | 拟合窗口后才回传结果 | 依标签成熟时间屏蔽，未来数据不参与拟合 | `src/platebath/bath_lots/service.py` | `tests/test_bath_lots.py::test_mature_label_cannot_cross_partition` |
| TRAP-43 | 回放没有成熟记录 | 记录未定义状态，避免以零误差替代 | `src/platebath/gauge_bands/service.py` | `tests/test_gauge_bands.py::test_no_outcome_gets_undefined_metrics` |
| TRAP-44 | 校准样本不足 | 分派前转人工判读并保留原因 | `src/platebath/gauge_bands/service.py` | `tests/test_gauge_bands.py::test_empty_calibration_requires_review` |
| TRAP-53 | 单条推断与混批 | 复用冻结参数，各条估计完全一致 | `src/platebath/thickness_tree/service.py` | `tests/test_thickness_tree.py::test_input_batch_invariance` |
| TRAP-54 | 特征版本与模型不配对 | 拒绝继续推断并要求重拟合 | `src/platebath/thickness_tree/service.py` | `tests/test_thickness_tree.py::test_mismatched_model_input_version_fails` |
| TRAP-61 | 留架时长标签泄漏 | 仅拟合窗进训练，回放/当班实绩被排除；未出结果单右截尾到最后留架日 | `src/platebath/holdover_handoff/service.py` | `tests/test_holdover_handoff.py::test_replay_and_live_never_enter_duration_training` |
| TRAP-62 | 久等挂具越过 KM 风险集 | 经验曲线耗尽后回退 AFT 尾部条件概率，不把机会误判为零 | `src/platebath/holdover_handoff/service.py` | `tests/test_holdover_handoff.py::test_unknown_cohort_goes_to_review` |
| TRAP-63 | 重跑单重复占架位 | 原单标“已让位”，重跑单沿用同一架位只计一次 | `src/platebath/holdover_handoff/service.py` | `tests/test_holdover_handoff.py::test_retest_does_not_double_occupy` |
| TRAP-64 | 半数留架目标与架位冲突 | 件数目标按可估计候选取上整，名单内概率过半数；架位不足只标注不阻断 | `src/platebath/holdover_handoff/service.py` | `tests/test_holdover_handoff.py::test_half_target_prefers_long_waiting_at_equal_slots` |
