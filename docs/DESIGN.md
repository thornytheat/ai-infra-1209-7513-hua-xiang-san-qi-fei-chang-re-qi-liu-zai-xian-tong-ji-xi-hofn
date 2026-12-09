# 山脊滑翔伞起飞场精排与重排引擎设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：面向滑翔伞起飞调度场景的零第三方依赖 Python 3.11 后端引擎，集成了数值稳定精排、风向地形多样性打散、UTC 半开窗口风切变拦截、SQLite WAL 乐观锁策略管理与哈希链审计记录。
- 目标场景：滑翔伞飞手与起飞场安全调度员根据飞手伞翼等级、目标朝向及实时山脊气象观测，获取兼顾飞行安全、风向地形不连屏且避开风切变阵风窗口的起飞场终排单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `pilot_ctx_prep` | 伞翼等级校验、方位角换算、风速单位归一与安全上下界约束 | `CLI rerank` / `POST /api/pilot/normalize` | `src/paraglider_ridge_rank/pilot_ctx_prep/` | `tests/test_pilot_ctx_prep.py` |
| `thermal_welford_norm` | 单趟 Welford 在线方差与 Z-Score 标准化，防大偏移抵消与除零 | `POST /api/norm/welford` | `src/paraglider_ridge_rank/thermal_welford_norm/` | `tests/test_thermal_welford_norm.py` |
| `launch_safety_ranker` | 批不变安全精排、平移 LogSumExp/Softmax、Helmholtz 自由能 OOD 拒识 | `POST /api/rank/score` | `src/paraglider_ridge_rank/launch_safety_ranker/` | `tests/test_launch_safety_ranker.py` |
| `aspect_div_mixer` | 滑动窗风向/地形打散与 Hamilton 最大余额法分类配额守恒 | `POST /api/mix/aspect` | `src/paraglider_ridge_rank/aspect_div_mixer/` | `tests/test_aspect_div_mixer.py` |
| `shear_win_rerank` | UTC 半开区间 `[start, end)` 阵风切变剔除与热气流窗口衰减重排 | `POST /api/rerank/shear` | `src/paraglider_ridge_rank/shear_win_rerank/` | `tests/test_shear_win_rerank.py` |
| `ridge_policy_vault` | SQLite WAL `BEGIN IMMEDIATE` 乐观锁策略发布/回滚与缓存失效广播 | `CLI policy` / `POST /api/policy/publish` | `src/paraglider_ridge_rank/ridge_policy_vault/` | `tests/test_ridge_policy_vault.py` |
| `glider_rank_journal` | SHA-256 哈希链审计日志记录、完整性校验与原子文件导出 | `POST /api/journal/export` | `src/paraglider_ridge_rank/glider_rank_journal/` | `tests/test_glider_rank_journal.py` |
| `thermal_rank_eval` | NDCG@k、MRR、列表内多样性与空集/零命中分桶安全评测 | `CLI eval` / `POST /api/eval/metrics` | `src/paraglider_ridge_rank/thermal_rank_eval/` | `tests/test_thermal_rank_eval.py` |
| 流量回放与基准（`traffic_replay`） | 确定性高峰流量生成、回放（含重试/乱序/回滚竞争）、尾延迟与峰值内存度量及 A/B 对照 | `CLI bench` / `CLI fault-replay` / `scripts/ab_benchmark.py` | `src/paraglider_ridge_rank/traffic_replay.py` | `tests/test_traffic_replay.py` |
| 有界缓存原语（`common_caches`） | 线程安全固定容量 LRU、命中/淘汰计数，统一替换各服务的无界 dict 缓存 | 各子系统内部复用 | `src/paraglider_ridge_rank/common_caches.py` | `tests/test_bounded_caches.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 极端打分分值（±500） | 直接指数运算溢出产生 `inf` 或 `0/0` 导致 `NaN` | 减去样本内最大 logit 后执行平移 LogSumExp 与 Softmax，并用高精度 `Decimal` 核验误差 | `src/paraglider_ridge_rank/launch_safety_ranker/service.py` | `tests/test_launch_safety_ranker.py::TestLaunchSafetyRanker::test_extreme_logits_decimal_parity` |
| 大常数偏移（`1e5`）与零方差常量特征 | `E[x^2]-E[x]^2` 灾难性抵消得负方差，或常数列触发除零 | 单趟 Welford 增量归约并把稳定项 `eps` 置于开方内，零方差返回 `0.0` 与常量标记 | `src/paraglider_ridge_rank/thermal_welford_norm/service.py` | `tests/test_thermal_welford_norm.py::TestThermalWelfordNorm::test_large_offset_and_constant_vector` |
| 单条推理与混合补齐批推理不一致 | 批内 padding 位或跨样本统计量污染有效候选得分 | 严格锁定单样本统计量并在各阶段透传有效掩码，隔离无效补齐槽位 | `src/paraglider_ridge_rank/launch_safety_ranker/service.py` | `tests/test_launch_safety_ranker.py::TestLaunchSafetyRanker::test_batch1_equals_padded_batch8` |
| 分布外恶劣气象遥测误获高置信度 | 未校准分数对异常湍流或极端压差输出虚假高概率 | 温度缩放校准概率并计算 Helmholtz 自由能分数，超限立即标记 OOD 拒识 | `src/paraglider_ridge_rank/launch_safety_ranker/service.py` | `tests/test_launch_safety_ranker.py::TestLaunchSafetyRanker::test_helmholtz_ood_rejection_and_calibration` |
| 风向地形配额舍入尾差与连屏现象 | 各自取整后总数不守恒；同一风向场地连续占据前排 | 基于 `Decimal` 与 Hamilton 最大余额法分配配额保证总和守恒，再做滑动窗打散 | `src/paraglider_ridge_rank/aspect_div_mixer/service.py` | `tests/test_aspect_div_mixer.py::TestAspectDivMixer::test_hamilton_quota_conservation_and_sliding_scatter` |
| 阵风切变预警时间跨时区及区间端点重叠 | 闭区间误杀恰在预警结束时刻起飞的窗口，或重复计入重叠时段 | 统一换算至 UTC 秒级时间戳，按半开区间 `[start, end)` 判定并合并计算净阻断时长 | `src/paraglider_ridge_rank/shear_win_rerank/service.py` | `tests/test_shear_win_rerank.py::TestShearWinRerank::test_half_open_utc_and_merged_intervals` |
| 并发策略更新与下游旧缓存复用 | 陈旧版本号覆盖新规则，或换版后精排/切变重排仍命中旧缓存 | `BEGIN IMMEDIATE` 事务内校验 `expected_version` 并在提交/回滚时广播新 `config_hash` 失效下游 | `src/paraglider_ridge_rank/ridge_policy_vault/service.py` | `tests/test_ridge_policy_vault.py::TestRidgePolicyVault::test_optimistic_lock_and_cache_invalidation` |
| 数据库路径父级被普通文件阻断 | 启动即因 `OSError` 崩溃无法提供降级诊断 | 捕获路径初始化错误并自动切换 `:memory:` WAL 连接，返回显式降级状态码 | `src/paraglider_ridge_rank/ridge_wal_db.py` | `tests/test_end_to_end.py::TestEndToEndPipeline::test_unwritable_db_blocker_falls_back_cleanly` |
| 高峰混批跨飞手候选污染归约 | 多飞手同批时 Softmax/LSE 把他人 logits 计入分母，导致同飞手分数/终排与整算不一致 | 按飞手分组，组内独立 Welford 统计与 softmax/LSE 归约，padding 与他人候选严格隔离 | `src/paraglider_ridge_rank/launch_safety_ranker/service.py`、`src/paraglider_ridge_rank/pipeline.py` | `tests/test_mixed_batch_invariance.py` |
| 长时运行缓存无界增长 | 各服务 dict 缓存随唯一请求数单调膨胀，峰值内存上涨、出单变慢 | 统一替换为固定容量 LRU（默认 512），并对 Welford 统计/安全包络/区间合并做指纹记忆，命中与淘汰计数可观测 | `src/paraglider_ridge_rank/common_caches.py` | `tests/test_bounded_caches.py`、`tests/test_traffic_replay.py` |
| 同一请求重试重复记日志 | 重试追加重复审计行并错误延长哈希链 | `rank_journal.request_id` 唯一索引 + 写入前幂等查询，命中既有记录直接返回 `deduplicated=true` | `src/paraglider_ridge_rank/glider_rank_journal/service.py`、`src/paraglider_ridge_rank/ridge_wal_db.py` | `tests/test_journal_idempotency.py` |
| 风切变策略回滚与出单并发 | 失效版本排单仍被发出，或日志 config_hash 与出单依据脱节 | 出单落日志前在分发锁内校验活动 config_hash，失效抛 `STALE_POLICY_VERSION` 不发单不落日志，未受影响单按时发出 | `src/paraglider_ridge_rank/ridge_policy_vault/service.py`、`src/paraglider_ridge_rank/pipeline.py` | `tests/test_stale_dispatch_guard.py` |

## 4. 核心一致性与工程不变式
- **版本单调与配置哈希传播一致性**：每次策略发布或回滚均在 SQLite `BEGIN IMMEDIATE` 事务内递增值版本号并重算 `config_hash`，同步清理 `launch_safety_ranker`、`shear_win_rerank` 与 `glider_rank_journal` 缓存；活动版本在策略库内维护内存缓存并随每次提交/回滚刷新，出单热路径免 SQLite 往返。
- **配额守恒与批不变性**：经过 `aspect_div_mixer` 分配后，各风向/地形类别实际保留席位之和严格等于目标槽位总数（受限于可供应总数）；`batch=1` 与混合补齐 `batch=8` 对有效起飞场的打分差异严格小于 `1e-9`。多飞手混批（`run_mixed_batch`）按飞手分组独立归约，乱序与补空位不改变任一飞手的整算结果。
- **哈希链与原子导出确定性**：每条审计记录满足 `entry_hash = sha256(prev_hash || canonical_payload)`，JSON 导出通过临时文件 `flush + os.fsync + os.replace` 完成。
- **日志幂等与出单门控**：`request_id` 在审计表内唯一，重试返回既有记录且不延长哈希链；出单落日志前必须通过活动 `config_hash` 门控，失效排单不发单、不落日志，存活排单的日志哈希与出单依据严格一致。
- **缓存有界性**：所有跨请求缓存均为固定容量 LRU，常驻条目数不超过容量上限，回放流量下峰值内存不随唯一请求数增长；`cache_stats` 暴露容量、大小、命中、未命中与淘汰数。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，不依赖第三方数值库、Web 框架或外部气象网络服务。
- 当前为单机 SQLite WAL 事务模型，不涵盖跨节点分布式共识与实时雷达点云渲染。
