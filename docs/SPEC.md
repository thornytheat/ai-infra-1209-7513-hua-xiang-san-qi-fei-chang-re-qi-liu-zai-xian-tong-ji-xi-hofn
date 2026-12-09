# 技术规格与数据契约 (`SPEC`)

## 1. 模块依赖拓扑（严格有向无环图）

- `pilot_ctx_prep`：无上游子包依赖（叶子模块）。
- `thermal_welford_norm`：无上游子包依赖（叶子模块）。
- `launch_safety_ranker`：仅依赖 `pilot_ctx_prep.contracts`、`thermal_welford_norm.contracts`。
- `aspect_div_mixer`：仅依赖 `launch_safety_ranker.contracts`。
- `shear_win_rerank`：仅依赖 `aspect_div_mixer.contracts`。
- `glider_rank_journal`：仅依赖 `shear_win_rerank.contracts`。
- `ridge_policy_vault`：依赖 `ridge_wal_db` 及 `launch_safety_ranker.service`、`shear_win_rerank.service`、`glider_rank_journal.service` 的公开缓存失效接口。
- `thermal_rank_eval`：无上游子包依赖（叶子模块）。
- 顶层 `pipeline.py` / `cli.py` / `server.py` 串联各模块公开门面。

## 2. 数据结构与单位约定

| 字段 | 类型 | 单位 / 约束 | 异常与退化处理 |
|---|---|---|---|
| `wing_rating` | `str` | `EN-A` / `EN-B` / `EN-C` / `EN-D` | 支持大小写、全角及空格归一；非法等级报 `INVALID_WING_RATING` |
| `target_azimuth_deg` | `float` | `[0.0, 360.0)` 度 | 支持罗盘方位名（`N`..`NNW`）转换与模 360 归一 |
| `wind_speed_ms` | `float` | `>= 0.0` m/s | 自动将 `km/h`（`/3.6`）与 `kt`（`*0.514444`）换算为 `m/s` |
| `launch_slot_utc` | `str` | ISO-8601 UTC / 带偏移字符串 | 统一换算为 UTC Unix 秒；缺失或无法解析标记 `INVALID_TIMESTAMP` |
| `shear_intervals` | `list[tuple]` | 半开区间 `[start_utc, end_utc)` | 若 `start >= end` 判定为退化空区间并告警；重叠区间先合并后判定 |
| `valid_mask` | `list[int]` | `0` 或 `1` | `0` 表示补齐占位候选，严禁参与统计归约、LogSumExp 与自由能计算 |

## 3. 核心数学公式与数值容限

1. **单趟 Welford 方差与标准化**：
   $$\delta_n = x_n - \mu_{n-1}, \quad \mu_n = \mu_{n-1} + \frac{\delta_n}{n}, \quad M_{2,n} = M_{2,n-1} + \delta_n (x_n - \mu_n)$$
   $$\sigma^2 = \frac{M_{2,n}}{n} \text{ (ddof=0)}, \quad z = \begin{cases} 0.0, & \sigma^2 \le \varepsilon_{\text{floor}} \\ \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}, & \text{otherwise} \end{cases}$$
   在 `1e5` 量级大常数偏移加 `1e-3` 微扰输入下，输出无 `NaN/Inf` 且常量向量返回精确 `0.0`。

2. **平移 LogSumExp 与温度校准 Softmax**：
   $$\text{LSE}(z, T) = m + \ln \sum_{i \in \text{valid}} \exp\left(\frac{z_i}{T} - m\right), \quad m = \max_{i \in \text{valid}} \frac{z_i}{T}$$
   在 `logits = ±500` 极端输入下，与 50 位 `Decimal` 参考基线的最大绝对误差 `< 1e-6`。

3. **Helmholtz 自由能 OOD 判定**：
   $$E(x) = -T \cdot \text{LSE}(z(x), T)$$
   当 $E(x) > \tau_{\text{ood}}$ 或特征绝对 Z 分数越界时，触发 `OOD_ENERGY_REJECTED` 拒识标记。

4. **Hamilton 最大余额法配额守恒**：
   对目标槽位数 $K$ 与类别权重 $w_c$，先计算精确配额 $q_c = K \cdot \frac{w_c}{\sum w}$，下界截断得基础配额 $b_c = \lfloor q_c \rfloor$（受最小/最大配额与可用数约束），按余数 $r_c = q_c - b_c$ 降序（同余数按类别字典序稳定决胜）补齐剩余槽位，保证 $\sum_c a_c = K$。

5. **批不变性容限**：
   同一飞手与候选起飞场集合在 `batch=1` 与混合有效长度 `batch=8`（带 `valid_mask` 填充）下，所有有效候选的打分、自由能与校准概率差值绝对值 `< 1e-9`。多飞手混批（`run_mixed_batch`）按 `pilot_assignments` 分组，各组独立拟合 Welford 统计并独立做 softmax/LSE 归约；不同伞翼等级飞手乱序分批或补空位（padding 行 `assignment=-1` 或 `valid_mask=0`）时，任一飞手有效候选的分数与终排与其单独整算结果一致（容限 `< 1e-9`）。

6. **离线评测空集状态码**：
   - `OK`：正常计算 `NDCG@k`、`MRR`、`ILD` 及最大同向连屏长度 `max_aspect_run`。
   - `EMPTY_PREDICTIONS`：候选预测为空列表。
   - `EMPTY_RELEVANT_SET`：当前查询无任何相关合格起飞场。
   - `ZERO_HIT_BUCKET`：预测非空且存在相关场，但命中数为 0。

## 4. 退化原因码表

- `OK`：正常通过。
- `WING_RATING_EXCEEDED`：风速或风向偏差超出当前伞翼等级安全上界。
- `CONSTANT_FEATURE_GUARD`：特征向量零方差保护触发。
- `OOD_ENERGY_REJECTED`：Helmholtz 自由能高于分布外拒识阈值。
- `SHEAR_WINDOW_EXCLUDED`：起飞时刻落入 `[start, end)` 风切变/阵风预警半开区间。
- `THERMAL_EXPIRED`：热气流有效窗口已过或衰减系数低于最小保留阈值。
- `STALE_POLICY_VERSION`：乐观锁版本号过期冲突，或出单落日志前校验发现排单依据的 `config_hash` 已非活动版本（风切变策略回滚竞争）。失效排单不发出、不写审计日志，HTTP 层返回 409；未受影响（哈希仍活动）的排单按时发出。
- `DB_DEGRADED_MEMORY`：持久化数据库路径不可写，降级为内存模式。

## 5. 工程运行不变式

- **审计日志幂等**：`rank_journal.request_id` 建唯一索引；同一 `request_id` 重试命中既有记录后直接返回（`deduplicated=true`），不追加行、不延长 SHA-256 哈希链。写入在 `BEGIN IMMEDIATE` 事务内复检并以唯一约束兜底，高并发同单重试恰好落一行。
- **缓存有界性**：跨请求缓存（精排、切变重排、区间合并、Welford 统计、安全包络、审计摘要、整链路阶段、飞手规整）统一为容量受限 LRU（默认 512），常驻条目不超过容量；各服务 `cache_stats` 暴露容量/大小/命中/未命中/淘汰。策略发布或回滚清空受配置影响的缓存。
- **回放性能目标**：相同流量热回放相对冷算，尾延迟（p99）与峰值内存各下降至少 20%（`scripts/ab_benchmark.py` 量化，延迟测量关闭 tracemalloc 并取每请求多次热回放最小值以消除调度噪声）。
