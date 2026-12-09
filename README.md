> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 山脊滑翔伞起飞场精排与风向打散及热气流窗口重排引擎 (`paraglider_ridge_rank`)

面向山脊与越野滑翔伞飞手及场地调度台的纯 Python 3.11 标准库后端排序与重排服务。系统基于飞手伞翼认证等级（`EN-A` / `EN-B` / `EN-C` / `EN-D`）、候选起飞场气象遥测、单趟 Welford 特征标准化、批不变安全精排（含 ±500 平移 LogSumExp/Softmax 稳定计算与 Helmholtz 自由能 OOD 拒识）、山脊风向与地形滑动窗打散（配合 Hamilton 最大余额法配额守恒）、UTC 半开区间 `[start, end)` 风切变/阵风预警窗剔除、SQLite WAL `BEGIN IMMEDIATE` 乐观锁策略发布与缓存失效传播、SHA-256 哈希链审计日志以及空集安全离线评测指标，生成可验证的飞场终排单。

## 核心子系统

1. `pilot_ctx_prep`：飞手伞翼等级（`EN-A`..`EN-D`）、起飞朝向方位角与多单位风速边界规整。
2. `thermal_welford_norm`：基于单趟 Welford 在线算法的气象特征均值/方差/Z-Score 标准化，处理 `1e5` 量级大常数偏移与零方差常量向量。
3. `launch_safety_ranker`：批不变候选打分、`±500` 平移 LogSumExp/Softmax 稳健算子、Helmholtz 自由能分布外（OOD）拒识及配置哈希缓存。
4. `aspect_div_mixer`：山脊风向与地形类型滑动窗打散（抑制同朝向连续刷屏）与 Hamilton 最大余额法分类配额守恒分配。
5. `shear_win_rerank`：UTC 半开区间 `[start, end)` 风切变/阵风预警窗口拦截、热气流上升率时间衰减重排及配置哈希缓存。
6. `ridge_policy_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观版本锁的风向配额与切变规则发布/回滚库，变更时更新 `config_hash` 并联动失效下游缓存。
7. `glider_rank_journal`：SHA-256 哈希链防篡改排位审计日志、配置哈希查询缓存与临时文件 `fsync` + `os.replace` 原子 JSON 导出。
8. `thermal_rank_eval`：离线排序评测（`NDCG@k`、`MRR`、列表内多样性 ILD、最大连屏长度）及零命中/空相关集安全处理。

## 快速运行

仅依赖 Python 3.11 标准库，无需安装任何第三方运行时包。

```bash
# 运行完整单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行端到端演示（正常调度链路）
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli demo

# 运行退化与风切变剔除场景（含不可写路径内存降级）
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli degraded

# 执行指定请求重排
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli rerank --rating EN-B --orientation NE --wind-speed 6.5

# 发布/查看策略版本
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli policy show

# 运行离线评测套件
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli eval

# 回放高峰流量，量化尾延迟/峰值内存与有界缓存命中（确定性流量，可重复回放）
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli bench --request-count 64 --site-count 48 --repeat 3

# 回放风切变策略回滚与出单并发的故障竞争，校验失效拦截与日志对齐
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli fault-replay --request-count 32

# A/B 对照：无界缓存基线 vs 有界 LRU，输出尾延迟/峰值内存降幅是否达标（各 ≥20%）
PYTHONPATH=src python3 scripts/ab_benchmark.py

# 启动 HTTP 服务（默认监听 0.0.0.0:8000，容器映射 20013:8000）
PYTHONPATH=src python3 -m paraglider_ridge_rank.server --host 0.0.0.0 --port 8000
```

## HTTP 接口清单

- `GET /healthz`：服务健康检查与当前生效策略版本、配置哈希及数据库运行模式。
- `GET /routes`：返回已注册 HTTP 路由清单。
- `POST /api/pilot/normalize`：规范化飞手伞翼等级、起飞方位角与风速上限。
- `POST /api/norm/welford`：执行单趟 Welford 气象特征标准化。
- `POST /api/rank/score`：执行批不变精排打分与 Helmholtz OOD 拒识。
- `POST /api/mix/aspect`：执行风向/地形滑动窗打散与 Hamilton 最大余额配额分配。
- `POST /api/rerank/shear`：执行 UTC 半开区间风切变窗口拦截与热气流衰减重排。
- `GET /api/policy/current`、`POST /api/policy/publish`、`POST /api/policy/rollback`：策略查询、乐观锁发布与版本回滚。
- `GET /api/journal/entries`、`POST /api/journal/verify`、`POST /api/journal/export`：哈希链日志查询、篡改核验与原子 JSON 导出。
- `POST /api/eval/metrics`：运行离线排序与多样性指标评测。
- `POST /api/pipeline/rerank`：串联全流程生成飞场终排单并写入审计日志。
- `POST /api/pipeline/mixed-batch`：多飞手乱序/补位混批，按飞手分组独立归约，分数与终排与整算一致；回滚竞争下失效单在 `stale_requests` 中返回且不发单、不落日志。

## 高峰混批与并发一致性保证

- **批不变（整算等价）**：`launch_safety_ranker` 的 Softmax/LogSumExp 归约严格限定在单个飞手的有效候选上；`run_mixed_batch` 按飞手分组，各自独立做 Welford 标准化与概率归约，padding 槽位与其他飞手候选不参与。不同等级飞手乱序分批、补空位时，有效候选的 `raw_logit`/`calibrated_prob`/`helmholtz_energy` 与 `batch=1` 整算差值 `< 1e-9`。
- **有界内存**：精排、切变重排、Welford 统计、安全包络、审计摘要全部使用容量受限的 LRU（默认 512），峰值内存不再随唯一请求数增长；缓存命中/淘汰计数通过各服务 `cache_stats` 与 bench 报告暴露。
- **日志幂等**：审计表对 `request_id` 建唯一索引，同一单重试命中既有记录直接返回（`deduplicated=true`），不追加行、不延长哈希链。
- **回滚出单门控**：出单落日志前在锁内校验 `config_hash` 仍为活动版本；风切变策略回滚导致失效的排单抛 `STALE_POLICY_VERSION`（HTTP 409），既不发单也不记日志，未受影响的排单按时发出，日志 `config_hash` 与出单依据严格一致。

## 容器构建与启动

```bash
docker compose up --build
```
