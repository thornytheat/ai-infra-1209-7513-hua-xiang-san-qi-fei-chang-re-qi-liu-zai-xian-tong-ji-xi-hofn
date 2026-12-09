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

## 容器构建与启动

```bash
docker compose up --build
```
