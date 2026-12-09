# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

## 压测与回放命令

```sh
# 高峰流量回放：输出 p50/p95/p99 尾延迟、峰值内存与各层缓存命中/淘汰
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli bench --request-count 64 --site-count 48 --repeat 3

# 风切变策略回滚与出单并发的故障竞争回放
PYTHONPATH=src python3 -m paraglider_ridge_rank.cli fault-replay --request-count 32

# A/B 对照（无界缓存基线 vs 有界 LRU），尾延迟与峰值内存各降 ≥20% 时退出码为 0
PYTHONPATH=src python3 scripts/ab_benchmark.py
```
