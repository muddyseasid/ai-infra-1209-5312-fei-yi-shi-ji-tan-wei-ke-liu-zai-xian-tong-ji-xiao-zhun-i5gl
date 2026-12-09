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

客流回放可靠性快速核验（纯标准库，秒级完成）：

```sh
# 万条回放新增峰值内存（上限 64 MiB）
PYTHONPATH=src python3 -m craft_fair_rank.cli bench
# 中断续跑等价 + 块重发只记一次 + 晚到撤展/旧快照冻结 + 留档日志
PYTHONPATH=src python3 -m craft_fair_rank.cli fault-replay
# 随机故障/重发/撤展对抗（默认 24 试验）
PYTHONPATH=src python3 -m craft_fair_rank.cli fuzz --trials 24
# 回放自带万条夹具（run 是 replay 的别名）
PYTHONPATH=src python3 -m craft_fair_rank.cli run \
  --source sample_data/flow_records_10k.jsonl --workdir /tmp/flow-replay
```

不设置 `PYTHONPATH` 时也可直接 `python3 -m pytest -q`（仓库根 `conftest.py` 会把 `src/` 加入路径）。
