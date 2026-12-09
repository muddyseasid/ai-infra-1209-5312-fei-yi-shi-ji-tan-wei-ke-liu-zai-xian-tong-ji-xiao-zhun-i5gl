# 规格契约 · `craft_fair_rank`

## 1. 模块输入输出与 DAG 依赖边界

模块间保持严格有向无环（DAG）依赖，跨子包导入只允许经过 `__init__.py`、`contracts.py` 或 `service.py`：

1. `booth_attr_bundler`：无内部业务子包依赖。接收摊位档案与游览上下文，输出带有效掩码的 `BundledBoothBatch`（`batch=1` 与带 `is_padding=True` 填充样本的 `batch=N` 提取结果逐样本精确相等）。
2. `visit_score_calib`：无内部业务子包依赖。对非填充有效槽位执行 max-shifted LogSumExp/Softmax、温度缩放校准（最小化 ECE）与自由能 OOD 拒识。
3. `fair_quota_registry`：依赖 `core.fair_state_store`。管理 WAL 门类配额版本、CAS 乐观锁及 Hamilton 最大余额法整数槽位守恒分配。
4. `closing_window_boost`：依赖 `core.fair_state_store`、`fair_quota_registry.contracts`、`fair_quota_registry.service`。执行临闭摊位 Sigmoid 倒计时提权与多规则确定性优先级仲裁。
5. `stroll_repeat_guard`：依赖 `core.fair_state_store`、`booth_attr_bundler.contracts`。维护游客曝光记忆，计算 IPS 位置纠偏与疲劳衰减因子，并安全处理空曝光/零转化分桶。
6. `craft_spacing_opt`：依赖 `booth_attr_bundler.contracts`、`visit_score_calib`、`fair_quota_registry`、`closing_window_boost`、`stroll_repeat_guard`。执行滑动窗品类打散与配额约束重排。
7. `market_rank_journal`：依赖 `core.fair_state_store` 及上述各模块公开服务门面，持久化重排不变量、安全离线指标（空正样本返回显式码）与单批/填充批一致性对账。
8. `flow_replay`（夜场客流回放）：依赖 `core.fair_state_store` 的摘要约定、`visit_score_calib` 的稳定 Softmax 与 `closing_window_boost` 的 Sigmoid 倒计时曲线（仅经包门面/既有内部纯函数复用，无反向依赖）。提供 JSONL 流式回放、SQLite WAL 检查点续跑、手持块幂等台账、不可变导览快照、晚到撤展状态迁移与自适应留档策略日志。

## 2. 核心数学公式与数值不变量

- **Hamilton 最大余额配额守恒**：给定各门类权重 $w_c$ 与总槽位数 $S$，先取向下基数 $q_c = \lfloor S \cdot w_c / \sum w \rfloor$，再按余数降序（平局按门类编码字典序）补齐剩余 $S - \sum q_c$ 个槽位，严格满足 $\sum_c \text{slots}_c = S$。
- **温度缩放与自由能 OOD 拒识**：$p_i = \text{softmax}(z / T)_i$，自由能 $E(z) = -T \cdot \text{logsumexp}(z / T)$；当 $E(z) > \tau_{\text{ood}}$ 时触发 `OOD_BOOTH_REJECTED`。
- **Batch Invariance**：任何交叉统计均显式屏蔽 `is_padding=True` 槽位且不跨样本污染特征统计量，`batch=1` 与 `batch=N`（含任意数量填充位）有效输出误差 `< 1e-6`。
- **临闭倒计时 Sigmoid 提权**：对可达摊位（`closing_in_min >= walk_min + buffer_min`），紧迫度增益 $\sigma(k \cdot (m_0 - \text{remaining}))$。

## 3. 退化与拦截原因码

| 原因码 | 触发场景 |
|---|---|
| `STALE_QUOTA_VERSION` | 配额版本推进或更新时 `expected_version` 与 WAL 当前版本冲突 |
| `OOD_BOOTH_REJECTED` | 摊位得分分布自由能超出 OOD 阈值，拒绝高置信误排 |
| `UNREACHABLE_BEFORE_CLOSING` | 步行耗时加浏览余量大于摊位闭市倒计时，无法赶到 |
| `BOOTH_CLOSED_OR_SOLDOUT` | 摊位已收摊或手工材料已售罄 |
| `EMPTY_RELEVANT_SET` | 评测集无关联正样本或曝光日志无正向点击 |
| `QUOTA_CAP_DEFERRED` | 该手作门类已达本轮 Hamilton 配额上限或滑动窗间隔受限 |
| `BOOTH_WITHDRAWN_EARLY` | 晚到的撤展记录将摊位置为 `WITHDRAWN`，后续倒计时/导览排除该摊 |
| `CHUNK_CONTENT_MISMATCH` | 同一 `(source_id, chunk_id)` 重发但内容摘要不一致，拒绝合并 |
| `FLOW_SNAPSHOT_IMMUTABLE` | 尝试 UPDATE/DELETE 已发布导览快照，SQL 触发器中止 |
| `REPLAY_INTERRUPTED` | 故障注入在检查点提交前中断窗口，续跑只重做未检查点尾部 |

## 4. 客流回放可靠性契约（`flow_replay`）

- **流式与内存上限**：JSONL 逐行解析、按 `chunk_size`（默认 100）分组，状态仅保留摊位级累加器、10 桶 ECE 充分统计量与有界快照载荷；万条回放 tracemalloc 新增峰值须 `≤ 64 MiB`（`bench` 命令与 `test_memory_peak_for_10k_replay_is_under_64_mib` 守门）。
- **续跑等价**：检查点序列化完整 Fold 状态（含校准桶和、摊位状态/客流、事件水位）。崩溃后以新服务从最后检查点续跑，最终**临闭倒计时向量**（逐摊 `closing_in_min/status/urgency`）与**客流校准分**（`calibration_score = 1 - ECE`，固定温度与等宽桶在线累加）必须与一次不间断整批运行规范摘要完全一致（`max_abs_delta = 0`）；快照指纹 `(version, published_seq, reason, snapshot_digest)` 逐版相同。
- **块幂等**：块键 `chunk_key = source_id::chunk_id`，`flow_chunks` 台账存内容 SHA-256 与 `resend_count`；相同块重发返回 `duplicate=true` 原回执，仅递增重发遥测；`flow_journal` 上对 `event_type='CHUNK_RECORDED'` 与 `(run_id, chunk_key)` 建部分唯一索引，**同一片记录市集日志只记一次**。内容摘要不同抛 `CHUNK_CONTENT_MISMATCH`（HTTP 409 / CLI 退出码 2）。
- **晚到撤展与快照不可变**：记录按到达序号 `seq` 顺序 Fold（事件时间 `ts` 只驱动倒计时时钟，naive ISO 一律按 UTC+8 解释）；`WITHDRAW` 在其到达位置立即把摊位置 `WITHDRAWN` 并发布 `WITHDRAWAL` 快照，此后倒计时为 `None`、导览顺序排除该摊。已发布快照只追加（`flow_snapshots` 上 BEFORE UPDATE/DELETE 触发器抛 `FLOW_SNAPSHOT_IMMUTABLE`），旧快照内容与摘要永不改变。
- **留档取舍并记日志**：`CheckpointPlanner` 在与块对齐的候选间隔上最小化 `overhead(I) = ceil(N/I)·cost_ema` 与 `rework(I) = w·(I/2)·proc_ema` 之和，受 `[min_interval, max_rework]` 约束，平局取更大间隔以保护导览吞吐；每次决策的候选评分、EMA、理由写入 `CHECKPOINT_POLICY` 日志。固定策略用于确定性故障演练；自适应策略的间隔/EMA 随最近一条策略日志在续跑时恢复。
- **故障演练入口**：`fault-replay` 执行「整批参考 → 指定序号崩溃 → 同 workdir 新服务续跑」双阶段（fixed + adaptive）全量断言；`fuzz` 随机化记录数/块大小/间隔/策略/故障点/撤展点重复等价与幂等断言。
