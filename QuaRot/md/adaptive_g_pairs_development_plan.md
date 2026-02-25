# OBR Adaptive G Pairs 开发计划（架构审阅合并版，仅计划不改代码）

## 0. 文档状态
- 状态: Planning Only
- 范围: 只定义开发方案、验收标准、风险控制，不做代码实现。
- 目标: 在约 2.5 个月窗口内，优先保证“可跑通、可复现、可消融、可回滚”。

## 1. 当前代码基线（已核对）
- 入口: `QuaRot/main.py`
- OBR 主流程: `QuaRot/obr_utils.py` -> `obr_fwrd()` -> `OBR_Wrapper.optimal_brain_restoration()`
- 当前补偿粒度: per-row（`for c in range(self.rows)`）
- 输入侧矩阵 `H`: `OBR_Wrapper.add_batch()` 统计（本方案不改）
- CLI 参数入口: `QuaRot/utils.py` -> `parser_gen()`

## 2. 核心结论（架构侧）
- 新增成本的主因是 `backward + 双矩阵并存 + artifacts I/O`，不是简单“G 比 H 更重”。
- 第一版默认必须走离线 `preprocess -> groups artifacts`，主链路只 `load_groups`。
- 数值稳定目标是“被使用的 2x2 子块可分解”，不做全局重型 PSD 修复。
- Bmax=2 是预算换稳定的明确 trade-off，不是算法缺陷。

## 3. 双交付线（A/B）与阻塞规则

### 3.1 A 线（主交付线，必须按期完成）
1. offline preprocess 产 `groups.json`
2. `load_groups` 严格校验并加载
3. pair 白化/映回真实注入 OBR quant 补偿
4. 自动刹车回退（pair -> singleton）
5. DoD 单测与最小集成测试

### 3.2 B 线（研究增益线，不得阻塞 A 线）
1. online estimate
2. shared partition
3. 扩展层覆盖
4. 可视化与更细统计

### 3.3 阻塞规则（硬约束）
- B 线失败不得影响 A 线合入。
- 任何需要额外算力/显存的增强，默认关闭。

## 4. MVP 默认配置（硬约束）
- `adaptive_g_mode=offline`（默认）
- `adaptive_g_topk=2`
- `adaptive_g_layers` 默认仅关键层（如 q/k 投影）
- `adaptive_g_token_sample` 与 `adaptive_g_max_batches` 有明确上限
- `adaptive_g_edge_threshold` 默认启用（低权重不配对）
- `adaptive_g_shared_partition=off`（第一版最小改动）
- 任何偏离默认值的运行必须写入 artifacts `meta` 并在日志开头打印“最终生效参数”。

### 4.1 硬上限参数（默认值与保护阈值）
以下阈值用于防误用与防跑飞，第一版实现必须内置检查。

- `--adaptive_g_token_sample` 默认 `256`，允许范围 `[1, 1024]`
- `--adaptive_g_max_batches` 默认 `8`，允许范围 `[1, 64]`
- `--adaptive_g_max_layers` 默认 `8`，允许范围 `[1, 32]`
- `--adaptive_g_max_cout` 默认 `18192`，超过则拒绝启用 adaptive 分支
- `--adaptive_g_max_pairs_per_layer` 默认 `4096`（即 `C_out//2` 的硬上限再取 `min`）
- `--adaptive_g_max_json_mb` 默认 `64`（groups JSON 单文件上限）
- `--adaptive_g_edge_threshold` 默认 `0.05`，允许范围 `[0.0, 1.0]`
- `--adaptive_g_fallback_norm_ratio` 默认 `3.0`，允许范围 `[1.0, 20.0]`

超出范围时的默认行为：`fail-fast`（报错退出），不静默截断。

## 5. 架构与模块边界
- 新增文件: `QuaRot/adaptive_g_pairs.py`
- 职责:
1. G 估计
2. 相关矩阵归一化
3. 候选边构建
4. 贪心匹配
5. groups 保存/加载
6. pair 白化补偿执行

- 现有文件改动:
1. `QuaRot/utils.py`: 新增参数
2. `QuaRot/obr_utils.py`: groups 调度与 pair 注入分支

## 6. 关键设计细则

### 6.1 Online estimate 风险控制
- 风险源: 估计 G 的瓶颈在 backward，不在 `δ^Tδ` 本身。
- 约束:
1. online 仅调试用途
2. 必须显式开启（非默认）
3. 必须同时提供上限参数（如 `max_batches`）
4. 日志头打印红线参数（layers/token_sample/max_batches）

### 6.2 AMP/GradScaler 统计口径
- 必须明确并落盘:
1. `amp_mode`（fp32/bf16/fp16）
2. 是否使用 GradScaler
3. 若使用 scaler，统计前需 unscale（或强制 bf16_no_scaler）
- 否则 `edge_threshold/eps/fallback` 阈值不可比。

### 6.3 GPU 优先的候选边构建
- 不强依赖“完整 C_abs 在 CPU 构建”。
- 推荐: 在 GPU 端做归一化与 `topk`，仅将最终 edges/groups 落盘到 CPU JSON。

### 6.4 `load_groups` 校验（必须严格）
- schema/version 校验
- meta 严格匹配（默认拒绝不匹配）
- 结构一致性校验:
1. 所有 pair 满足 `0 <= i < j < C_out`
2. pair 端点不重复
3. `pairs + singletons` 无重复并覆盖全集
- override 必须显式 flag，并逐项打印不匹配字段。

### 6.4.1 校验失败时的行为（必须写死）
- 默认行为：`直接报错退出`（不自动回退）。
- 可选行为：仅当显式设置 `--allow_groups_mismatch` 时，才允许拒绝加载 groups 并回退到 baseline（等价关闭 adaptive）。
- 回退日志要求（必须）：打印
1. 失败类型（schema/meta/structure/size）
2. 不匹配字段列表
3. 回退动作（`disable_adaptive_g_pairs`）
4. 运行继续的原因（`allow_groups_mismatch=true`）

### 6.5 artifacts 安全姿态
- 默认仅 JSON（`schema + version + whitelist`）。
- 默认禁用 `pt/pth`（pickle 风险）。
- 防结构炸弹:
1. 限制最大层数/最大数组长度/最大文件尺寸
2. 限制嵌套深度与字段白名单

### 6.6 复现绑定信息（meta 必须补齐）
- 模型: `base_model_id`, `revision/hash`
- tokenizer: `tokenizer_name`, `tokenizer_revision/hash`
- 数据: `calib_data_id`, `calib_snapshot_path_or_id`, `tokenized_input_ids_hash`
- 统计口径: `loss_type`, `amp_mode`, `grad_scaler_mode`, `seed`
- 超参: `topk`, `edge_threshold`, `eps_*`, `eps_mode`, `fallback_norm_ratio`

### 6.7 确定性规则（跨节点一致）
- 随机种子必须同时设置并落盘：Python、NumPy、PyTorch（CPU/CUDA）。
- 设置 deterministic 算子开关并记录：
1. `torch.use_deterministic_algorithms(True)`
2. `torch.backends.cudnn.deterministic=True`
3. `torch.backends.cudnn.benchmark=False`
- `topk` tie-break 规则固定：
1. 边权 `w` 降序
2. `i` 升序
3. `j` 升序
- 贪心匹配 tie-break 规则固定：
1. 按上述稳定排序后的边序遍历
2. pair 内索引升序
3. pair 列表按 `(i,j)` 升序
4. singleton 按索引升序追加
- 同一输入与同一 seed 下，groups 结果必须结构一致；如要求 bitwise 一致需在运行配置中明确声明。

### 6.8 HPC 落盘与离线环境约束
- artifacts 默认落盘到 `SCRATCH`，禁止默认写 `HOME/WORK`。
- 路径模板（建议实现为默认值）：
`$SCRATCH/obr_runs/{project}/{exp_name}/{timestamp}/`
- 同时约束缓存目录到 `SCRATCH`：
1. `HF_HOME`
2. `TRANSFORMERS_CACHE`
3. `HF_DATASETS_CACHE`
4. `TMPDIR`（或平台等价变量）
- 若 `SCRATCH` 不可用，默认报错退出；仅显式 `--allow_non_scratch_output` 才允许继续，并打印强警告。

## 7. 数值稳定与回退策略
- 仅对子块处理:
1. `G = (G + G^T)/2`
2. 对 pair 的 `G_B` 加 jitter 后 Cholesky
3. 失败则 2x2 eig-clip 后重试
4. 仍失败回退 singleton

- 自动刹车（至少一项）:
1. 监控 `||ΔW_B||_F` 或 `||ΔW_B||_F/(||W_B||_F+tiny)`
2. 超阈值立即 pair -> singleton
3. 记录 `(layer, i, j)` 具体坏 pair id

## 8. 算法可扩展性要求
- 第一版固定 `Bmax=2`。
- 实现形态要求: 不把 pair 逻辑硬编码成散乱 if-else；应保持 group 执行器接口，便于未来扩展 `Bmax>2`。

## 9. 测试与验收（DoD）

### 9.1 必做测试
1. `G_B = I` 退化测试（pair 退化接近 per-row）
2. 2x2 解析对照单测（直接 block 解 vs 白化-行求解-映回）
3. 工程差分验收（pair 开启 vs 强制对角 G，结果必须非零差异且趋势合理）
4. 最小集成三场景:
- baseline（关）
- online（仅调试）
- offline load_groups（默认）

### 9.2 日志与监控
- 每层至少输出:
1. `pairs_cnt`, `singletons_cnt`
2. `chol_fail_cnt`, `eig_clip_cnt`, `fallback_cnt`
3. `max/p90/p99` 的映回指标
4. fallback 具体 pair id 列表（可截断）

## 10. 主要风险与应对
- P0 风险: 数学注入不生效
- 应对: 2x2 解析对照 + 工程差分验收

- P1 风险: online 导致 OOM/极慢
- 应对: offline 默认 + online 显式双开关 + 参数上限

- P2 风险: artifacts 误用导致不可复现
- 应对: meta 严格匹配默认拒绝 + tokenizer/data snapshot/hash 绑定

- P3 风险: 映回放大导致抖动/NaN
- 应对: 子块级 jitter/clip/fallback + 指标驱动回退 + 记录坏 pair id

## 11. 开发优先级清单

### P0（必须做）
1. `load_groups` 结构校验 + meta 严格校验默认拒绝
2. 2x2 解析对照单测 + 工程差分验收
3. online 模式强约束（显式开启 + 参数上限 + 日志头打印）

### P1（强烈建议）
1. GPU 端完成 topk/候选边构建，仅落盘 groups
2. meta 增补 tokenizer 绑定与本地数据快照信息

### P2（有余力再做）
1. 记录负相关比例、fallback 的 pair id 明细
2. 扩展可解释性统计与论文证据链

## 12. 回滚策略
- 运行时回滚: 关闭 `--adaptive_g_pairs`
- 策略回滚: `online -> offline`, `shared_partition on -> off`
- 局部回滚: 高风险 pair 自动退化 singleton

## 13. CLI 最终参数表（实现对齐基准）
- `--adaptive_g_pairs`：启用 adaptive G pairs（bool，默认 `false`）
- `--adaptive_g_mode`：`offline|online`（默认 `offline`）
- `--adaptive_g_load_groups`：加载 groups JSON 路径
- `--adaptive_g_save_groups`：保存 groups JSON 路径
- `--allow_groups_mismatch`：groups 校验失败时允许回退 baseline（默认 `false`）
- `--adaptive_g_topk`：每行 top-k 邻居（默认 `2`）
- `--adaptive_g_edge_threshold`：最小边权阈值（默认 `0.05`）
- `--adaptive_g_token_sample`：每 batch token 抽样上限（默认 `256`）
- `--adaptive_g_max_batches`：估计阶段 batch 上限（默认 `8`）
- `--adaptive_g_layers`：启用层白名单（默认仅 q/k 关键层）
- `--adaptive_g_max_layers`：最大启用层数（默认 `8`）
- `--adaptive_g_max_cout`：允许的单层最大 `C_out`（默认 `18192`）
- `--adaptive_g_max_pairs_per_layer`：单层最大 pair 数（默认 `4096`）
- `--adaptive_g_max_json_mb`：groups JSON 大小上限（默认 `64`）
- `--adaptive_g_eps_est`：G 估计 jitter（默认 `1e-4`）
- `--adaptive_g_eps_chol`：子块 Cholesky jitter（默认 `1e-4`）
- `--adaptive_g_eps_clip`：2x2 特征值裁剪下限（默认 `1e-4`）
- `--adaptive_g_fallback_norm_ratio`：自动刹车阈值（默认 `3.0`）
- `--adaptive_g_shared_partition`：pair 内共享 E/R（`on|off`，默认 `off`）
- `--allow_non_scratch_output`：允许非 SCRATCH 路径输出（默认 `false`）
