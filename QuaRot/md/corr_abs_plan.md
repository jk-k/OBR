# 开发计划：adaptive_g_pairs online 阶段落盘 `corr_abs` 张量

## 1. 需求与边界

## 1.1 目标
- 在 `adaptive_g_mode=online` 的统计流程中，为每个被选中的 `layer/module` 落盘 `corr_abs=|corr|`。
- `diag` 默认保持为 1（用于可视化/分析），不复用匹配分支中被置零的对角线。
- 落盘默认 `float16`，并支持 `float32` 可选。
- 默认行为不变：未开启保存开关时，不新增落盘、不增加显存峰值、不改变 `groups.json` 生成与 `meta` 校验语义。

## 1.2 约束
- CINECA 离线环境：输出默认写入 `$SCRATCH`，并沿用现有 `enforce_scratch_path` / `--allow_non_scratch_output` 规则。
- 保存失败默认 `warning + continue`，不影响 `ppl_eval` 主路径；提供可选 strict 模式可失败即中断。
- 统计结束后“每个 module 立即保存”，避免内存累计。
- 运行前必须打印“预计总写盘量”（按选中模块与 `dtype/subsample` 估算）。
- 运行前必须做输出目录剩余空间/配额检查（至少 `df -h` 级提示；可配置阈值触发拒跑）。

## 1.3 当前代码落点（基于现有实现）
- CLI 参数入口：`utils.py:parser_gen()`
- 参数合法性：`adaptive_g_pairs.py:validate_adaptive_args()`
- SCRATCH 约束：`adaptive_g_pairs.py:enforce_scratch_path()`
- online 主流程：`adaptive_g_pairs.py:generate_online_groups_from_model_or_raise()`
- 由协方差生成分组：`adaptive_g_pairs.py:estimate_layer_groups_from_cov()`
- groups 输出：`adaptive_g_pairs.py:AdaptiveGPairsRuntime.maybe_save_generated()` + `save_groups()`

## 2. 落盘组织方案对比

## 2.1 方案 A（推荐）：每个 module 一个 `.pt`
- 路径：`$SCRATCH/adaptive_g/corr_abs/<save_name>/<timestamp>/<layer_key>.pt`
- 文件数：Llama-2-7B 全量约 224 个。
- 优点：
  - 完全满足“module 结束即写盘”，无需缓存同层 7 个矩阵。
  - 读取粒度细，后处理可按模块并行。
  - 不同 `C_out` 形状天然兼容（每文件自描述）。
  - 失败隔离好：单文件写失败不影响其他模块。
- 缺点：
  - 文件数量较多，元数据 IOPS 压力高于方案 B。

## 2.2 方案 B：每层一个 `.pt`（dict: `{layer_key: tensor}`）
- 路径：`$SCRATCH/adaptive_g/corr_abs/<save_name>/<timestamp>/layer_<L>.pt`
- 文件数：约 32 个。
- 优点：
  - 文件数量少，目录元数据压力更低。
  - 按层分析时一次读取更方便。
- 缺点：
  - 需在内存中暂存该层多个 module 再统一写盘，不完全符合“module 立即写盘”。
  - 单文件更大，单次失败影响整层。
  - 需额外处理层切换 flush 逻辑，改动更复杂。

## 2.3 推荐结论
- 默认采用 **方案 A**。
- 原因：更符合当前 `generate_online_groups_from_model_or_raise()` 的模块级循环结构与“立即保存”要求，且对显存/CPU 内存最稳妥。
- 关于“MLP 全保存”：可支持，但仅在护栏开启前提下执行（写盘量预估 + 空间检查 + strict 可选 fail-fast + 每文件耗时/大小日志 + manifest 完整性校验）。
- 扩展建议：后续可增加可选 `--adaptive_g_corr_abs_pack_by_layer`（默认关）作为二期优化，不纳入本次最小改动范围。

## 3. CLI 与配置设计

## 3.1 新增参数（`utils.py:parser_gen`）
- `--adaptive_g_save_corr_abs`（`str`, default `None`）
  - `None`：关闭保存（保持现有默认行为）。
  - 非空：视为输出根目录或目标目录；实际写入 `.../<save_name>/<timestamp>/...`。
- `--adaptive_g_corr_abs_dtype`（`{float16,float32}`, default `float16`）
- `--adaptive_g_corr_abs_diag_mode`（`{keep_one,keep_raw}`, default `keep_one`）
  - `keep_one`：保存前强制 `diag=1`。
  - `keep_raw`：保留计算所得对角线值（通常接近 1）。
- `--adaptive_g_corr_abs_subsample`（`int`, default `0`）
  - `0`：不采样，保存全矩阵。
  - `>0`：随机采样指定 channel 数，保存子矩阵。
- `--adaptive_g_corr_abs_strict_io`（`store_true`, default `False`）
  - `False`：保存失败仅告警并继续。
  - `True`：保存失败直接 `raise`。
- `--adaptive_g_corr_abs_min_free_gb`（`float`, default `0`）
  - `0`：仅打印空间信息，不做阈值拒跑。
  - `>0`：若输出目录所在文件系统可用空间小于该阈值，运行前直接拒绝。

## 3.2 与现有 whitelist / max_layers 关系
- 不新增独立 whitelist，直接复用当前 `adaptive_g_layers` + `adaptive_g_max_layers` 筛选结果（即仅对在线实际统计到的模块落盘）。

## 3.3 与 `groups meta` 校验关系
- `groups.json` 的 `meta` 严格匹配逻辑保持不变（`load_groups()`/`effective_meta()` 不改语义）。
- `corr_abs` 文件内可保存附带 `meta`（仅用于分析追溯），但 **不参与** `groups` mismatch 判定。

## 3.4 路径规则
- 若 `--adaptive_g_save_corr_abs` 为空：不创建任何 `corr_abs` 目录。
- 若非空：
  - 优先拼出最终目录并对最终路径调用 `enforce_scratch_path()`。
  - 默认要求在 `$SCRATCH` 下；仅 `--allow_non_scratch_output` 允许非 SCRATCH。
- 默认建议目录：`$SCRATCH/adaptive_g/corr_abs/<save_name>/<timestamp>/`。

## 4. 代码修改点清单（文件 + 函数 + 伪代码）

## P0-1. 参数与校验
- 文件：`utils.py`
- 函数：`parser_gen()`
- 改动：增加第 3 节参数。

- 文件：`adaptive_g_pairs.py`
- 函数：`validate_adaptive_args(args)`
- 改动：
  - 校验 `adaptive_g_corr_abs_dtype`、`adaptive_g_corr_abs_diag_mode`。
  - 校验 `adaptive_g_corr_abs_subsample` 范围（建议 `0..adaptive_g_max_cout`）。

## P0-2. 新增 corr_abs 输出路径与保存工具
- 文件：`adaptive_g_pairs.py`
- 新增函数：
  - `default_corr_abs_output_dir(args) -> str`
  - `sanitize_layer_key_for_filename(layer_key: str) -> str`
  - `build_corr_abs_payload(...) -> dict`
  - `save_corr_abs_tensor(path: str, payload: dict, args) -> None`

- 伪代码：
```python
if args.adaptive_g_save_corr_abs is None:
    corr_abs_writer = None
else:
    out_dir = resolve_out_dir(args)  # default to $SCRATCH/adaptive_g/corr_abs/...
    enforce_scratch_path(out_dir, args)
    os.makedirs(out_dir, exist_ok=True)
```

## P0-3. 在 online 模块循环内复用同源 `corr_abs` 并即时落盘
- 文件：`adaptive_g_pairs.py`
- 函数：`generate_online_groups_from_model_or_raise(model, args)`
- 改动策略：
  - 现状是先得到 `cov` 后调用 `estimate_layer_groups_from_cov(cov, args)`，该函数内部会构造 `corr_abs` 并把 `diag` 置 0 做匹配。
  - 为避免复用“被修改”的矩阵，新增“共享构建逻辑”函数（建议拆分）：
    - `compute_corr_abs_from_cov(cov, args) -> corr_abs_for_save`
    - `estimate_layer_groups_from_corr_abs(corr_abs, args) -> entry`（内部 clone 后置零 diag 用于 topk）
  - 流程变为：
    1. `corr_abs = compute_corr_abs_from_cov(cov, args)`（diag 原始/可 keep_one）
    2. 若开启保存：`corr_to_save = maybe_subsample(corr_abs).detach().cpu().to(dtype)`，立即 `torch.save`
    3. `entry = estimate_layer_groups_from_corr_abs(corr_abs, args)`（匹配分支内部置零 diag，不污染保存分支）

- 伪代码：
```python
corr_abs = compute_corr_abs_from_cov(cov, args)  # diag untouched here
if save_enabled:
    corr_save = corr_abs
    if args.adaptive_g_corr_abs_diag_mode == "keep_one":
        corr_save = corr_save.clone(); corr_save[diag, diag] = 1.0
    if args.adaptive_g_corr_abs_subsample > 0:
        idx = randperm(C_out, seed=args.seed + layer_idx)[:subsample]
        corr_save = corr_save.index_select(0, idx).index_select(1, idx)
    payload = {
      "tensor": corr_save.detach().cpu().to(target_dtype),
      "meta": {...},
    }
    try: torch.save(payload, path)
    except Exception: warn_or_raise_by_strict_mode()
entry = estimate_layer_groups_from_corr_abs(corr_abs, args)  # uses zero-diag clone
```

## P0-4. 日志与健壮性
- 文件：`adaptive_g_pairs.py`
- 函数：`generate_online_groups_from_model_or_raise()`
- 改动：
  - INFO 日志：`layer_key`、输出路径、shape、dtype、单文件大小、写盘耗时。
  - 可选 debug 统计（建议新增 `--adaptive_g_corr_abs_debug_stats`，默认关）：min/max/p50/p95/p99、NaN/Inf 计数。
  - NaN/Inf 防护：
    - 计算后 `torch.isfinite(corr_abs).all()`；异常时按 strict 策略处理。
  - 张量大小守卫（新增轻量上限参数可选，默认不限制）：避免异常大矩阵导致 IO 风险。

## P0-5. 清单文件（必须）
- 文件：`adaptive_g_pairs.py`
- 内容：在输出目录写 `manifest.json`，记录：
  - run 级信息：`save_name`、`timestamp`、`base_model_id`、`git_hash`（可得时）
  - 预估信息：`expected_files`、`estimated_total_bytes`、`estimated_total_gb`
  - 空间检查：`free_bytes_before`、`min_free_gb_threshold`、`df_snapshot`
  - 每个模块条目：`layer_key`、`path`、`shape`、`dtype`、`subsample`、`file_bytes`、`save_ms`、`status`
- 价值：中途失败时可精确定位缺失文件并做完整性校验（必须项）。

## P0-6. 写盘量预估与空间/配额预检（必须）
- 文件：`adaptive_g_pairs.py`
- 函数：`generate_online_groups_from_model_or_raise()`
- 改动：
  - 在开始在线统计前，基于 `layer_modules` 做总量估算并打印：
    - 全矩阵：`bytes_i = C_i * C_i * dtype_bytes`
    - 子采样：`bytes_i = s_i * s_i * dtype_bytes`，其中 `s_i=min(subsample, C_i)`
    - 总量：`sum(bytes_i)`，同时打印 GiB。
  - 对输出目录做空间检查：
    - `shutil.disk_usage(out_dir_or_parent)` 获取可用空间；
    - 记录并打印 `df -h` 快照（日志/manifest）；
    - 若 `adaptive_g_corr_abs_min_free_gb > 0` 且 `free_gb < threshold`，直接拒跑。
  - strict 建议：首次全量（含 MLP）运行建议显式开启 `--adaptive_g_corr_abs_strict_io`，fail-fast 暴露 IO/配额问题。

## 5. 保存 payload 设计
- 建议每个 `.pt` 存 dict：
  - `tensor`: `corr_abs` (`[C_out, C_out]` 或子矩阵，`float16/float32`)
  - `meta`:
    - `layer_key`, `c_out`, `token_sample`, `max_batches`, `seed`
    - `edge_threshold`, `topk`, `eps_est`, `eps_mode`
    - `diag_mode`, `subsample`
    - `timestamp`, `base_model_id`, `calib_data_hash`
    - `git_hash`（若可获取，获取失败写 `None`）

## 6. 性能与安全设计

## 6.1 IO 风险与缓解
- 风险：224 个大 tensor 写盘会增加 I/O 压力。
- 缓解：
  - 默认 `float16`。
  - 提供 `subsample` 降规模。
  - 复用现有 whitelist / `max_layers`，可只保存指定层/模块。
  - 单模块即时写盘，不在内存中堆积。
  - 跑前打印预计总写盘量，并在每次保存后打印文件大小与耗时，监控 IO 退化。

## 6.2 显存与内存
- `corr_abs` 保存流程仅使用临时 CPU 张量：`detach -> cpu -> cast -> save`。
- 保存后及时释放局部变量；不引入长期 GPU 常驻对象。

## 6.3 失败策略
- 默认：捕获 `OSError/RuntimeError` 等写盘异常，`logging.warning` 后继续主流程。
- strict：`--adaptive_g_corr_abs_strict_io` 打开时，写盘失败立即抛错终止。
- 无论保存是否失败，`groups.json` 逻辑保持独立，不新增 meta mismatch 分支。
- 首次全量（224 modules，含 MLP）建议使用 strict 模式，先验证集群 IO/配额稳定性，再切换为非 strict 长跑。

## 6.4 空间与配额护栏（必须）
- 跑前输出：
  - 预计保存文件数、预计总写盘量（GiB）、目标目录可用空间（GiB）、`df -h` 摘要。
- 拒跑条件：
  - `free_bytes < estimated_total_bytes + reserve_bytes`（推荐 `reserve_bytes=10 GiB`）；
  - 或 `free_gb < adaptive_g_corr_abs_min_free_gb`（当阈值 > 0 时）。
- 运行中观测：
  - 每个文件写完后打印 `file_bytes`、`save_ms`；若连续退化（例如耗时异常上升）在日志告警。

## 7. 验收与 Smoke Test

## 7.1 最小复现
1. online 小规模运行（仅 layer0 的 q/k/v）：
```bash
python main.py \
  --model meta-llama/Llama-2-7b-hf \
  --w_bits 16 --a_bits 16 \
  --adaptive_g_pairs --adaptive_g_mode online \
  --adaptive_g_layers "self_attn.q_proj.module,self_attn.k_proj.module,self_attn.v_proj.module" \
  --adaptive_g_max_layers 3 \
  --adaptive_g_max_batches 2 \
  --adaptive_g_token_sample 64 \
  --adaptive_g_save_groups "$SCRATCH/adaptive_g/groups_smoke.json" \
  --adaptive_g_save_corr_abs "$SCRATCH/adaptive_g/corr_abs" \
  --adaptive_g_corr_abs_dtype float16 \
  --adaptive_g_corr_abs_diag_mode keep_one
```
2. 检查输出文件数量（预期 3 个 `.pt`），并验证 `dtype/shape/diag`：
```bash
python - <<'PY'
import glob, torch
paths = sorted(glob.glob("$SCRATCH/adaptive_g/corr_abs/*/*/*.pt"))
print('files=', len(paths))
for p in paths:
    obj = torch.load(p, map_location='cpu')
    t = obj['tensor']
    print(p, t.shape, t.dtype, float(t.diag().min()), float(t.diag().max()))
PY
```
3. 对照 `groups.json` 正常生成且可继续离线路径，不受 corr_abs 保存影响。

## 7.2 预期日志样例
```text
INFO adaptive_g corr_abs preflight: files=224 est_total_gb=13.42 free_gb=218.77 min_free_gb=50.00 strict_io=true
INFO adaptive_g corr_abs saved layer=model.layers.0.self_attn.q_proj.module \
     path=/.../corr_abs/<save_name>/<ts>/model.layers.0.self_attn.q_proj.module.pt \
     shape=(4096,4096) dtype=float16 file_mb=32.01 elapsed_ms=84
WARNING adaptive_g corr_abs save failed layer=... err=[Errno 28] No space left on device continue=true
```

## 8. 任务分解与优先级

## P0（必须）
1. CLI 参数与参数校验扩展（`utils.py`, `validate_adaptive_args`）。
2. `corr_abs` 计算与分组逻辑解耦，确保“保存用 diag”与“匹配用 zero-diag”互不污染。
3. 在 online 模块循环中实现即时落盘（detach/cpu/cast/save）。
4. 跑前总写盘量估算 + 空间/配额预检（含 `df -h` 提示与阈值拒跑）。
5. `manifest.json` 落盘（run 级 + module 级状态，含大小/耗时/失败信息）。
6. SCRATCH 路径策略接入 + 失败策略（warning/strict）。
7. Smoke test 命令与日志校验。

## P1（推荐）
1. 可选 debug 统计（NaN/Inf、分位数）。
2. 可选张量大小上限守卫。

## P2（后续优化）
1. 可选按层打包（方案 B 开关化）。
2. 可选压缩/异步写盘策略（面向大规模全层运行）。

## 9. 待确认事项（不阻塞 P0 开发）
- `--adaptive_g_save_corr_abs` 语义是否固定为“目录”而非“文件路径”（当前计划按目录实现）。
- strict 模式参数名是否采用 `--adaptive_g_corr_abs_strict_io`（可按你习惯改名）。
- `--adaptive_g_corr_abs_min_free_gb` 阈值默认值是否设为 `0`（仅提示）还是给一个保守默认（例如 `20`）。
