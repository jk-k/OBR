# corr_heatmap_nnchain_plan.md

## 1. 目标与范围（P0 / P1）

### P0（本次必须落地）
基于**单个** `corr_abs .pt` 文件（完整相关性矩阵）实现：
1. 原始顺序热力图：`S`
2. NN-chain 重排热力图：`S_perm = S[perm][:, perm]`
3. 保存 `perm`（可复现）
4. 输出统计摘要（用于定量评估重排效果与数据质量）

### P1（后续扩展）
1. 从 manifest 批量处理多个 module
2. 增加与 `groups.json` 的 pair 重排对比分析
3. 生成批处理汇总报告（CSV/JSON）

### 1.1 算法定位（必须在文档与日志中明确）
- NN-chain 本质是**贪心路径构造**，强依赖起点。
- 它主要优化“路径局部邻接相似度”（`S[perm[t], perm[t+1]]`），**不保证恢复全局块结构**。
- 在多簇场景可能出现跨簇跳跃；若热力图块结构不明显，不能直接推断“模块无结构”。

---

## 2. 输入背景与前置假设

- 输入文件：`torch.save` 的 `.pt`，例如  
  `model.layers.0.self_attn.k_proj.module.pt`
- 张量含义：`corr_abs` 完整矩阵 `S`，shape=`(Cout, Cout)`，`dtype=torch.float16`，`diag=1`
- 数值范围：`[0,1]`
- 矩阵性质：对称（近似对称）
- 可选输入：manifest（json/jsonl），用于枚举 layer_key -> 路径（P1 使用）

说明：
- 当前是**完整 corr_abs**，NN-chain 直接在稠密矩阵上做最近邻贪心。
- **不需要** topk 稀疏图里的“几何平均/互惠”修正；该逻辑仅适用于稀疏场景。

---

## 3. 输出规范（全部写盘到 SCRATCH）

默认输出根目录：
`$SCRATCH/adaptive_g/heatmaps/<run_id>/`

每个 module 产物：
1. `orig` 图：`<layer_key_sanitized>__orig.png`
2. `perm` 图：`<layer_key_sanitized>__perm.png`
3. 重排：`<layer_key_sanitized>__perm.pt`（或 `.json`）
4. 统计摘要：`<layer_key_sanitized>__stats.json`
5. 分布图：`<layer_key_sanitized>__upper_hist.png`（上三角值分布直方图）

`layer_key_sanitized` 建议：
- 将非 `[a-zA-Z0-9._-]` 字符替换为 `_`
- 避免路径分隔符、空格导致写盘失败

---

## 4. 脚本与接口设计

建议新增脚本：`scripts/plot_corr_heatmap.py`

### 4.1 CLI 参数（P0 必选）

- `--corr_pt <path>`：单个 module 的 corr_abs `.pt` 文件（必填）
- `--out_dir <path>`：输出目录  
  默认：`$SCRATCH/adaptive_g/heatmaps/<timestamp>`
- `--mode {full,zoom}`：绘图模式，默认 `full`
- `--zoom_n <int>`：`mode=zoom` 时绘制前 `N x N`，默认 `512`
- `--dpi <int>`：图片 DPI，默认 `150`
- `--seed <int>`：随机起点时使用，默认 `0`
- `--start {max_top1,zero,random}`：起点策略，默认 `max_top1`
- `--save_perm <path>`：perm 保存路径  
  默认：`<out_dir>/<layer_key_sanitized>__perm.pt`
- `--vmin <float>`：色图下限，默认 `0`
- `--vmax <float>`：色图上限，默认 `1`

### 4.2 可选增强参数（建议实现）

- `--argmax_fp32`：仅在 argmax 比较时把当前行/分块临时转 `float32`（默认关闭）
- `--chunk_size <int>`：分块计算 argmax，默认 `0`（不分块）
- `--pre_clip_min <float>`：预截断下限（默认不启用）
- `--pre_clip_max <float>`：预截断上限（默认不启用）
- `--smooth_eps <float>`：轻量平滑参数（默认 `0`，不启用）
- `--auto_zoom_threshold <int>`：自动切换 zoom 的阈值，默认 `8192`
- `--force_full`：当 `Cout > threshold` 时仍强制 full（默认不启用）
- `--stability_runs <int>`：稳定性测试随机起点次数（默认 `0`，关闭）
- `--band_k <int>`：band density 的带宽 `k`，默认 `32`

### 4.3 模式决策规则（必须）
- 若用户显式 `--mode zoom`：使用 zoom。
- 若用户显式 `--mode full` 且 `--force_full`：使用 full。
- 否则当 `Cout > auto_zoom_threshold`（默认 8192）时，**自动降级为 zoom** 并记录日志。

---

## 5. NN-chain 重排算法规范（实现细节）

输入：`S`（`Cout x Cout`）

### 5.1 预处理
1. 校验 shape 为方阵
2. 计算并记录对称性误差：`sym_err_max = max|S-S^T|`
3. 将对角线置为 `-inf`（推荐）或 `0`（避免自选）
4. 可选截断/平滑（默认不启用）
5. 全流程置于 `torch.no_grad()`，禁止构建计算图

### 5.2 起点选择（可配置）
- `max_top1`（默认）：  
  对每行取 `top1`（排除对角），起点 = `argmax(row_top1)`
- `zero`：起点 = `0`
- `random`：按 `seed` 采样一个起点

### 5.3 迭代规则
- 维护 `visited: bool[Cout]`
- 初始化 `u = start`
- 循环直到访问完：
  1. 在未访问集合中选 `v = argmax S[u, v]`
  2. `perm.append(v)`，`visited[v]=True`，`u=v`
- 输出：`perm`（长度 `Cout` 的全排列）

### 5.4 复杂度与强制实现要求
- 理论复杂度：`O(Cout^2)`。
- `Cout=11008` 时比较规模约 `1.21e8`，必须使用张量级向量化 `argmax`。
- **禁止** Python 层逐元素 `for`/`max` 比较实现邻居搜索。
- 允许 Python 层按步迭代节点（`Cout` 次），但每一步的候选比较必须是 tensor/numpy 向量化。

---

## 6. 性能与内存策略（CINECA 可执行）

### 6.1 基线量级
- `4096x4096 float16` 约 `32 MB`
- `11008x11008 float16` 约 `242 MB`
- 若全矩阵转 `float32`，`11008` 约 `485 MB`，峰值更高

### 6.2 必须遵守的实现约束
1. 全流程 `torch.no_grad()`。
2. 避免全矩阵 `clone()` 与全矩阵 `float32` 常驻副本。
3. 若使用 `fp32`，仅对当前 argmax 比较向量或分块做局部转换。
4. 支持 `chunk_size` 分块扫描 argmax，控制临时内存峰值。

### 6.3 11008 实务建议
- 优先 `zoom`（自动规则已覆盖）。
- `full` 仅在用户明确要求且资源允许时执行。
- 图像渲染前后及时释放中间引用，降低峰值。

---

## 7. 可视化规范（matplotlib，仅单图）

- 库：`matplotlib`（不要 seaborn）
- 单图输出，不做 subplot
- 尺寸自适应：`figsize` 根据 `Cout` 调整  
  示例：`fig_w = fig_h = max(6, min(24, Cout / 256))`
- `dpi` 可配（默认 150）
- 颜色：使用 matplotlib 默认 colormap（不显式指定）
- 范围：`vmin/vmax` 默认 `[0,1]`，可通过 CLI 覆盖
- 模式：
  - `full`：全矩阵
  - `zoom`：前 `N x N`（默认 512）
- 自动策略：当 `Cout > 8192` 默认切换 `zoom`（除非显式 `--force_full`）

---

## 8. 统计摘要定义（用于验收与科研判断）

建议输出 JSON 字段：

- `cout`
- `start_strategy`
- `effective_mode`（最终执行的模式，`full` 或 `zoom`）
- `sym_err_max`：`max|S-S^T|`
- `top1_p50`, `top1_p90`, `top1_p99`  
  （`top1[i]=max_{j!=i} S[i,j]`）
- `orig_adj_mean`, `orig_adj_p50`, `orig_adj_p90`, `orig_adj_p99`  
  （`orig_adj[i]=S[i, i+1]`）
- `perm_adj_mean`, `perm_adj_p50`, `perm_adj_p90`, `perm_adj_p99`  
  （`perm_adj[t]=S[perm[t], perm[t+1]]`）
- `band_k`：band density 的 `k`
- `orig_band_mean_k`：`mean(S[i,j], |i-j|<k, i!=j)`
- `perm_band_mean_k`：`mean(S_perm[i,j], |i-j|<k, i!=j)`
- `perm_is_valid`（bool）
- `perm_unique_count`
- `elapsed_sec`（总耗时）

说明：
- `perm_adj` 主要反映路径局部连续性。
- `band_mean_k` 用于补充观察重排后“近对角聚集”是否提升。
- 任何单一指标都不能等价为“结构恢复成功”。

---

## 9. 路径稳定性测试（建议纳入 P0，可通过参数关闭）

目标：判断 NN-chain 对起点是否敏感。

实现：
1. 主结果按 `--start` 生成 `perm_main`。
2. 若 `--stability_runs > 0`，额外运行多次 `start=random`（不同 seed）。
3. 记录每次 `perm_adj_mean`，输出：
   - `stability_mean`
   - `stability_std`
   - `stability_min`
   - `stability_max`
4. 可选记录与主路径的相似度（如相邻边重合率）。

判读建议：
- 若波动大，说明结构弱或多解性高，NN-chain 稳定性不足。

---

## 10. 上三角分布图（新增必须输出）

- 从上三角（不含对角）采样或全量提取 `S[i,j], i<j`
- 画直方图并保存：`<layer_key_sanitized>__upper_hist.png`
- 建议默认 bins=100（可后续参数化）

用途：
- 判断矩阵是“整体弱相关”还是“少数强相关对”主导。
- 该统计对比热力图更稳定，适合批量审查。

---

## 11. CINECA 环境与路径约束

离线环境约束：
- 不依赖在线服务
- 默认所有输出写 `SCRATCH`

建议环境变量：
```bash
export SCR=/leonardo_scratch/large/userexternal/<user>
export SCRATCH=$SCR
```

---

## 12. 可复现运行示例（单文件）

```bash
python3 -u scripts/plot_corr_heatmap.py \
  --corr_pt /path/to/model.layers.0.self_attn.k_proj.module.pt \
  --out_dir $SCRATCH/adaptive_g/heatmaps/run_20260225_150000 \
  --mode full \
  --dpi 150 \
  --start max_top1 \
  --seed 0 \
  --vmin 0 --vmax 1 \
  --band_k 32
```

说明：
1. 当 `Cout <= 8192`，按 `mode` 执行。
2. 当 `Cout > 8192`，默认自动切 `zoom`；若必须全图需显式加 `--force_full`。

11008 快速检查示例：
```bash
python3 -u scripts/plot_corr_heatmap.py \
  --corr_pt /path/to/mlp_11008.module.pt \
  --out_dir $SCRATCH/adaptive_g/heatmaps/run_20260225_150500 \
  --mode zoom \
  --zoom_n 512 \
  --start max_top1 \
  --stability_runs 5
```

---

## 13. 验收标准（Acceptance Criteria）

### 13.1 Smoke（4096x4096）
在 smoke 文件（`float16`, `diag=1`）上：
1. 成功生成：
   - `__orig.png`
   - `__perm.png`
   - `__upper_hist.png`
2. `perm.pt` 存在，且：
   - 长度 = 4096
   - 无重复
   - 恰为 `0..4095` 全排列
3. 统计摘要中：
   - `perm_adj_mean` 显著高于 `orig_adj_mean`
   - `sym_err_max` 在可接受范围（按数据质量预期）
   - `perm_band_mean_k` 相比 `orig_band_mean_k` 有提升或至少不退化明显

### 13.2 MLP（11008x11008）
1. 默认会自动走 `zoom`（除非显式 `--force_full`）
2. `zoom` 模式可稳定生成图与统计
3. `full` 模式允许较慢，但不应因实现缺陷导致 OOM
4. 实现已满足：向量化 argmax、`torch.no_grad()`、无不必要全矩阵 fp32/clone

---

## 14. 实施步骤（开发执行清单）

1. 新建 `scripts/plot_corr_heatmap.py`，实现 CLI 与参数校验
2. 实现 `torch.no_grad()` 下的数据加载、预处理、NN-chain 排序
3. 实现向量化/分块 argmax（禁止逐元素 Python 比较）
4. 实现 full/zoom 与自动 zoom 决策
5. 实现 `orig/perm` 热图、上三角直方图输出
6. 实现统计摘要：`adj`、`sym_err_max`、`band_mean_k`、稳定性指标
7. 在 4096 smoke 数据跑通并记录结果
8. 在 11008 数据验证 zoom 默认策略与内存峰值
9. （P1）接入 manifest 批处理入口

---

## 15. 后续扩展（P1）

1. **manifest 批处理**
   - 输入：json/jsonl
   - 输出：每层单独目录 + 全局 summary.csv
2. **与 `groups.json` 对比**
   - 增加 pair 重排基线
   - 输出 NN-chain vs pair 的指标对比
3. **并行调度**
   - 结合 sbatch 按 layer 分发任务
   - 保证每个任务独立写入各自 `run_id` 目录

---

## 16. 风险与注意事项

1. NN-chain 对起点敏感，适合“局部连续性增强”，不等价于“真实块结构恢复”。
2. 大矩阵 full 渲染耗时与 IO 压力高，应优先 zoom。
3. `float16` 下并列值较常见，建议固定 tie-break（取最小索引）保障可复现。
4. 对称性偏差异常时应标记数据质量风险，但不阻断 P0 流程。
5. 为避免覆盖，`out_dir` 默认应包含时间戳或 run_id。
