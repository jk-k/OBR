# Q/K Common-Only Mode

## Motivation
For `q_proj` / `k_proj`, channel pairs can be extremely correlated (`c -> 1`).  
In that regime, 2x2 pair whitening + map-back is numerically fragile and may amplify mapped residuals, causing frequent fallback.

## Strategy
When `--adaptive_g_qk_common_only` is enabled and layer key matches Q/K:
- Skip pair `G_B` construction and Cholesky whitening entirely.
- Solve row-wise pair compensation directly in original coordinates.
- `pair_weight` is intentionally ignored in this branch: coupling is imposed by reduced DOF
  (shared common mode), not by 2x2 curvature injection.
- Build:
  - `u = 0.5 * (w_i' + w_j')` (common mode)
  - `v = 0.5 * (w_i' - w_j')` (diff mode)
- Quantization-guided correction is applied only on common mode.
- Final write-back:
  - `diff_mode=zero`: `w_i = q(u)`, `w_j = q(u)`
  - `diff_mode=keep`: `w_i = q(u) + v`, `w_j = q(u) - v`
    - current implementation keeps `v` from the first-pass pair solve and does not update `v`
      in second-stage correction; only `u` is refined/quantized.

## Flags
- `--adaptive_g_qk_common_only` (default off)
- `--adaptive_g_qk_common_only_diff_mode {zero,keep}` (default `zero`)

## Scope
- Applies only to layers containing `.self_attn.q_proj.` or `.self_attn.k_proj.`.
- Other layers (v/o/mlp) still use existing adaptive pair whitening/map-back path.

## Logging
Per layer log includes:
- `qk_common_only_pairs_cnt`
- `chol_fail_cnt`, `eig_clip_cnt`, `fallback_cnt`
- mapped ratio stats for non-QK-common-only pairs

Run-level log includes:
- `qk_common_only_total_pairs`
- `qk_common_only_diff_mode`
