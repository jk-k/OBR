#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot corr_abs heatmaps and NN-chain reordered heatmap for a single module tensor."
    )
    parser.add_argument("--corr_pt", type=str, required=True, help="Path to a single corr_abs .pt file")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory (default: $SCRATCH/adaptive_g/heatmaps/<timestamp>)",
    )
    parser.add_argument("--mode", type=str, choices=["full", "zoom"], default="full")
    parser.add_argument("--zoom_n", type=int, default=512, help="N for zoom mode (NxN)")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=str, choices=["max_top1", "zero", "random"], default="max_top1")
    parser.add_argument("--save_perm", type=str, default=None, help="Path to save permutation (.pt or .json)")
    parser.add_argument("--vmin", type=float, default=0.0)
    parser.add_argument("--vmax", type=float, default=1.0)

    parser.add_argument(
        "--argmax_fp32",
        action="store_true",
        help="Convert only current argmax candidate row/chunk to fp32 before comparison",
    )
    parser.add_argument("--chunk_size", type=int, default=0, help="Chunk size for argmax scan; 0 disables chunking")
    parser.add_argument("--pre_clip_min", type=float, default=None)
    parser.add_argument("--pre_clip_max", type=float, default=None)
    parser.add_argument("--smooth_eps", type=float, default=0.0)

    parser.add_argument(
        "--auto_zoom_threshold",
        type=int,
        default=8192,
        help="Automatically switch to zoom when Cout > threshold unless --force_full",
    )
    parser.add_argument("--force_full", action="store_true", help="Force full mode when Cout exceeds threshold")

    parser.add_argument(
        "--stability_runs",
        type=int,
        default=0,
        help="If > 0, run extra random-start NN-chain passes and report perm_adj_mean stability",
    )
    parser.add_argument("--band_k", type=int, default=32, help="Band width k for band-density metric")

    parser.add_argument("--hist_bins", type=int, default=100, help="Bins for upper-triangle histogram")
    parser.add_argument(
        "--hist_samples",
        type=int,
        default=2_000_000,
        help="Upper-triangle random samples for histogram (memory-safe)",
    )

    return parser.parse_args()


def default_out_dir() -> str:
    scratch = os.environ.get("SCRATCH")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if scratch:
        return os.path.join(scratch, "adaptive_g", "heatmaps", ts)
    return os.path.join(os.getcwd(), "heatmaps", ts)


def sanitize_layer_key(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name)


def load_corr_tensor(path: str) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        t = obj
    elif isinstance(obj, dict):
        for key in ("corr_abs", "tensor", "value", "data"):
            if key in obj and isinstance(obj[key], torch.Tensor):
                t = obj[key]
                break
        else:
            raise ValueError(f"Unsupported dict format in {path}; expected tensor key like corr_abs/tensor/data")
    else:
        raise ValueError(f"Unsupported .pt payload type: {type(obj)}")

    if t.ndim != 2 or t.shape[0] != t.shape[1]:
        raise ValueError(f"corr tensor must be square 2D, got shape={tuple(t.shape)}")
    if t.shape[0] < 2:
        raise ValueError("corr tensor Cout must be >= 2")
    return t.contiguous()


def maybe_preprocess_for_ordering(t: torch.Tensor, clip_min: Optional[float], clip_max: Optional[float], smooth_eps: float) -> torch.Tensor:
    need_copy = clip_min is not None or clip_max is not None or smooth_eps > 0
    if not need_copy:
        return t

    x = t.clone()
    if clip_min is not None or clip_max is not None:
        lo = clip_min if clip_min is not None else -float("inf")
        hi = clip_max if clip_max is not None else float("inf")
        x.clamp_(min=lo, max=hi)

    if smooth_eps > 0:
        eps = float(smooth_eps)
        if eps < 0 or eps > 1:
            raise ValueError("smooth_eps must be in [0,1]")
        mu = float(x.float().mean().item())
        x.mul_(1.0 - eps).add_(eps * mu)

    return x


def top1_excluding_diag(t: torch.Tensor) -> torch.Tensor:
    n = t.shape[0]
    vals, idx = torch.topk(t, k=2, dim=1, largest=True, sorted=True)
    row_ids = torch.arange(n, device=t.device)
    top1 = vals[:, 0].clone()
    choose_second = idx[:, 0] == row_ids
    top1[choose_second] = vals[choose_second, 1]
    return top1


def choose_start(t: torch.Tensor, start_mode: str, seed: int) -> int:
    n = t.shape[0]
    if start_mode == "zero":
        return 0
    if start_mode == "random":
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        return int(torch.randint(low=0, high=n, size=(1,), generator=g).item())
    if start_mode == "max_top1":
        top1 = top1_excluding_diag(t)
        return int(torch.argmax(top1).item())
    raise ValueError(f"Unknown start mode: {start_mode}")


def masked_row_argmax(
    row: torch.Tensor,
    visited: torch.Tensor,
    argmax_fp32: bool,
    chunk_size: int,
) -> int:
    n = row.numel()

    if chunk_size <= 0 or chunk_size >= n:
        scores = row.float() if argmax_fp32 else row
        scores = scores.masked_fill(visited, float("-inf"))
        idx = int(torch.argmax(scores).item())
        if not torch.isfinite(scores[idx]):
            return -1
        return idx

    best_val = float("-inf")
    best_idx = -1
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        vis = visited[s:e]
        if bool(torch.all(vis)):
            continue
        part = row[s:e]
        scores = part.float() if argmax_fp32 else part
        scores = scores.masked_fill(vis, float("-inf"))
        local_val, local_idx = torch.max(scores, dim=0)
        v = float(local_val.item())
        i = s + int(local_idx.item())
        if (v > best_val) or (v == best_val and (best_idx < 0 or i < best_idx)):
            best_val = v
            best_idx = i
    return best_idx


def nn_chain_permutation(
    t: torch.Tensor,
    start: int,
    argmax_fp32: bool,
    chunk_size: int,
) -> torch.Tensor:
    n = t.shape[0]
    visited = torch.zeros(n, dtype=torch.bool)
    perm = torch.empty(n, dtype=torch.int64)

    u = int(start)
    visited[u] = True
    perm[0] = u

    for step in range(1, n):
        v = masked_row_argmax(t[u], visited, argmax_fp32=argmax_fp32, chunk_size=chunk_size)
        if v < 0:
            # Fallback should never trigger unless all masked unexpectedly.
            remaining = torch.nonzero(~visited, as_tuple=False).view(-1)
            if remaining.numel() == 0:
                break
            v = int(remaining[0].item())
        visited[v] = True
        perm[step] = v
        u = v

    return perm


def permutation_validity(perm: torch.Tensor, n: int) -> Tuple[bool, int]:
    if perm.ndim != 1 or perm.numel() != n:
        return False, 0
    min_ok = int(perm.min().item()) == 0
    max_ok = int(perm.max().item()) == n - 1
    unique_count = int(torch.unique(perm).numel())
    return bool(min_ok and max_ok and unique_count == n), unique_count


def quantile_stats(x: torch.Tensor, prefix: str) -> Dict[str, float]:
    arr = x.detach().cpu().float().numpy()
    if arr.size == 0:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_p50": float("nan"),
            f"{prefix}_p90": float("nan"),
            f"{prefix}_p99": float("nan"),
        }
    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_p50": float(np.percentile(arr, 50)),
        f"{prefix}_p90": float(np.percentile(arr, 90)),
        f"{prefix}_p99": float(np.percentile(arr, 99)),
    }


def compute_symmetry_error_max(t: torch.Tensor, block: int = 512) -> float:
    n = t.shape[0]
    err = 0.0
    for s in range(0, n, block):
        e = min(s + block, n)
        a = t[s:e, :]
        b = t[:, s:e].transpose(0, 1)
        cur = float((a - b).abs().max().item())
        if cur > err:
            err = cur
    return err


def adjacency_values_original(t: torch.Tensor) -> torch.Tensor:
    return torch.diagonal(t, offset=1)


def adjacency_values_perm(t: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    if perm.numel() <= 1:
        return torch.empty(0, dtype=t.dtype)
    return t[perm[:-1], perm[1:]]


def band_mean_from_matrix(t: torch.Tensor, k: int) -> float:
    n = t.shape[0]
    if k <= 1 or n <= 1:
        return float("nan")
    max_d = min(k - 1, n - 1)
    total = 0.0
    count = 0
    for d in range(1, max_d + 1):
        up = torch.diagonal(t, offset=d)
        lo = torch.diagonal(t, offset=-d)
        total += float(up.float().sum().item())
        total += float(lo.float().sum().item())
        count += up.numel() + lo.numel()
    return total / count if count > 0 else float("nan")


def band_mean_from_perm(t: torch.Tensor, perm: torch.Tensor, k: int) -> float:
    n = perm.numel()
    if k <= 1 or n <= 1:
        return float("nan")
    max_d = min(k - 1, n - 1)
    total = 0.0
    count = 0
    for d in range(1, max_d + 1):
        a = perm[:-d]
        b = perm[d:]
        v1 = t[a, b]
        v2 = t[b, a]
        total += float(v1.float().sum().item())
        total += float(v2.float().sum().item())
        count += v1.numel() + v2.numel()
    return total / count if count > 0 else float("nan")


def resolve_effective_mode(mode: str, n: int, auto_zoom_threshold: int, force_full: bool) -> str:
    if mode == "zoom":
        return "zoom"
    if n > auto_zoom_threshold and not force_full:
        return "zoom"
    return "full"


def compute_figsize(n: int) -> float:
    return float(max(6.0, min(24.0, n / 256.0)))


def plot_heatmap(mat: torch.Tensor, out_png: str, dpi: int, vmin: float, vmax: float, title: str) -> None:
    arr = mat.detach().cpu().numpy()
    side = compute_figsize(arr.shape[0])
    plt.figure(figsize=(side, side), dpi=dpi)
    plt.imshow(arr, vmin=vmin, vmax=vmax, interpolation="nearest")
    plt.title(title)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def sample_upper_triangle_values(t: torch.Tensor, sample_count: int, seed: int) -> np.ndarray:
    n = t.shape[0]
    total_pairs = (n * (n - 1)) // 2
    target = int(min(sample_count, total_pairs))
    if target <= 0:
        return np.empty(0, dtype=np.float32)

    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    chunks: List[torch.Tensor] = []
    have = 0
    while have < target:
        need = target - have
        draw = int(need * 2.2) + 1024
        i = torch.randint(0, n, (draw,), generator=g)
        j = torch.randint(0, n, (draw,), generator=g)
        mask = i < j
        valid = int(mask.sum().item())
        if valid <= 0:
            continue
        take = min(need, valid)
        ii = i[mask][:take]
        jj = j[mask][:take]
        chunks.append(t[ii, jj].detach().cpu().float())
        have += take

    vals = torch.cat(chunks, dim=0).numpy()
    return vals


def plot_upper_histogram(t: torch.Tensor, out_png: str, bins: int, samples: int, seed: int) -> Dict[str, int]:
    vals = sample_upper_triangle_values(t, sample_count=samples, seed=seed)
    plt.figure(figsize=(8, 4.5), dpi=150)
    plt.hist(vals, bins=bins, range=(0.0, 1.0))
    plt.title("Upper-triangle corr_abs distribution")
    plt.xlabel("corr_abs")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    return {"upper_hist_samples": int(vals.size), "upper_hist_bins": int(bins)}


def maybe_zoom_matrix(t: torch.Tensor, mode: str, zoom_n: int) -> torch.Tensor:
    if mode == "full":
        return t
    n = min(int(zoom_n), t.shape[0])
    return t[:n, :n]


def maybe_zoom_perm_matrix(t: torch.Tensor, perm: torch.Tensor, mode: str, zoom_n: int) -> torch.Tensor:
    if mode == "full":
        return t[perm][:, perm]
    n = min(int(zoom_n), perm.numel())
    p = perm[:n]
    return t[p][:, p]


def save_perm(perm: torch.Tensor, path: str) -> None:
    out_parent = os.path.dirname(path)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    if path.endswith(".json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump([int(x) for x in perm.tolist()], f)
    else:
        torch.save(perm.cpu(), path)


def run_stability(
    t: torch.Tensor,
    runs: int,
    seed: int,
    argmax_fp32: bool,
    chunk_size: int,
) -> Dict[str, float]:
    if runs <= 0:
        return {}

    means: List[float] = []
    for r in range(runs):
        s = seed + 1000 + r
        start = choose_start(t, start_mode="random", seed=s)
        perm = nn_chain_permutation(t, start=start, argmax_fp32=argmax_fp32, chunk_size=chunk_size)
        adj = adjacency_values_perm(t, perm)
        means.append(float(adj.float().mean().item()))

    arr = np.array(means, dtype=np.float64)
    return {
        "stability_runs": int(runs),
        "stability_mean": float(np.mean(arr)),
        "stability_std": float(np.std(arr)),
        "stability_min": float(np.min(arr)),
        "stability_max": float(np.max(arr)),
    }


def main() -> None:
    args = parse_args()

    out_dir = args.out_dir or default_out_dir()
    os.makedirs(out_dir, exist_ok=True)

    corr_path = Path(args.corr_pt)
    layer_key = corr_path.name[:-3] if corr_path.name.endswith(".pt") else corr_path.stem
    layer_key_sanitized = sanitize_layer_key(layer_key)

    start_ts = time.time()

    with torch.no_grad():
        s_raw = load_corr_tensor(args.corr_pt)
        n = s_raw.shape[0]

        effective_mode = resolve_effective_mode(
            mode=args.mode,
            n=n,
            auto_zoom_threshold=args.auto_zoom_threshold,
            force_full=args.force_full,
        )
        if args.mode == "full" and effective_mode == "zoom":
            print(
                f"[INFO] auto-switch to zoom because cout={n} > auto_zoom_threshold={args.auto_zoom_threshold}. "
                "Use --force_full to override."
            )

        s_for_order = maybe_preprocess_for_ordering(
            s_raw,
            clip_min=args.pre_clip_min,
            clip_max=args.pre_clip_max,
            smooth_eps=args.smooth_eps,
        )

        sym_err_max = compute_symmetry_error_max(s_raw)

        start_idx = choose_start(s_for_order, start_mode=args.start, seed=args.seed)
        perm = nn_chain_permutation(
            s_for_order,
            start=start_idx,
            argmax_fp32=args.argmax_fp32,
            chunk_size=args.chunk_size,
        )

        perm_ok, perm_unique_count = permutation_validity(perm, n)

        top1 = top1_excluding_diag(s_for_order)
        orig_adj = adjacency_values_original(s_for_order)
        perm_adj = adjacency_values_perm(s_for_order, perm)

        orig_band_mean_k = band_mean_from_matrix(s_for_order, k=args.band_k)
        perm_band_mean_k = band_mean_from_perm(s_for_order, perm=perm, k=args.band_k)

        # Plot on raw matrix to reflect saved corr_abs directly.
        orig_mat = maybe_zoom_matrix(s_raw, mode=effective_mode, zoom_n=args.zoom_n)
        perm_mat = maybe_zoom_perm_matrix(s_raw, perm=perm, mode=effective_mode, zoom_n=args.zoom_n)

        orig_png = os.path.join(out_dir, f"{layer_key_sanitized}__orig.png")
        perm_png = os.path.join(out_dir, f"{layer_key_sanitized}__perm.png")
        hist_png = os.path.join(out_dir, f"{layer_key_sanitized}__upper_hist.png")
        stats_json = os.path.join(out_dir, f"{layer_key_sanitized}__stats.json")

        plot_heatmap(orig_mat, out_png=orig_png, dpi=args.dpi, vmin=args.vmin, vmax=args.vmax, title=f"{layer_key} | orig")
        plot_heatmap(perm_mat, out_png=perm_png, dpi=args.dpi, vmin=args.vmin, vmax=args.vmax, title=f"{layer_key} | nn-chain")
        hist_meta = plot_upper_histogram(s_raw, out_png=hist_png, bins=args.hist_bins, samples=args.hist_samples, seed=args.seed)

        save_perm_path = args.save_perm or os.path.join(out_dir, f"{layer_key_sanitized}__perm.pt")
        save_perm(perm, save_perm_path)

        stats: Dict[str, object] = {
            "corr_pt": str(corr_path),
            "layer_key": layer_key,
            "layer_key_sanitized": layer_key_sanitized,
            "cout": int(n),
            "dtype": str(s_raw.dtype),
            "requested_mode": args.mode,
            "effective_mode": effective_mode,
            "zoom_n": int(args.zoom_n),
            "auto_zoom_threshold": int(args.auto_zoom_threshold),
            "force_full": bool(args.force_full),
            "start_strategy": args.start,
            "start_index": int(start_idx),
            "seed": int(args.seed),
            "argmax_fp32": bool(args.argmax_fp32),
            "chunk_size": int(args.chunk_size),
            "pre_clip_min": args.pre_clip_min,
            "pre_clip_max": args.pre_clip_max,
            "smooth_eps": float(args.smooth_eps),
            "sym_err_max": float(sym_err_max),
            "band_k": int(args.band_k),
            "orig_band_mean_k": float(orig_band_mean_k),
            "perm_band_mean_k": float(perm_band_mean_k),
            "perm_is_valid": bool(perm_ok),
            "perm_unique_count": int(perm_unique_count),
            "perm_path": save_perm_path,
            "orig_png": orig_png,
            "perm_png": perm_png,
            "upper_hist_png": hist_png,
            "vmin": float(args.vmin),
            "vmax": float(args.vmax),
        }

        top1_stats = quantile_stats(top1, "top1")
        stats.update({
            "top1_p50": top1_stats["top1_p50"],
            "top1_p90": top1_stats["top1_p90"],
            "top1_p99": top1_stats["top1_p99"],
        })
        stats.update(quantile_stats(orig_adj, "orig_adj"))
        stats.update(quantile_stats(perm_adj, "perm_adj"))
        stats.update(hist_meta)

        stats.update(
            run_stability(
                s_for_order,
                runs=args.stability_runs,
                seed=args.seed,
                argmax_fp32=args.argmax_fp32,
                chunk_size=args.chunk_size,
            )
        )

        stats["elapsed_sec"] = float(time.time() - start_ts)

        with open(stats_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[INFO] done | cout={n} | effective_mode={effective_mode}")
    print(f"[INFO] orig_png={orig_png}")
    print(f"[INFO] perm_png={perm_png}")
    print(f"[INFO] hist_png={hist_png}")
    print(f"[INFO] perm={save_perm_path}")
    print(f"[INFO] stats={stats_json}")


if __name__ == "__main__":
    main()
