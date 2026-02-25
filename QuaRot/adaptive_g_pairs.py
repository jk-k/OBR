import json
import logging
import os
import random
import hashlib
import shutil
import subprocess
import time
import gc
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch


SCHEMA_NAME = "adaptive_g_pairs"
SCHEMA_VERSION = 1
CORR_ABS_MANIFEST_VERSION = 1
DEFAULT_LAYER_WHITELIST = ["self_attn.q_proj.module", "self_attn.k_proj.module"]
_SCR_FALLBACK_WARNED = False


class ValidationError(Exception):
    """验证错误异常类，用于处理模型层验证失败的情况"""
    
    def __init__(self, failure_type: str, mismatches: List[str]):
        """
        初始化验证错误异常
        
        Args:
            failure_type: 错误类型，描述验证失败的具体原因
            mismatches: 不匹配项列表，包含所有验证失败的详细信息
        """
        super().__init__(failure_type)
        self.failure_type = failure_type
        self.mismatches = mismatches

    def __str__(self) -> str:
        return f"{self.failure_type}: {', '.join(self.mismatches)}"


def parse_layer_whitelist(raw_layers: str) -> List[str]:
    if raw_layers is None:
        return DEFAULT_LAYER_WHITELIST.copy()
    items = [x.strip() for x in raw_layers.split(",") if x.strip()]
    if not items:
        return DEFAULT_LAYER_WHITELIST.copy()
    return items


def layer_is_selected(layer_name: str, whitelist: List[str]) -> bool:
    layer_name_norm = layer_name.replace(".module", "")
    for token in whitelist:
        token_norm = token.replace(".module", "")
        if token in layer_name or token_norm in layer_name_norm:
            return True
    return False


def _get_model_layers_for_adaptive_g(model):
    candidates = [
        ("model.model.layers", ("model", "model", "layers")),
        ("model.layers", ("model", "layers")),
        ("model.model.decoder.layers", ("model", "model", "decoder", "layers")),
        ("model.decoder.layers", ("model", "decoder", "layers")),
        ("decoder.layers", ("decoder", "layers")),
    ]
    for name, chain in candidates:
        obj = model
        ok = True
        for attr in chain:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok and obj is not None:
            return name, obj
    return None, None


def _resolve_linear_name(full: Dict[str, torch.nn.Module], base_name: str) -> Optional[str]:
    if base_name in full:
        return base_name
    with_module = base_name + ".module"
    if with_module in full:
        return with_module
    without_module = base_name.replace(".module", "")
    if without_module in full:
        return without_module
    return None


def _validate_int_range(name: str, value: int, low: int, high: int) -> None:
    if value < low or value > high:
        raise ValueError(f"{name} out of range [{low}, {high}]: {value}")


def _validate_float_range(name: str, value: float, low: float, high: float) -> None:
    if value < low or value > high:
        raise ValueError(f"{name} out of range [{low}, {high}]: {value}")


def _resolve_scratch_root() -> Optional[str]:
    global _SCR_FALLBACK_WARNED
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return scratch
    scr = os.environ.get("SCR")
    if scr:
        if not _SCR_FALLBACK_WARNED:
            logging.warning("SCRATCH is unset; fallback to SCR=%s (recommended: export SCRATCH=$SCR)", scr)
            _SCR_FALLBACK_WARNED = True
        return scr
    return None


def validate_adaptive_args(args) -> None:
    missing_policy = getattr(args, "adaptive_g_missing_layer_policy", "skip")
    if missing_policy not in ["skip", "error"]:
        raise ValueError(f"invalid adaptive_g_missing_layer_policy: {missing_policy}")
    setattr(args, "adaptive_g_missing_layer_policy", missing_policy)

    if args.adaptive_g_mode not in ["offline", "online"]:
        raise ValueError(f"invalid adaptive_g_mode: {args.adaptive_g_mode}")
    if args.adaptive_g_shared_partition not in ["on", "off"]:
        raise ValueError(f"invalid adaptive_g_shared_partition: {args.adaptive_g_shared_partition}")
    if args.adaptive_g_eps_mode not in ["fixed", "trace_scale"]:
        raise ValueError(f"invalid adaptive_g_eps_mode: {args.adaptive_g_eps_mode}")
    if args.adaptive_g_online_fallback not in ["off", "weight"]:
        raise ValueError(f"invalid adaptive_g_online_fallback: {args.adaptive_g_online_fallback}")
    if args.adaptive_g_corr_abs_dtype not in ["float16", "float32"]:
        raise ValueError(f"invalid adaptive_g_corr_abs_dtype: {args.adaptive_g_corr_abs_dtype}")
    if args.adaptive_g_corr_abs_diag_mode not in ["keep_one", "keep_raw"]:
        raise ValueError(f"invalid adaptive_g_corr_abs_diag_mode: {args.adaptive_g_corr_abs_diag_mode}")
    if args.adaptive_g_stat_dtype not in ["float32", "float64"]:
        raise ValueError(f"invalid adaptive_g_stat_dtype: {args.adaptive_g_stat_dtype}")

    _validate_int_range("adaptive_g_token_sample", args.adaptive_g_token_sample, 1, 1024)
    _validate_int_range("adaptive_g_max_batches", args.adaptive_g_max_batches, 1, 64)
    _validate_int_range("adaptive_g_max_layers", args.adaptive_g_max_layers, 1, 4096)
    _validate_int_range("adaptive_g_max_cout", args.adaptive_g_max_cout, 1, 18192)
    _validate_int_range("adaptive_g_max_pairs_per_layer", args.adaptive_g_max_pairs_per_layer, 1, 4096)
    _validate_int_range("adaptive_g_max_json_mb", args.adaptive_g_max_json_mb, 1, 1024)
    _validate_int_range("adaptive_g_topk", args.adaptive_g_topk, 1, 32)
    _validate_int_range("adaptive_g_corr_abs_subsample", args.adaptive_g_corr_abs_subsample, 0, args.adaptive_g_max_cout)

    _validate_float_range("adaptive_g_edge_threshold", args.adaptive_g_edge_threshold, 0.0, 1.0)
    _validate_float_range("adaptive_g_fallback_norm_ratio", args.adaptive_g_fallback_norm_ratio, 1.0, 20.0)
    _validate_float_range("adaptive_g_eps_est", args.adaptive_g_eps_est, 1e-12, 1.0)
    _validate_float_range("adaptive_g_eps_chol", args.adaptive_g_eps_chol, 1e-12, 1.0)
    _validate_float_range("adaptive_g_eps_clip", args.adaptive_g_eps_clip, 1e-12, 1.0)
    _validate_float_range("adaptive_g_corr_abs_min_free_gb", args.adaptive_g_corr_abs_min_free_gb, 0.0, 1e9)


def enforce_scratch_path(path: str, args) -> None:
    if args.allow_non_scratch_output:
        return
    scratch = _resolve_scratch_root()
    if not scratch:
        raise ValueError("SCRATCH/SCR is unavailable; set --allow_non_scratch_output to override")
    abs_path = os.path.abspath(path)
    scratch_abs = os.path.abspath(scratch)
    if not abs_path.startswith(scratch_abs + os.sep) and abs_path != scratch_abs:
        raise ValueError(
            f"Path must be under SCRATCH when adaptive_g_pairs is enabled: {abs_path} (SCRATCH={scratch_abs})"
        )


def default_groups_output_path(args) -> str:
    scratch = _resolve_scratch_root()
    if not scratch:
        raise ValueError("SCRATCH/SCR is unavailable; provide --adaptive_g_save_groups with --allow_non_scratch_output")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(scratch, "obr_runs", "QuaRot", args.save_name, ts, "groups.json")


def default_corr_abs_output_root(args) -> str:
    scratch = _resolve_scratch_root()
    if not scratch:
        raise ValueError("SCRATCH/SCR is unavailable; provide --adaptive_g_save_corr_abs with --allow_non_scratch_output")
    return os.path.join(scratch, "adaptive_g", "corr_abs")


def resolve_corr_abs_output_dir(args) -> Optional[str]:
    user_root = getattr(args, "adaptive_g_save_corr_abs", None)
    if not user_root:
        return None
    root = user_root.strip()
    if not root:
        root = default_corr_abs_output_root(args)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(root, args.save_name, ts)


def _corr_abs_dtype(args) -> torch.dtype:
    return torch.float16 if args.adaptive_g_corr_abs_dtype == "float16" else torch.float32


def _stat_dtype(args) -> torch.dtype:
    return torch.float32 if args.adaptive_g_stat_dtype == "float32" else torch.float64


def _dtype_nbytes(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 2
    if dtype == torch.float32:
        return 4
    raise ValueError(f"unsupported corr_abs dtype: {dtype}")


def _sanitize_layer_key_for_filename(layer_key: str) -> str:
    safe = layer_key.replace("/", "__").replace("\\", "__").replace(":", "_")
    safe = safe.replace(" ", "_")
    return safe + ".pt"


def _git_hash_or_none() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return None


def _df_h_snapshot(path: str) -> str:
    try:
        out = subprocess.check_output(["df", "-h", path], stderr=subprocess.STDOUT)
        return out.decode("utf-8", errors="replace").strip()
    except Exception as err:
        return f"df -h unavailable: {err}"


def _write_manifest_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(data)


def _with_zero_diag(corr_abs: torch.Tensor) -> torch.Tensor:
    out = corr_abs.clone()
    c_out = int(out.shape[0])
    if c_out > 0:
        diag_idx = torch.arange(c_out, device=out.device)
        out[diag_idx, diag_idx] = 0.0
    return out


def _apply_diag_mode_for_save(corr_abs: torch.Tensor, diag_mode: str) -> torch.Tensor:
    if diag_mode == "keep_raw":
        return corr_abs
    out = corr_abs.clone()
    c_out = int(out.shape[0])
    if c_out > 0:
        diag_idx = torch.arange(c_out, device=out.device)
        out[diag_idx, diag_idx] = 1.0
    return out


def _maybe_subsample_corr_abs(corr_abs: torch.Tensor, subsample: int, seed: int, layer_key: str) -> Tuple[torch.Tensor, Optional[List[int]]]:
    c_out = int(corr_abs.shape[0])
    if subsample <= 0 or subsample >= c_out:
        return corr_abs, None
    hash_seed = hashlib.sha256(f"{seed}:{layer_key}".encode("utf-8")).hexdigest()[:16]
    layer_seed = int(hash_seed, 16) % (2**31 - 1)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(layer_seed)
    idx = torch.randperm(c_out, generator=gen)[:subsample]
    idx = torch.sort(idx).values
    idx_dev = idx.to(device=corr_abs.device)
    reduced = corr_abs.index_select(0, idx_dev).index_select(1, idx_dev)
    return reduced, idx.tolist()


def _estimate_corr_abs_total_bytes(c_out_list: List[int], args) -> int:
    dtype = _corr_abs_dtype(args)
    itemsize = _dtype_nbytes(dtype)
    total = 0
    for c_out in c_out_list:
        side = c_out if args.adaptive_g_corr_abs_subsample <= 0 else min(c_out, args.adaptive_g_corr_abs_subsample)
        total += int(side) * int(side) * itemsize
    return total


def compute_corr_abs_from_cov(cov: torch.Tensor, args) -> torch.Tensor:
    c_out = int(cov.shape[0])
    if c_out > args.adaptive_g_max_cout:
        raise ValueError(f"C_out={c_out} exceeds adaptive_g_max_cout={args.adaptive_g_max_cout}")
    cov = 0.5 * (cov + cov.t())
    trace = torch.trace(cov).abs()
    if args.adaptive_g_eps_mode == "trace_scale":
        eps = float(args.adaptive_g_eps_est) * float(trace.item()) / max(1, c_out)
    else:
        eps = float(args.adaptive_g_eps_est)
    cov = cov + eps * torch.eye(c_out, dtype=cov.dtype, device=cov.device)
    diag = torch.diag(cov).clamp_min(1e-12)
    denom = torch.sqrt(diag).unsqueeze(1) * torch.sqrt(diag).unsqueeze(0)
    return torch.abs(cov / denom)


def estimate_layer_groups_from_corr_abs(corr_abs: torch.Tensor, args) -> dict:
    c_out = int(corr_abs.shape[0])
    if c_out > args.adaptive_g_max_cout:
        raise ValueError(f"C_out={c_out} exceeds adaptive_g_max_cout={args.adaptive_g_max_cout}")
    if c_out < 2:
        return {
            "c_out": c_out,
            "pairs": [],
            "singletons": list(range(c_out)),
            "pair_weights": {},
        }

    corr_for_match = _with_zero_diag(corr_abs)
    topk = min(args.adaptive_g_topk, c_out - 1)
    if topk <= 0:
        return {
            "c_out": c_out,
            "pairs": [],
            "singletons": list(range(c_out)),
            "pair_weights": {},
        }

    vals, idx = torch.topk(corr_for_match, k=topk, dim=1, largest=True, sorted=True)
    edge_map: Dict[Tuple[int, int], float] = {}
    for i in range(c_out):
        for t in range(topk):
            j = int(idx[i, t].item())
            w_ij = float(vals[i, t].item())
            if w_ij < args.adaptive_g_edge_threshold:
                continue
            a, b = (i, j) if i < j else (j, i)
            prev = edge_map.get((a, b), -1.0)
            if w_ij > prev:
                edge_map[(a, b)] = w_ij

    edges = [(w_ij, i, j) for (i, j), w_ij in edge_map.items()]
    edges = _stable_sort_edges(edges)
    max_pairs = min(args.adaptive_g_max_pairs_per_layer, c_out // 2)
    pairs, singletons = _greedy_match(c_out, edges, max_pairs)
    pair_weights = {}
    for i, j in pairs:
        pair_weights[f"{i}-{j}"] = float(edge_map.get((i, j), 0.0))
    return {
        "c_out": c_out,
        "pairs": pairs,
        "singletons": singletons,
        "pair_weights": pair_weights,
    }


def _corr_abs_debug_stats(corr_abs: torch.Tensor) -> Dict[str, float]:
    flat = corr_abs.reshape(-1)
    q = torch.quantile(flat, torch.tensor([0.5, 0.95, 0.99], dtype=flat.dtype, device=flat.device))
    return {
        "min": float(torch.min(flat).item()),
        "max": float(torch.max(flat).item()),
        "p50": float(q[0].item()),
        "p95": float(q[1].item()),
        "p99": float(q[2].item()),
        "nan_cnt": int(torch.isnan(flat).sum().item()),
        "inf_cnt": int(torch.isinf(flat).sum().item()),
    }


def _stable_seed_from_parts(*parts: object) -> int:
    raw = "|".join(str(x) for x in parts).encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2**31 - 1)


def effective_meta(args) -> Dict[str, object]:
    return {
        "base_model_id": args.model,
        "revision_hash": None,
        "tokenizer_name": args.model,
        "tokenizer_revision_hash": None,
        "calib_data_id": args.cal_dataset,
        "calib_snapshot_path_or_id": None,
        "tokenized_input_ids_hash": None,
        "loss_type": "obr",
        "amp_mode": "fp32",
        "grad_scaler_mode": "disabled",
        "seed": int(args.seed),
        "topk": int(args.adaptive_g_topk),
        "edge_threshold": float(args.adaptive_g_edge_threshold),
        "center": True,
        "corr": "abs",
        "sampling_method": "random_valid_tokens_fixed_seed",
        "token_sample": int(args.adaptive_g_token_sample),
        "max_batches": int(args.adaptive_g_max_batches),
        "eps_est": float(args.adaptive_g_eps_est),
        "eps_chol": float(args.adaptive_g_eps_chol),
        "eps_clip": float(args.adaptive_g_eps_clip),
        "eps_mode": args.adaptive_g_eps_mode,
        "fallback_norm_ratio": float(args.adaptive_g_fallback_norm_ratio),
        "calib_data_hash": getattr(args, "adaptive_g_calib_data_hash", None),
    }


def _safe_json_load(path: str, max_json_mb: int) -> dict:
    size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
    if size_mb > max_json_mb:
        raise ValidationError("size", [f"json_size_mb={size_mb:.2f} > {max_json_mb}"])
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _validate_layer_groups(layer_key: str, entry: dict, c_out: int) -> None:
    required = {"c_out", "pairs", "singletons"}
    missing = sorted(required - set(entry.keys()))
    if missing:
        raise ValidationError("structure", [f"{layer_key}:missing_keys={missing}"])

    if int(entry["c_out"]) != int(c_out):
        raise ValidationError("size", [f"{layer_key}:c_out={entry['c_out']} != {c_out}"])

    used = set()
    for pair in entry["pairs"]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValidationError("structure", [f"{layer_key}:invalid_pair={pair}"])
        i, j = int(pair[0]), int(pair[1])
        if not (0 <= i < j < c_out):
            raise ValidationError("structure", [f"{layer_key}:pair_oob=({i},{j})"])
        if i in used or j in used:
            raise ValidationError("structure", [f"{layer_key}:pair_endpoint_reused=({i},{j})"])
        used.add(i)
        used.add(j)

    for idx in entry["singletons"]:
        i = int(idx)
        if not (0 <= i < c_out):
            raise ValidationError("structure", [f"{layer_key}:singleton_oob={i}"])
        if i in used:
            raise ValidationError("structure", [f"{layer_key}:singleton_reused={i}"])
        used.add(i)

    if len(used) != c_out:
        missing = sorted(set(range(c_out)) - used)
        raise ValidationError("structure", [f"{layer_key}:coverage_missing={missing[:16]}"])


def load_groups(path: str, args, expected_meta: Dict[str, object]) -> Dict[str, dict]:
    enforce_scratch_path(path, args)
    payload = _safe_json_load(path, args.adaptive_g_max_json_mb)

    top_allowed = {"schema", "version", "meta", "layers"}
    extra_top = sorted(set(payload.keys()) - top_allowed)
    if extra_top:
        raise ValidationError("schema", [f"extra_top_keys={extra_top}"])

    if payload.get("schema") != SCHEMA_NAME:
        raise ValidationError("schema", [f"schema={payload.get('schema')}"])
    if int(payload.get("version", -1)) != SCHEMA_VERSION:
        raise ValidationError("schema", [f"version={payload.get('version')}"])

    if not isinstance(payload.get("layers"), dict):
        raise ValidationError("structure", ["layers must be dict"])

    meta = payload.get("meta", {})
    if not isinstance(meta, dict):
        raise ValidationError("meta", ["meta must be dict"])

    mismatches = []
    for k, v in expected_meta.items():
        if meta.get(k) != v:
            mismatches.append(f"{k}:expected={v},got={meta.get(k)}")
    if mismatches:
        raise ValidationError("meta", mismatches)

    if len(payload["layers"]) > args.adaptive_g_max_layers:
        logging.warning(
            "adaptive_g_pairs loaded layers_cnt=%d exceeds adaptive_g_max_layers=%d; runtime will process at most max_layers entries",
            len(payload["layers"]),
            args.adaptive_g_max_layers,
        )

    return payload["layers"]


def save_groups(path: str, layers_payload: Dict[str, dict], args, meta: Dict[str, object]) -> None:
    enforce_scratch_path(path, args)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "schema": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
        "meta": meta,
        "layers": layers_payload,
    }
    data = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    size_mb = len(data.encode("utf-8")) / (1024.0 * 1024.0)
    if size_mb > args.adaptive_g_max_json_mb:
        raise ValueError(f"groups json size {size_mb:.2f} MB exceeds {args.adaptive_g_max_json_mb} MB")
    with open(path, "w", encoding="utf-8") as f:
        f.write(data)


def _stable_sort_edges(edges: List[Tuple[float, int, int]]) -> List[Tuple[float, int, int]]:
    return sorted(edges, key=lambda x: (-x[0], x[1], x[2]))


def _greedy_match(c_out: int, edges: List[Tuple[float, int, int]], max_pairs: int) -> Tuple[List[List[int]], List[int]]:
    used = set()
    pairs: List[List[int]] = []
    for _, i, j in edges:
        if len(pairs) >= max_pairs:
            break
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        pairs.append([int(i), int(j)])

    pairs = sorted(pairs, key=lambda x: (x[0], x[1]))
    singletons = [idx for idx in range(c_out) if idx not in used]
    return pairs, singletons


def estimate_layer_groups_from_weights(weight: torch.Tensor, args) -> dict:
    c_out = int(weight.shape[0])
    if c_out > args.adaptive_g_max_cout:
        raise ValueError(f"C_out={c_out} exceeds adaptive_g_max_cout={args.adaptive_g_max_cout}")
    if c_out < 2:
        return {
            "c_out": c_out,
            "pairs": [],
            "singletons": list(range(c_out)),
            "pair_weights": {},
        }

    with torch.no_grad():
        w = weight.detach().float()
        norms = torch.norm(w, p=2, dim=1, keepdim=True).clamp_min(1e-12)
        wn = w / norms
        corr = torch.matmul(wn, wn.t()).abs_()

        diag = torch.arange(c_out, device=corr.device)
        corr[diag, diag] = 0.0

        topk = min(args.adaptive_g_topk, c_out - 1)
        if topk <= 0:
            return {
                "c_out": c_out,
                "pairs": [],
                "singletons": list(range(c_out)),
                "pair_weights": {},
            }
        vals, idx = torch.topk(corr, k=topk, dim=1, largest=True, sorted=True)

        edge_map: Dict[Tuple[int, int], float] = {}
        for i in range(c_out):
            for t in range(topk):
                j = int(idx[i, t].item())
                w_ij = float(vals[i, t].item())
                if w_ij < args.adaptive_g_edge_threshold:
                    continue
                a, b = (i, j) if i < j else (j, i)
                prev = edge_map.get((a, b), -1.0)
                if w_ij > prev:
                    edge_map[(a, b)] = w_ij

        edges = [(w_ij, i, j) for (i, j), w_ij in edge_map.items()]
        edges = _stable_sort_edges(edges)

    max_pairs = min(args.adaptive_g_max_pairs_per_layer, c_out // 2)
    pairs, singletons = _greedy_match(c_out, edges, max_pairs)
    pair_weights = {}
    for i, j in pairs:
        pair_weights[f"{i}-{j}"] = float(edge_map.get((i, j), 0.0))
    return {
        "c_out": c_out,
        "pairs": pairs,
        "singletons": singletons,
        "pair_weights": pair_weights,
    }


def estimate_layer_groups_from_cov(cov: torch.Tensor, args) -> dict:
    c_out = int(cov.shape[0])
    if c_out > args.adaptive_g_max_cout:
        raise ValueError(f"C_out={c_out} exceeds adaptive_g_max_cout={args.adaptive_g_max_cout}")
    if c_out < 2:
        return {
            "c_out": c_out,
            "pairs": [],
            "singletons": list(range(c_out)),
            "pair_weights": {},
        }
    corr_abs = compute_corr_abs_from_cov(cov, args)
    return estimate_layer_groups_from_corr_abs(corr_abs, args)


class AdaptiveGPairsRuntime:
    def __init__(self, args):
        self.args = args
        self.enabled = bool(args.adaptive_g_pairs)
        self.whitelist = parse_layer_whitelist(args.adaptive_g_layers)
        self.meta = effective_meta(args)
        self.loaded_layers: Dict[str, dict] = {}
        self.generated_layers: Dict[str, dict] = {}
        self.enabled_layers_count = 0
        self.missing_layer_fallback_count = 0

        if not self.enabled:
            return

        validate_adaptive_args(args)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        if args.adaptive_g_mode == "offline":
            if not args.adaptive_g_load_groups:
                raise ValueError("offline mode requires --adaptive_g_load_groups")
            try:
                self.loaded_layers = load_groups(args.adaptive_g_load_groups, args, self.meta)
            except ValidationError as err:
                self._disable_with_mismatch(err)
                self.loaded_layers = {}

        if args.adaptive_g_mode == "online":
            logging.warning(
                "adaptive_g_mode=online (debug): layers=%s token_sample=%d max_batches=%d",
                ",".join(self.whitelist),
                args.adaptive_g_token_sample,
                args.adaptive_g_max_batches,
            )

        logging.info(
            "adaptive_g_pairs effective args: mode=%s, missing_layer_policy=%s, topk=%d, edge_threshold=%.4f, layers=%s, max_layers=%d, max_cout=%d, max_pairs_per_layer=%d, max_json_mb=%d, eps_est=%.2e, eps_chol=%.2e, eps_clip=%.2e, fallback_norm_ratio=%.2f, shared_partition=%s, stat_dtype=%s, save_corr_abs=%s, corr_abs_dtype=%s, corr_abs_diag_mode=%s, corr_abs_subsample=%d, corr_abs_strict_io=%s, corr_abs_min_free_gb=%.2f",
            args.adaptive_g_mode,
            args.adaptive_g_missing_layer_policy,
            args.adaptive_g_topk,
            args.adaptive_g_edge_threshold,
            ",".join(self.whitelist),
            args.adaptive_g_max_layers,
            args.adaptive_g_max_cout,
            args.adaptive_g_max_pairs_per_layer,
            args.adaptive_g_max_json_mb,
            args.adaptive_g_eps_est,
            args.adaptive_g_eps_chol,
            args.adaptive_g_eps_clip,
            args.adaptive_g_fallback_norm_ratio,
            args.adaptive_g_shared_partition,
            args.adaptive_g_stat_dtype,
            str(args.adaptive_g_save_corr_abs),
            args.adaptive_g_corr_abs_dtype,
            args.adaptive_g_corr_abs_diag_mode,
            args.adaptive_g_corr_abs_subsample,
            str(bool(args.adaptive_g_corr_abs_strict_io)).lower(),
            args.adaptive_g_corr_abs_min_free_gb,
        )

    def _disable_with_mismatch(self, err: ValidationError) -> None:
        if not self.args.allow_groups_mismatch:
            raise err
        logging.warning("adaptive_g_pairs groups validation failed")
        logging.warning("failure_type=%s", err.failure_type)
        logging.warning("mismatch_fields=%s", err.mismatches)
        logging.warning("fallback_action=disable_adaptive_g_pairs")
        logging.warning("continue_reason=allow_groups_mismatch=true")
        self.enabled = False

    @staticmethod
    def _singleton_entry(c_out: int) -> dict:
        return {
            "c_out": int(c_out),
            "pairs": [],
            "singletons": list(range(int(c_out))),
            "pair_weights": {},
        }

    def resolve_layer_groups(self, layer_key: str, weight: torch.Tensor) -> Optional[dict]:
        if not self.enabled:
            return None
        if not layer_is_selected(layer_key, self.whitelist):
            return None
        if self.enabled_layers_count >= self.args.adaptive_g_max_layers:
            return None

        c_out = int(weight.shape[0])
        if c_out > self.args.adaptive_g_max_cout:
            raise ValueError(f"{layer_key} C_out={c_out} exceeds adaptive_g_max_cout={self.args.adaptive_g_max_cout}")

        try:
            if self.args.adaptive_g_mode == "offline":
                entry = self.loaded_layers.get(layer_key)
                if entry is None:
                    if self.args.adaptive_g_missing_layer_policy == "skip":
                        self.missing_layer_fallback_count += 1
                        logging.warning(
                            "adaptive_g_pairs missing layer groups entry; fallback_to_singleton=true layer=%s missing_layer_fallback_count=%d",
                            layer_key,
                            self.missing_layer_fallback_count,
                        )
                        entry = self._singleton_entry(c_out)
                    else:
                        raise ValidationError("structure", [f"missing_layer={layer_key}"])
            else:
                if layer_key in self.generated_layers:
                    entry = self.generated_layers[layer_key]
                elif self.args.adaptive_g_online_fallback == "weight":
                    entry = estimate_layer_groups_from_weights(weight, self.args)
                else:
                    raise ValidationError("structure", [f"missing_online_stats={layer_key}"])
                self.generated_layers[layer_key] = entry

            _validate_layer_groups(layer_key, entry, c_out)
            if len(entry["pairs"]) > self.args.adaptive_g_max_pairs_per_layer:
                raise ValidationError(
                    "size",
                    [f"{layer_key}:pairs_cnt={len(entry['pairs'])} > {self.args.adaptive_g_max_pairs_per_layer}"],
                )

        except ValidationError as err:
            self._disable_with_mismatch(err)
            return None

        self.enabled_layers_count += 1
        return entry

    def maybe_save_generated(self) -> Optional[str]:
        if not self.enabled:
            return None
        if self.missing_layer_fallback_count > 0:
            logging.warning(
                "adaptive_g_pairs missing-layer singleton fallbacks total=%d policy=%s",
                self.missing_layer_fallback_count,
                self.args.adaptive_g_missing_layer_policy,
            )
        if self.args.adaptive_g_mode != "online":
            return None
        if len(self.generated_layers) == 0:
            raise RuntimeError(
                "online requested but no groups generated (reason=no whitelisted layer matched or max_layers reached)"
            )

        save_path = self.args.adaptive_g_save_groups
        if not save_path:
            save_path = default_groups_output_path(self.args)
            logging.info("adaptive_g_pairs save_groups default path: %s", save_path)

        save_groups(save_path, self.generated_layers, self.args, self.meta)
        logging.info("adaptive_g_pairs groups saved: %s", save_path)
        return save_path


def build_stable_g_block_from_pair_weight(pair_weight: float, eps_est: float) -> torch.Tensor:
    corr = max(0.0, min(1.0, float(pair_weight)))
    g = torch.tensor([[1.0, corr], [corr, 1.0]], dtype=torch.float32)
    g[0, 0] += eps_est
    g[1, 1] += eps_est
    return g


def extract_pair_weights(entry: dict) -> Dict[Tuple[int, int], float]:
    raw = entry.get("pair_weights", {})
    out: Dict[Tuple[int, int], float] = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        try:
            i_str, j_str = k.split("-")
            i, j = int(i_str), int(j_str)
            if i < j:
                out[(i, j)] = float(v)
        except Exception:
            continue
    return out


def _build_online_trainloader(model, args):
    import data_utils
    return data_utils.get_loaders(
        args.cal_dataset,
        nsamples=args.adaptive_g_max_batches,
        seed=args.seed,
        model=args.model,
        seqlen=model.seqlen,
        hf_token=getattr(args, "hf_token", None),
        eval_mode=False,
    )


def _process_one_module_online(
    model,
    layer_key: str,
    module: torch.nn.Module,
    args,
    run_device: torch.device,
    corr_abs_dir: Optional[str],
    corr_dtype: torch.dtype,
    manifest: Optional[dict],
    manifest_path: Optional[str],
    data_hash,
    update_data_hash: bool,
) -> Tuple[dict, dict]:
    stat_dtype = _stat_dtype(args)
    c_out = int(module.weight.shape[0])
    stats_sum = torch.zeros(c_out, dtype=stat_dtype)
    stats_xtx = torch.zeros((c_out, c_out), dtype=stat_dtype)
    stats_n = 0
    processed_batches = 0
    forward_out = {}

    def _hook(_module, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        t.retain_grad()
        forward_out["out"] = t

    handle = module.register_forward_hook(_hook)
    model.train(False)
    model.zero_grad(set_to_none=True)
    try:
        trainloader = _build_online_trainloader(model, args)
        for batch in trainloader:
            if processed_batches >= args.adaptive_g_max_batches:
                break
            input_ids = batch[0].to(run_device)
            if update_data_hash:
                data_hash.update(input_ids.detach().cpu().numpy().tobytes())
            model.zero_grad(set_to_none=True)
            forward_out.clear()
            outputs = model(input_ids=input_ids, labels=input_ids)
            outputs.loss.backward()

            out = forward_out.get("out")
            if out is not None and out.grad is not None:
                delta = out.grad.detach().reshape(-1, out.shape[-1]).float()
                n_valid = int(delta.shape[0])
                if n_valid > 0:
                    k = min(args.adaptive_g_token_sample, n_valid)
                    if k > 0:
                        if k < n_valid:
                            seed_i = _stable_seed_from_parts(args.seed, layer_key, processed_batches)
                            gen = torch.Generator(device="cpu")
                            gen.manual_seed(seed_i)
                            perm = torch.randperm(n_valid, generator=gen, device="cpu")[:k].to(delta.device)
                            sampled = delta[perm]
                        else:
                            sampled = delta
                            k = n_valid
                        sampled_cpu = sampled.to(dtype=stat_dtype, device="cpu")
                        stats_sum += sampled_cpu.sum(dim=0)
                        stats_xtx += sampled_cpu.t().matmul(sampled_cpu)
                        stats_n += int(k)
            processed_batches += 1
    finally:
        handle.remove()

    if update_data_hash:
        args.adaptive_g_calib_data_hash = data_hash.hexdigest()

    if stats_n <= 0:
        if args.adaptive_g_online_fallback == "weight":
            entry = estimate_layer_groups_from_weights(module.weight.data, args)
        else:
            raise RuntimeError(
                f"online requested but no groups generated (reason=no valid sampled delta for {layer_key})"
            )
        module_manifest = {
            "layer_key": layer_key,
            "status": "skipped_no_cov",
            "path": None,
            "shape": None,
            "dtype": args.adaptive_g_corr_abs_dtype,
            "subsample": int(args.adaptive_g_corr_abs_subsample),
            "sampled_indices": None,
            "file_bytes": 0,
            "save_ms": 0.0,
            "c_out": c_out,
            "token_sample": int(args.adaptive_g_token_sample),
            "batches": int(processed_batches),
            "n_tokens": int(stats_n),
            "error": None,
        }
        del stats_sum, stats_xtx
        gc.collect()
        return entry, module_manifest

    mean = stats_sum / float(stats_n)
    exx = stats_xtx / float(stats_n)
    cov = exx - torch.outer(mean, mean)
    corr_abs = compute_corr_abs_from_cov(cov, args)
    entry = estimate_layer_groups_from_corr_abs(corr_abs, args)

    module_manifest = {
        "layer_key": layer_key,
        "status": "skipped",
        "path": None,
        "shape": None,
        "dtype": args.adaptive_g_corr_abs_dtype,
        "subsample": int(args.adaptive_g_corr_abs_subsample),
        "sampled_indices": None,
        "file_bytes": 0,
        "save_ms": 0.0,
        "c_out": c_out,
        "token_sample": int(args.adaptive_g_token_sample),
        "batches": int(processed_batches),
        "n_tokens": int(stats_n),
        "error": None,
    }

    if corr_abs_dir is not None:
        try:
            if not torch.isfinite(corr_abs).all():
                raise RuntimeError(f"corr_abs contains NaN/Inf for layer={layer_key}")
            corr_save = _apply_diag_mode_for_save(corr_abs, args.adaptive_g_corr_abs_diag_mode)
            corr_save, sampled_indices = _maybe_subsample_corr_abs(
                corr_save, int(args.adaptive_g_corr_abs_subsample), int(args.seed), layer_key
            )
            if getattr(args, "adaptive_g_corr_abs_debug_stats", False):
                dbg = _corr_abs_debug_stats(corr_save)
                logging.info(
                    "adaptive_g corr_abs stats layer=%s min=%.6f max=%.6f p50=%.6f p95=%.6f p99=%.6f nan=%d inf=%d",
                    layer_key,
                    dbg["min"],
                    dbg["max"],
                    dbg["p50"],
                    dbg["p95"],
                    dbg["p99"],
                    dbg["nan_cnt"],
                    dbg["inf_cnt"],
                )
            tensor_to_save = corr_save.detach().to(device="cpu", dtype=corr_dtype)
            file_name = _sanitize_layer_key_for_filename(layer_key)
            out_path = os.path.join(corr_abs_dir, file_name)
            payload = {
                "tensor": tensor_to_save,
                "meta": {
                    "layer_key": layer_key,
                    "c_out": c_out,
                    "token_sample": int(args.adaptive_g_token_sample),
                    "max_batches": int(args.adaptive_g_max_batches),
                    "seed": int(args.seed),
                    "edge_threshold": float(args.adaptive_g_edge_threshold),
                    "topk": int(args.adaptive_g_topk),
                    "eps_est": float(args.adaptive_g_eps_est),
                    "eps_mode": args.adaptive_g_eps_mode,
                    "diag_mode": args.adaptive_g_corr_abs_diag_mode,
                    "subsample": int(args.adaptive_g_corr_abs_subsample),
                    "sampled_indices": sampled_indices,
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    "base_model_id": args.model,
                    "calib_data_hash": getattr(args, "adaptive_g_calib_data_hash", None),
                    "git_hash": manifest["run"]["git_hash"] if manifest else None,
                },
            }
            t0 = time.perf_counter()
            torch.save(payload, out_path)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            file_bytes = os.path.getsize(out_path)
            module_manifest["status"] = "ok"
            module_manifest["path"] = out_path
            module_manifest["shape"] = list(tensor_to_save.shape)
            module_manifest["sampled_indices"] = sampled_indices
            module_manifest["file_bytes"] = int(file_bytes)
            module_manifest["save_ms"] = float(elapsed_ms)
            logging.info(
                "adaptive_g corr_abs saved layer=%s c_out=%d token_sample=%d batches=%d path=%s shape=%s dtype=%s file_mb=%.2f elapsed_ms=%.2f",
                layer_key,
                c_out,
                int(args.adaptive_g_token_sample),
                int(processed_batches),
                out_path,
                tuple(tensor_to_save.shape),
                str(tensor_to_save.dtype).replace("torch.", ""),
                file_bytes / (1024.0 * 1024.0),
                elapsed_ms,
            )
        except Exception as err:
            module_manifest["status"] = "error"
            module_manifest["error"] = str(err)
            msg = f"adaptive_g corr_abs save failed layer={layer_key} err={err}"
            if args.adaptive_g_corr_abs_strict_io:
                if manifest is not None and manifest_path is not None:
                    manifest["modules"].append(module_manifest)
                    _write_manifest_json(manifest_path, manifest)
                raise RuntimeError(msg)
            logging.warning("%s continue=true", msg)

    del stats_sum, stats_xtx, mean, exx, cov, corr_abs
    gc.collect()
    return entry, module_manifest


def generate_online_groups_from_model_or_raise(model, args) -> str:
    if not args.adaptive_g_pairs or args.adaptive_g_mode != "online":
        raise RuntimeError("generate_online_groups_from_model_or_raise requires adaptive_g_pairs online mode")

    runtime = AdaptiveGPairsRuntime(args)
    if not runtime.enabled:
        raise RuntimeError("adaptive_g_pairs runtime is disabled")

    layers_name, layers = _get_model_layers_for_adaptive_g(model)
    if layers is None:
        raise RuntimeError(
            "online groups generation requires transformer layers; tried: "
            "model.model.layers, model.layers, model.model.decoder.layers, model.decoder.layers, decoder.layers"
        )
    logging.info("adaptive_g online: using layers container '%s'", layers_name)

    import quant_utils  # local import to avoid circular import at module load time

    sequential = [
        ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
        ["self_attn.o_proj"],
        ["mlp.up_proj", "mlp.gate_proj"],
        ["mlp.down_proj"],
    ]

    layer_modules = []
    for layer_idx, layer in enumerate(layers):
        full = quant_utils.find_qlayers(layer, layers=[torch.nn.Linear])
        for names in sequential:
            for base_name in names:
                name = _resolve_linear_name(full, base_name)
                if name is None:
                    continue
                layer_key = "model.layers.%d.%s" % (layer_idx, name)
                if not layer_is_selected(layer_key, runtime.whitelist):
                    continue
                if len(layer_modules) >= args.adaptive_g_max_layers:
                    break
                module = full[name]
                c_out = int(module.weight.shape[0])
                if c_out > args.adaptive_g_max_cout:
                    raise RuntimeError(
                        f"{layer_key} C_out={c_out} exceeds adaptive_g_max_cout={args.adaptive_g_max_cout}"
                    )
                layer_modules.append((layer_key, module))
            if len(layer_modules) >= args.adaptive_g_max_layers:
                break
        if len(layer_modules) >= args.adaptive_g_max_layers:
            break

    if len(layer_modules) == 0:
        raise RuntimeError(
            "online requested but no groups generated (reason=no whitelisted layer matched or max_layers reached)"
        )

    corr_abs_dir = resolve_corr_abs_output_dir(args)
    manifest = None
    manifest_path = None
    corr_dtype = _corr_abs_dtype(args)
    estimated_total_bytes = 0
    reserve_bytes = 10 * 1024 * 1024 * 1024
    if corr_abs_dir is not None:
        enforce_scratch_path(corr_abs_dir, args)
        os.makedirs(corr_abs_dir, exist_ok=True)
        c_out_list = [int(module.weight.shape[0]) for _, module in layer_modules]
        estimated_total_bytes = _estimate_corr_abs_total_bytes(c_out_list, args)
        free_bytes_before = shutil.disk_usage(corr_abs_dir).free
        free_gb = free_bytes_before / (1024.0 ** 3)
        min_free_gb = float(args.adaptive_g_corr_abs_min_free_gb)
        df_snapshot = _df_h_snapshot(corr_abs_dir)
        logging.info(
            "adaptive_g corr_abs preflight: files=%d est_total_gb=%.2f free_gb=%.2f min_free_gb=%.2f strict_io=%s reserve_gb=%.2f",
            len(layer_modules),
            estimated_total_bytes / (1024.0 ** 3),
            free_gb,
            min_free_gb,
            str(bool(args.adaptive_g_corr_abs_strict_io)).lower(),
            reserve_bytes / (1024.0 ** 3),
        )
        logging.info("adaptive_g corr_abs preflight df -h:\n%s", df_snapshot)
        if free_bytes_before < estimated_total_bytes + reserve_bytes:
            raise RuntimeError(
                "adaptive_g corr_abs preflight failed: free space is lower than estimated_total_bytes + reserve_bytes"
            )
        if min_free_gb > 0.0 and free_gb < min_free_gb:
            raise RuntimeError(
                f"adaptive_g corr_abs preflight failed: free_gb={free_gb:.2f} < adaptive_g_corr_abs_min_free_gb={min_free_gb:.2f}"
            )

        manifest_path = os.path.join(corr_abs_dir, "manifest.json")
        manifest = {
            "schema": "adaptive_g_corr_abs_manifest",
            "version": CORR_ABS_MANIFEST_VERSION,
            "run": {
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "save_name": args.save_name,
                "base_model_id": args.model,
                "git_hash": _git_hash_or_none(),
                "token_sample": int(args.adaptive_g_token_sample),
                "max_batches": int(args.adaptive_g_max_batches),
                "topk": int(args.adaptive_g_topk),
                "edge_threshold": float(args.adaptive_g_edge_threshold),
                "eps_est": float(args.adaptive_g_eps_est),
                "eps_mode": args.adaptive_g_eps_mode,
                "stat_dtype": args.adaptive_g_stat_dtype,
                "diag_mode": args.adaptive_g_corr_abs_diag_mode,
                "dtype": args.adaptive_g_corr_abs_dtype,
                "subsample": int(args.adaptive_g_corr_abs_subsample),
                "strict_io": bool(args.adaptive_g_corr_abs_strict_io),
                "expected_files": len(layer_modules),
                "estimated_total_bytes": int(estimated_total_bytes),
                "estimated_total_gb": estimated_total_bytes / (1024.0 ** 3),
                "free_bytes_before": int(free_bytes_before),
                "free_gb_before": free_gb,
                "min_free_gb_threshold": min_free_gb,
                "df_snapshot": df_snapshot,
            },
            "modules": [],
        }
        _write_manifest_json(manifest_path, manifest)

    data_hash = hashlib.sha256()
    original_device = next(model.parameters()).device
    run_device = torch.device("cuda:0") if torch.cuda.is_available() else original_device
    moved_for_online = run_device != original_device
    if moved_for_online:
        model.to(run_device)

    try:
        for idx, (layer_key, module) in enumerate(layer_modules):
            entry, module_manifest = _process_one_module_online(
                model=model,
                layer_key=layer_key,
                module=module,
                args=args,
                run_device=run_device,
                corr_abs_dir=corr_abs_dir,
                corr_dtype=corr_dtype,
                manifest=manifest,
                manifest_path=manifest_path,
                data_hash=data_hash,
                update_data_hash=(idx == 0),
            )
            if idx == 0:
                args.adaptive_g_calib_data_hash = data_hash.hexdigest()
                runtime.meta["calib_data_hash"] = args.adaptive_g_calib_data_hash
                if manifest is not None:
                    manifest["run"]["calib_data_hash"] = args.adaptive_g_calib_data_hash
            runtime.generated_layers[layer_key] = entry
            if manifest is not None:
                manifest["modules"].append(module_manifest)
                try:
                    _write_manifest_json(manifest_path, manifest)
                except Exception as err:
                    msg = f"adaptive_g corr_abs manifest write failed path={manifest_path} err={err}"
                    if args.adaptive_g_corr_abs_strict_io:
                        raise RuntimeError(msg)
                    logging.warning("%s continue=true", msg)
    finally:
        if moved_for_online:
            model.to(original_device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    args.adaptive_g_calib_data_hash = data_hash.hexdigest()
    runtime.meta["calib_data_hash"] = args.adaptive_g_calib_data_hash
    if manifest is not None:
        fail_cnt = sum(1 for x in manifest["modules"] if x.get("status") == "error")
        skip_cnt = sum(1 for x in manifest["modules"] if str(x.get("status", "")).startswith("skipped"))
        ok_cnt = sum(1 for x in manifest["modules"] if x.get("status") == "ok")
        manifest["summary"] = {
            "ok_cnt": int(ok_cnt),
            "skip_cnt": int(skip_cnt),
            "fail_cnt": int(fail_cnt),
            "total_cnt": int(len(manifest["modules"])),
        }
        _write_manifest_json(manifest_path, manifest)
        logging.info(
            "adaptive_g corr_abs summary: total=%d ok=%d skipped=%d failed=%d manifest=%s",
            len(manifest["modules"]),
            ok_cnt,
            skip_cnt,
            fail_cnt,
            manifest_path,
        )

    if len(runtime.generated_layers) == 0:
        raise RuntimeError(
            "online requested but no groups generated (reason=no whitelisted layer matched or max_layers reached)"
        )

    save_path = runtime.maybe_save_generated()
    if save_path is None:
        raise RuntimeError("online groups save skipped unexpectedly")
    if not os.path.exists(save_path):
        raise RuntimeError(f"online groups save failed: file not found at {save_path}")
    if os.path.getsize(save_path) == 0:
        raise RuntimeError(f"online groups save failed: empty file at {save_path}")
    return save_path
