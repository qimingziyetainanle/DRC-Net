#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_05B_baseline_score_development.py
====================================

Development-only, method-specific anomaly-score selection for the frozen
10-method V3 baseline suite.

09_05B fixes two limitations of 09_05 V1.0:
  1) score selection is performed with TRAIN-FIT-ONLY development replicas,
     so the development background is not part of replica fitting;
  2) Dev-A / Dev-B / Dev-Eval are all carved from Train-select and therefore
     calibration and controlled evaluation live in the same unseen development
     regime for the replica.

The final 100 full-Train checkpoints are NEVER retrained or modified. After a
candidate is selected from replica development results, the same score formula
is transferred to the frozen full-Train checkpoints and checked on formal
normal-only Val-A / Val-B. No Test/V8 rows, V8 anchors, V8 labels, V8 metrics,
or 09_04 outputs are read.

Formal V8 protocol remains unchanged:
    selected raw score
      -> fresh normal Val-A empirical-tail calibration
      -> fresh normal Val-B Q0.99 threshold
      -> V8-R only after score freeze

Development tiers use amplitudes 5.0 / 3.0 / 1.5, matching the formal tier
semantics, but development anchors and perturbation profiles are independent
and lie entirely before formal Val-A/Val-B/Test.

IMPORTANT
---------
Easy Window-F1 >= 0.50 and Easy FAR <= 0.05 are DEVELOPMENT implementation-
quality gates only. They are not expected V8 metrics and are never checked on
V8 inside this script.

Default output:
    09_baseline_score_diagnostics_V1_0/outputs_09_05B/

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


SCRIPT_VERSION = "09_05B_BASELINE_SCORE_DEVELOPMENT_V1_0"
TRAIN_SCRIPT_VERSION = "02_BASELINES_V3_V8R_TRAIN_ONLY_V1_0"
BENCHMARK_FP = "0553ed4c091a08f63264d49484f1c54f049724c288e9f3d67821e398691fffe2"
PROTOCOL_FP = "8cf622f765d81badfb985b9cf7aec64e7bf074935a4745d5fddd36e61314ce37"

METHODS = (
    "AE", "LSTM-AE", "InterFusion", "AnomalyTransformer", "GANF",
    "MTGFlow", "MEMTO", "SARAD", "CATCH", "MSHTrans",
)
SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
TIERS = ("Easy", "Moderate", "Hard")

DEV_DURATION = 60
DEV_TIER_COEFF = {"Easy": 5.0, "Moderate": 3.0, "Hard": 1.5}
DEV_EASY_F1_GATE = 0.50
DEV_EASY_FAR_GATE = 0.05
TRAIN_REFERENCE_MAX = 12000
DEV_A_FRACTION = 0.20
DEV_B_FRACTION = 0.20
DEV_MIN_EVENT_GAP = 105
TRANSFER_EXCEED_MIN = 0.003
TRANSFER_EXCEED_MAX = 0.020
TRANSFER_ZERO_EXCEED_SEEDS_MAX = 1

RAW_NAMES = ("T", "U_A", "U_B", "U_C", "I_A", "I_B", "I_C")


# =============================================================================
# Utilities
# =============================================================================

def load_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        y = float(x)
        return y if np.isfinite(y) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    return x


def dump_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, ensure_ascii=False, indent=2)
    os.replace(str(tmp), str(path))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical_sha(obj: Any) -> str:
    raw = json.dumps(
        jsonable(obj), ensure_ascii=False, sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import %s" % path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def mean_std(vals: Sequence[Any]) -> Tuple[Optional[float], Optional[float], int]:
    a = []
    for v in vals:
        try:
            z = float(v)
        except Exception:
            continue
        if np.isfinite(z):
            a.append(z)
    x = np.asarray(a, dtype=np.float64)
    if len(x) == 0:
        return None, None, 0
    return (
        float(np.mean(x)),
        float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        int(len(x)),
    )


def robust_center_scale(x: np.ndarray, axis=0) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    c = np.median(x, axis=axis)
    mad = 1.4826 * np.median(np.abs(x - np.expand_dims(c, axis=axis)), axis=axis)
    q25 = np.quantile(x, 0.25, axis=axis)
    q75 = np.quantile(x, 0.75, axis=axis)
    iqr = (q75 - q25) / 1.3489795003921634
    sd = np.std(x, axis=axis)
    s = np.where(np.isfinite(mad) & (mad > 1e-10), mad, iqr)
    s = np.where(np.isfinite(s) & (s > 1e-10), s, sd)
    s = np.where(np.isfinite(s) & (s > 1e-10), s, 1.0)
    return np.asarray(c, np.float64), np.asarray(s, np.float64)


def robust_sigma_1d(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        raise RuntimeError("Too few finite points for robust scale")
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    q25, q75 = np.quantile(x, [0.25, 0.75])
    iqr = (q75 - q25) / 1.3489795003921634
    sd = np.std(x)
    for s in (mad, iqr, sd):
        if np.isfinite(s) and s > 1e-10:
            return float(s)
    raise RuntimeError("Robust scale collapsed")


def topk_np(x: np.ndarray, k: int, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, np.float64)
    kk = min(int(k), int(x.shape[axis]))
    idx = x.shape[axis] - kk
    part = np.partition(x, idx, axis=axis)
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(idx, None)
    return np.mean(part[tuple(sl)], axis=axis)


def causal_post(x: np.ndarray, starts: np.ndarray, mode: str) -> np.ndarray:
    """Causal smoothing only; reset when strict starts are not consecutive."""
    a = np.asarray(x, np.float64)
    s = np.asarray(starts, np.int64)
    if mode == "none":
        return a.copy()
    if mode == "cmean3":
        k = 3
    elif mode == "cmean5":
        k = 5
    else:
        raise ValueError("Unknown post transform: %s" % mode)
    out = np.empty_like(a)
    seg_start = 0
    for i in range(len(a)):
        if i == 0 or int(s[i]) != int(s[i - 1]) + 1:
            seg_start = i
        j = max(seg_start, i - k + 1)
        out[i] = float(np.mean(a[j:i + 1]))
    return out


# =============================================================================
# Predeclared score candidates
# =============================================================================

def F(cid: str, components: Sequence[str], weights: Sequence[float],
      kind: str = "single", post: str = "none") -> Dict[str, Any]:
    return {
        "id": cid,
        "kind": kind,
        "components": list(components),
        "weights": [float(w) for w in weights],
        "post": post,
    }


CANDIDATES: Dict[str, List[Dict[str, Any]]] = {
    "AE": [
        F("AE_NATIVE", ["NATIVE_SCORE"], [1]),
        F("AE_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("AE_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("AE_REC_LAST_TOP3", ["REC_LAST_TOP3"], [1]),
        F("AE_REC_LAST_MAX", ["REC_LAST_MAX"], [1]),
        F("AE_REC_T5_MEAN_TOP3", ["REC_T5_MEAN_TOP3"], [1]),
        F("AE_REC_T5_MAX_TOP3", ["REC_T5_MAX_TOP3"], [1]),
        F("AE_REC_T10_MEAN_TOP3", ["REC_T10_MEAN_TOP3"], [1]),
        F("AE_REC_T10_MAX_TOP3", ["REC_T10_MAX_TOP3"], [1]),
    ],
    "LSTM-AE": [
        F("LSTMAE_NATIVE", ["NATIVE_SCORE"], [1]),
        F("LSTMAE_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("LSTMAE_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("LSTMAE_REC_LAST_TOP3", ["REC_LAST_TOP3"], [1]),
        F("LSTMAE_REC_LAST_MAX", ["REC_LAST_MAX"], [1]),
        F("LSTMAE_REC_T5_MEAN_TOP3", ["REC_T5_MEAN_TOP3"], [1]),
        F("LSTMAE_REC_T5_MAX_TOP3", ["REC_T5_MAX_TOP3"], [1]),
        F("LSTMAE_REC_T10_MEAN_TOP3", ["REC_T10_MEAN_TOP3"], [1]),
    ],
    "InterFusion": [
        F("IF_NATIVE", ["NATIVE_SCORE"], [1]),
        F("IF_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("IF_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("IF_REC_LAST_TOP3", ["REC_LAST_TOP3"], [1]),
        F("IF_REC_LAST_MAX", ["REC_LAST_MAX"], [1]),
        F("IF_REC_T5_MAX_TOP3", ["REC_T5_MAX_TOP3"], [1]),
        F("IF_KL_LAST", ["KL_LAST"], [1]),
        F("IF_KL_T5_MAX", ["KL_T5_MAX"], [1]),
        F("IF_FUSE_REC5_KL5_80_20", ["REC_T5_MEAN_TOP3", "KL_T5_MEAN"], [.8, .2], "robust_fusion"),
        F("IF_FUSE_REC5_KL5_70_30", ["REC_T5_MEAN_TOP3", "KL_T5_MEAN"], [.7, .3], "robust_fusion"),
    ],
    "AnomalyTransformer": [
        F("AT_NATIVE", ["NATIVE_SCORE"], [1]),
        F("AT_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("AT_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("AT_ENERGY_LAST", ["ENERGY_LAST"], [1]),
        F("AT_ENERGY_T5_MEAN", ["ENERGY_T5_MEAN"], [1]),
        F("AT_ENERGY_T5_MAX", ["ENERGY_T5_MAX"], [1]),
        F("AT_ENERGY_T10_MEAN", ["ENERGY_T10_MEAN"], [1]),
        F("AT_ENERGY_T10_MAX", ["ENERGY_T10_MAX"], [1]),
        F("AT_ENERGY_T20_MEAN", ["ENERGY_T20_MEAN"], [1]),
        F("AT_RECERR_LAST", ["RECERR_LAST"], [1]),
    ],
    "GANF": [
        F("GANF_NATIVE", ["NATIVE_SCORE"], [1]),
        F("GANF_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("GANF_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("GANF_NLL_RAW", ["NLL_RAW"], [1]),
        F("GANF_BASE_ENERGY", ["FLOW_BASE_ENERGY"], [1]),
        F("GANF_NEG_LOGDET", ["FLOW_NEG_LOGDET"], [1]),
        F("GANF_LATENT_MAX", ["FLOW_LATENT_ABS_MAX"], [1]),
        F("GANF_CONTEXT", ["CONTEXT_NOVELTY"], [1]),
        F("GANF_FUSE_NLL_CTX_90_10", ["NLL_RAW", "CONTEXT_NOVELTY"], [.9, .1], "robust_fusion"),
        F("GANF_FUSE_NLL_CTX_80_20", ["NLL_RAW", "CONTEXT_NOVELTY"], [.8, .2], "robust_fusion"),
    ],
    "MTGFlow": [
        F("MTGFLOW_NATIVE", ["NATIVE_SCORE"], [1]),
        F("MTGFLOW_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("MTGFLOW_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("MTGFLOW_NLL_RAW", ["NLL_RAW"], [1]),
        F("MTGFLOW_BASE_ENERGY", ["FLOW_BASE_ENERGY"], [1]),
        F("MTGFLOW_NEG_LOGDET", ["FLOW_NEG_LOGDET"], [1]),
        F("MTGFLOW_LATENT_MAX", ["FLOW_LATENT_ABS_MAX"], [1]),
        F("MTGFLOW_CONTEXT", ["CONTEXT_NOVELTY"], [1]),
        F("MTGFLOW_GRAPH_DEV", ["GRAPH_DEV"], [1]),
        F("MTGFLOW_FUSE_NLL_GRAPH_90_10", ["NLL_RAW", "GRAPH_DEV"], [.9, .1], "robust_fusion"),
        F("MTGFLOW_FUSE_NLL_GRAPH_80_20", ["NLL_RAW", "GRAPH_DEV"], [.8, .2], "robust_fusion"),
        F("MTGFLOW_FUSE_NLL_CTX_GRAPH_80_10_10", ["NLL_RAW", "CONTEXT_NOVELTY", "GRAPH_DEV"], [.8, .1, .1], "robust_fusion"),
    ],
    "MEMTO": [
        F("MEMTO_NATIVE", ["NATIVE_SCORE"], [1]),
        F("MEMTO_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("MEMTO_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("MEMTO_REC_LAST_TOP3", ["REC_LAST_TOP3"], [1]),
        F("MEMTO_REC_LAST_MAX", ["REC_LAST_MAX"], [1]),
        F("MEMTO_REC_T5_MAX_TOP3", ["REC_T5_MAX_TOP3"], [1]),
        F("MEMTO_MEM_LAST", ["MEM_LAST"], [1]),
        F("MEMTO_MEM_T5_MEAN", ["MEM_T5_MEAN"], [1]),
        F("MEMTO_MEM_T5_MAX", ["MEM_T5_MAX"], [1]),
        F("MEMTO_FUSE_REC5_MEM5_70_30", ["REC_T5_MEAN_TOP3", "MEM_T5_MEAN"], [.7, .3], "robust_fusion"),
        F("MEMTO_FUSE_REC5_MEM5_80_20", ["REC_T5_MEAN_TOP3", "MEM_T5_MEAN"], [.8, .2], "robust_fusion"),
    ],
    "SARAD": [
        F("SARAD_NATIVE", ["NATIVE_SCORE"], [1]),
        F("SARAD_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("SARAD_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("SARAD_PRED_MEAN", ["PRED_MEAN"], [1]),
        F("SARAD_PRED_TOP3", ["PRED_TOP3"], [1]),
        F("SARAD_PRED_MAX", ["PRED_MAX"], [1]),
        F("SARAD_PRED_ROBUST_TOP3", ["PRED_ROBUST_TOP3"], [1]),
        F("SARAD_ASSOC_MATRIX_DEV", ["ASSOC_MATRIX_DEV"], [1]),
        F("SARAD_ASSOC_ENTROPY_DEV", ["ASSOC_ENTROPY_DEV"], [1]),
        F("SARAD_FUSE_PRED_ASSOC_80_20", ["PRED_MAX", "ASSOC_MATRIX_DEV"], [.8, .2], "robust_fusion"),
        F("SARAD_FUSE_PRED_ASSOC_70_30", ["PRED_MAX", "ASSOC_MATRIX_DEV"], [.7, .3], "robust_fusion"),
    ],
    "CATCH": [
        F("CATCH_NATIVE", ["NATIVE_SCORE"], [1]),
        F("CATCH_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("CATCH_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("CATCH_REC_LAST_TOP3", ["REC_LAST_TOP3"], [1]),
        F("CATCH_REC_LAST_MAX", ["REC_LAST_MAX"], [1]),
        F("CATCH_REC_T5_MAX_TOP3", ["REC_T5_MAX_TOP3"], [1]),
        F("CATCH_FREQ_MEAN", ["FREQ_MEAN"], [1]),
        F("CATCH_FREQ_CH_TOP3", ["FREQ_CH_TOP3"], [1]),
        F("CATCH_FREQ_TOP10", ["FREQ_TOP10"], [1]),
        F("CATCH_FREQ_MAX", ["FREQ_MAX"], [1]),
        F("CATCH_FREQ_ROBUST_CH_TOP3", ["FREQ_ROBUST_CH_TOP3"], [1]),
        F("CATCH_MASK_DEV", ["MASK_DEV"], [1]),
        F("CATCH_FUSE_REC_FREQ_75_25", ["REC_LAST_TOP3", "FREQ_CH_TOP3"], [.75, .25], "robust_fusion"),
        F("CATCH_FUSE_RECMAX_FREQ_75_25", ["REC_LAST_MAX", "FREQ_TOP10"], [.75, .25], "robust_fusion"),
        F("CATCH_FUSE_REC_FREQ_MASK_70_25_05", ["REC_LAST_TOP3", "FREQ_CH_TOP3", "MASK_DEV"], [.70, .25, .05], "robust_fusion"),
    ],
    "MSHTrans": [
        F("MSHTRANS_NATIVE", ["NATIVE_SCORE"], [1]),
        F("MSHTRANS_NATIVE_CMEAN3", ["NATIVE_SCORE"], [1], post="cmean3"),
        F("MSHTRANS_NATIVE_CMEAN5", ["NATIVE_SCORE"], [1], post="cmean5"),
        F("MSHTRANS_PRED_MEAN", ["PRED_MEAN"], [1]),
        F("MSHTRANS_PRED_TOP3", ["PRED_TOP3"], [1]),
        F("MSHTRANS_PRED_MAX", ["PRED_MAX"], [1]),
        F("MSHTRANS_PRED_ROBUST_TOP3", ["PRED_ROBUST_TOP3"], [1]),
    ],
}


def candidate_map(method: str) -> Dict[str, Dict[str, Any]]:
    return {x["id"]: x for x in CANDIDATES[method]}


# =============================================================================
# Project identity / boundaries
# =============================================================================

def resolve_root(script_path: Path, explicit: Optional[str]) -> Path:
    root = Path(explicit).expanduser().resolve() if explicit else script_path.parent.parent.resolve()
    req = [
        root / "730T.csv",
        root / "730V.csv",
        root / "02_baselines_V1_0" / "02_baselines.py",
        root / "02_baselines_V1_0" / "02_baselines_V3.py",
        root / "02_baselines_V1_0" / "outputs" / "02_BASELINES_V3_10SEED_SUMMARY.json",
        root / "02_baselines_V1_0" / "outputs" / "02_V3_STARTUP_AUDIT.json",
    ]
    miss = [str(p) for p in req if not p.exists()]
    if miss:
        raise FileNotFoundError("Invalid project root; missing:\n- " + "\n- ".join(miss))
    return root


def selected_epoch_report(root: Path, method: str, seed: int) -> Tuple[int, Path, Dict[str, Any]]:
    p = root / "02_baselines_V1_0" / "outputs" / method / ("seed_%d" % seed) / ("seed_%d_report.json" % seed)
    if not p.exists():
        raise FileNotFoundError(p)
    r = load_json(p)
    if r.get("status") != "COMPLETE" or r.get("script_version") != TRAIN_SCRIPT_VERSION:
        raise RuntimeError("Incompatible V3 seed report: %s" % p)
    ep = int(r.get("selected_epoch", 0))
    if ep < 1:
        raise RuntimeError("Invalid selected epoch in %s" % p)
    leak = r.get("leakage_contract", {})
    if bool(leak.get("V8R_benchmark_read", False)) or bool(leak.get("V8R_labels_read", False)) or bool(leak.get("Test_read", False)):
        raise RuntimeError("V3 epoch-selection lineage is not clean: %s" % p)
    return ep, p, r


def startup(root: Path, v3, core, methods: Sequence[str], seeds: Sequence[int]) -> Dict[str, Any]:
    bdir = root / "02_baselines_V1_0"
    summary_path = bdir / "outputs" / "02_BASELINES_V3_10SEED_SUMMARY.json"
    audit_path = bdir / "outputs" / "02_V3_STARTUP_AUDIT.json"
    ts = load_json(summary_path)
    ta = load_json(audit_path)
    errors = []
    if ts.get("status") != "COMPLETE": errors.append("V3 training summary not COMPLETE")
    if ts.get("script_version") != TRAIN_SCRIPT_VERSION: errors.append("V3 training version mismatch")
    if not bool(ts.get("formal_all10_10seed_complete", False)): errors.append("V3 10x10 incomplete")
    if bool(ts.get("V8R_training_leakage", True)): errors.append("V8R training leakage flag")
    if bool(ts.get("test_training_leakage", True)): errors.append("Test training leakage flag")
    if ta.get("status") != "PASS": errors.append("V3 startup audit not PASS")

    lockp, manp, protocol_auditp, semantic = core.find_protocol_files(root)
    lock = core.json_load(lockp)
    pa = core.json_load(protocol_auditp)
    b = core.build_boundaries(lock, pa)
    expected = {
        "train_fit": 13839,
        "train_select": 3386,
        "final_train": 17324,
        "validation_reference": 2277,
        "validation_threshold": 2277,
        "test": 9405,
    }
    df = core.load_month(str(root / "730T.csv"), str(root / "730V.csv"))
    gross = core.gross_valid_mask(df)
    L = int(lock["history_guard_samples"])
    H = int(lock["response_horizon_samples"])
    counts = {
        "train_fit": int(len(core.strict_model_points(gross, b["train_fit_start"], b["train_fit_end"], L, H))),
        "train_select": int(len(core.strict_model_points(gross, b["train_select_start"], b["train_end"], L, H))),
        "final_train": int(len(core.strict_model_points(gross, 0, b["train_end"], L, H))),
        "validation_reference": int(len(core.strict_model_points(gross, b["val_a_start"], b["val_a_end"], L, H))),
        "validation_threshold": int(len(core.strict_model_points(gross, b["val_b_start"], b["val_b_end"], L, H))),
        "test": int(len(core.strict_model_points(gross, b["test_start"], b["test_end"], L, H))),
    }
    if counts != expected:
        errors.append("Frozen strict window counts changed: %r" % counts)
    if L != 90 or H != 10:
        errors.append("Expected L=90/H=10")

    for method in methods:
        for seed in seeds:
            selected_epoch_report(root, method, int(seed))

    if errors:
        raise RuntimeError("09_05B startup failed:\n- " + "\n- ".join(errors))

    return {
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "training_script_version": TRAIN_SCRIPT_VERSION,
        "source_v3_code": str((bdir / "02_baselines_V3.py").resolve()),
        "source_v3_code_sha256": sha256_file(bdir / "02_baselines_V3.py"),
        "source_training_summary": str(summary_path.resolve()),
        "source_training_summary_sha256": sha256_file(summary_path),
        "source_training_startup_audit": str(audit_path.resolve()),
        "source_training_startup_audit_sha256": sha256_file(audit_path),
        "protocol_files": {
            "lock": str(Path(lockp).resolve()),
            "audit": str(Path(protocol_auditp).resolve()),
            "semantic": jsonable(semantic),
        },
        "boundaries": {k: int(v) for k, v in b.items()},
        "window_counts": counts,
        "benchmark_fingerprint": BENCHMARK_FP,
        "protocol_fingerprint": PROTOCOL_FP,
        "scientific_contract": {
            "development_replica_training_performed": True,
            "development_replica_training_region": "Train-fit only",
            "development_replica_uses_frozen_V3_architecture": True,
            "selected_epoch_reused_from_V3_normal_only_selection": True,
            "final_100_checkpoints_modified": False,
            "raw_month_file_loaded_for_index_preserving_core_pipeline": True,
            "V8R_test_rows_used_for_training_calibration_or_selection": False,
            "V8R_event_anchors_accessed": False,
            "V8R_labels_accessed": False,
            "V8R_metrics_accessed": False,
            "09_04_outputs_accessed": False,
            "development_anomaly_labels_used_for_score_selection": True,
            "formal_ValA_ValB_used_only_after_selection_for_normal_transfer_audit": True,
            "formal_threshold_quantile_modified": False,
            "benchmark_modified": False,
            "formal_01_02_03_04_outputs_modified": False,
        },
    }


# =============================================================================
# Development split / anomalies
# =============================================================================

def make_dev_split(b: Mapping[str, int], gross: np.ndarray, L: int, H: int) -> Dict[str, Any]:
    a = int(b["train_select_start"])
    z = int(b["train_end"])
    n = z - a
    if n < 3000:
        raise RuntimeError("Train-select region unexpectedly short")
    cut_a = a + int(round(n * DEV_A_FRACTION))
    cut_b = a + int(round(n * (DEV_A_FRACTION + DEV_B_FRACTION)))
    split = {
        "DevA": [a, cut_a],
        "DevB": [cut_a, cut_b],
        "DevEval": [cut_b, z],
    }
    return split


def strict_split_points(core, gross: np.ndarray, split: Mapping[str, Sequence[int]], L: int, H: int) -> Dict[str, np.ndarray]:
    out = {}
    for name, r in split.items():
        out[name] = core.strict_model_points(gross, int(r[0]), int(r[1]), L, H)
    if len(out["DevA"]) < 500 or len(out["DevB"]) < 500 or len(out["DevEval"]) < 1500:
        raise RuntimeError(
            "Development split too small: DevA=%d DevB=%d DevEval=%d" %
            (len(out["DevA"]), len(out["DevB"]), len(out["DevEval"]))
        )
    return out


def choose_dev_anchors(gross: np.ndarray, start: int, end: int, L: int, H: int,
                       n_events: int = 10, duration: int = 60) -> List[int]:
    lo = int(start + 70)
    hi = int(end - duration - H - 70)
    if hi <= lo:
        raise RuntimeError("DevEval too short for controlled events")
    centers = np.linspace(lo, hi, n_events)
    chosen: List[int] = []
    for center in centers:
        c = int(round(float(center)))
        offsets = [0]
        for d in range(1, 121):
            offsets.extend([d, -d])
        found = None
        for off in offsets:
            s = c + off
            e = s + duration
            if s < lo or e > end - H:
                continue
            if chosen and s - (chosen[-1] + duration) < DEV_MIN_EVENT_GAP:
                continue
            guard_lo = max(0, s - L)
            guard_hi = min(len(gross), e + H)
            if bool(np.all(gross[guard_lo:guard_hi])):
                found = int(s)
                break
        if found is None:
            raise RuntimeError("Could not place development event near %d" % c)
        chosen.append(found)
    if len(chosen) != n_events:
        raise RuntimeError("Development event placement incomplete")
    return chosen


def development_scales(df: pd.DataFrame, fit_end: int) -> Dict[str, float]:
    X = df.iloc[:fit_end][list(RAW_NAMES)].to_numpy(dtype=np.float64)
    T = X[:, 0]
    U = X[:, 1:4]
    I = X[:, 4:7]
    return {
        "s_T": robust_sigma_1d(T),
        "s_U": robust_sigma_1d(np.diff(np.mean(U, axis=1))),
        "s_I": robust_sigma_1d(np.diff(np.mean(I, axis=1))),
        "s_BU": robust_sigma_1d((U - np.mean(U, axis=1, keepdims=True)).reshape(-1)),
        "s_BI": robust_sigma_1d((I - np.mean(I, axis=1, keepdims=True)).reshape(-1)),
    }


def dev_profiles(occurrence: int, n: int = DEV_DURATION) -> Tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # independent, smooth, endpoint-zero development profile
    base = np.sin(np.pi * x) ** 2
    if int(occurrence) == 1:
        tprof = base * (0.90 + 0.10 * np.sin(2.0 * np.pi * x))
        eprof = base
    else:
        tprof = base * (0.82 + 0.18 * x)
        eprof = base * (1.00 - 0.20 * x)
    tprof /= max(float(np.max(np.abs(tprof))), 1e-12)
    eprof /= max(float(np.max(np.abs(eprof))), 1e-12)
    tprof[0] = tprof[-1] = 0.0
    eprof[0] = eprof[-1] = 0.0
    return tprof, eprof


def build_dev_events(core, anchors: Sequence[int]) -> Tuple[List[Dict[str, Any]], List[Any]]:
    fams = (
        "A1_thermal_response_shape",
        "A2_voltage_context_thermal_response",
        "A3_current_context_thermal_response",
        "A4_voltage_phase_balance_thermal_response",
        "A5_current_phase_balance_thermal_response",
    )
    meta, events = [], []
    for i, s in enumerate(anchors):
        fam = fams[i % 5]
        occ = 1 if i < 5 else 2
        sign = 1 if i < 5 else -1
        phase = None
        if fam.startswith("A4_") or fam.startswith("A5_"):
            phase = [1.0, -0.5, -0.5] if occ == 1 else [-0.5, 1.0, -0.5]
        m = {
            "event_id": "D%02d" % (i + 1),
            "family": fam,
            "occurrence": occ,
            "sign": sign,
            "start": int(s),
            "end_exclusive": int(s + DEV_DURATION),
            "phase_vector": phase,
        }
        meta.append(m)
        events.append(core.ControlledEvent(
            start=int(s), end=int(s + DEV_DURATION),
            anomaly_type="DEV_%s" % fam,
            severity_level=1, severity_value=1.0,
        ))
    return meta, events


def build_dev_tier_df(clean_df: pd.DataFrame, event_meta: Sequence[Mapping[str, Any]],
                      scales: Mapping[str, float], tier: str) -> pd.DataFrame:
    out = clean_df.copy()
    X = out[list(RAW_NAMES)].to_numpy(dtype=np.float64).copy()
    occupied = np.zeros(len(X), dtype=bool)
    coeff = float(DEV_TIER_COEFF[tier])
    ratio = coeff / float(DEV_TIER_COEFF["Easy"])
    sT = float(scales["s_T"])
    sU = float(scales["s_U"])
    sI = float(scales["s_I"])
    sBU = float(scales["s_BU"])
    sBI = float(scales["s_BI"])

    for ev in event_meta:
        s = int(ev["start"]); e = int(ev["end_exclusive"])
        sign = float(ev["sign"]); fam = str(ev["family"])
        if np.any(occupied[s:e]):
            raise RuntimeError("Development events overlap")
        occupied[s:e] = True
        tp, ep = dev_profiles(int(ev["occurrence"]), e - s)
        X[s:e, 0] += sign * coeff * sT * tp
        if fam == "A1_thermal_response_shape":
            pass
        elif fam == "A2_voltage_context_thermal_response":
            X[s:e, 1:4] += sign * ratio * sU * ep[:, None]
        elif fam == "A3_current_context_thermal_response":
            X[s:e, 4:7] += sign * ratio * sI * ep[:, None]
        elif fam == "A4_voltage_phase_balance_thermal_response":
            pv = np.asarray(ev["phase_vector"], np.float64)
            X[s:e, 1:4] += sign * ratio * sBU * ep[:, None] * pv[None, :]
        elif fam == "A5_current_phase_balance_thermal_response":
            pv = np.asarray(ev["phase_vector"], np.float64)
            X[s:e, 4:7] += sign * ratio * sBI * ep[:, None] * pv[None, :]
        else:
            raise RuntimeError("Unknown development family %s" % fam)

    if not np.all(np.isfinite(X[occupied])):
        raise RuntimeError("Non-finite development injection")
    if np.any(X[occupied, 1:7] <= 0.0):
        raise RuntimeError("Non-positive U/I after development injection")
    X0 = clean_df[list(RAW_NAMES)].to_numpy(dtype=np.float64)
    same = (X[~occupied] == X0[~occupied]) | (np.isnan(X[~occupied]) & np.isnan(X0[~occupied]))
    if not bool(np.all(same)):
        raise RuntimeError("Development injection changed rows outside events")
    out.loc[:, list(RAW_NAMES)] = X
    return out


# =============================================================================
# Replica checkpoint management
# =============================================================================

def replica_path(outdir: Path, method: str, seed: int) -> Path:
    return outdir / "_replicas" / method / ("seed_%d" % seed) / "model_dev_replica.pt"


def replica_report_path(outdir: Path, method: str, seed: int) -> Path:
    return outdir / "_replicas" / method / ("seed_%d" % seed) / "REPLICA_REPORT.json"


def load_replica(v3, method: str, seed: int, path: Path, device, L: int, C: int = 8):
    obj = v3.build_for_inference(method, seed, device, L=L, C=C, batch=256)
    q = torch.load(str(path), map_location=device)
    if q.get("script_version") != SCRIPT_VERSION or q.get("method") != method or int(q.get("seed")) != int(seed):
        raise RuntimeError("Replica identity mismatch: %s" % path)
    if q.get("source_v3_script_version") != TRAIN_SCRIPT_VERSION:
        raise RuntimeError("Replica V3 lineage mismatch")
    if q.get("architecture_signature") != v3.architecture_signature(obj.model):
        raise RuntimeError("Replica architecture signature mismatch")
    obj.model.load_state_dict(q["model_state"], strict=True)
    obj.import_extra(q.get("extra_state", {}))
    obj.model.eval()
    return obj


def train_or_load_replica(v3, core, root: Path, outdir: Path, method: str, seed: int,
                          df: pd.DataFrame, gross: np.ndarray, b: Mapping[str, int],
                          L: int, H: int, device, force: bool = False):
    rp = replica_path(outdir, method, seed)
    rr = replica_report_path(outdir, method, seed)
    ep, source_report_path, source_report = selected_epoch_report(root, method, seed)
    source_report_sha = sha256_file(source_report_path)

    if rp.exists() and rr.exists() and not force:
        try:
            meta = load_json(rr)
            if (
                meta.get("status") == "COMPLETE"
                and meta.get("script_version") == SCRIPT_VERSION
                and int(meta.get("selected_epoch", -1)) == ep
                and meta.get("source_seed_report_sha256") == source_report_sha
                and meta.get("replica_sha256") == sha256_file(rp)
            ):
                return load_replica(v3, method, seed, rp, device, L), meta
        except Exception:
            pass

    if rp.parent.exists() and force:
        shutil.rmtree(str(rp.parent))
    rp.parent.mkdir(parents=True, exist_ok=True)

    pp_fit = core.StrictPreproc.fit(df, int(b["train_fit_end"]), gross)
    X = pp_fit.transform(df)
    pfit = core.strict_model_points(gross, int(b["train_fit_start"]), int(b["train_fit_end"]), L, H)
    fr, fh, fy = core.arrays(X, pfit, L)
    nval = min(256, len(fr))
    if nval < 64:
        raise RuntimeError("Train-fit replica set too small")

    v3.seed_all(seed)
    obj = v3.strict_factory(method, seed, device, ep, ep + 1, 256, TRAIN_REFERENCE_MAX)
    obj.fixed_epochs_mode = True
    t0 = time.time()
    fit_info = obj.fit(fr, fh, fy, fr[:nval], fh[:nval], fy[:nval])
    payload = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "source_v3_script_version": TRAIN_SCRIPT_VERSION,
        "method": method,
        "seed": int(seed),
        "selected_epoch": int(ep),
        "architecture_signature": v3.architecture_signature(obj.model),
        "model_state": obj.model.state_dict(),
        "extra_state": obj.export_extra(),
    }
    torch.save(payload, str(rp))
    meta = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "method": method,
        "seed": int(seed),
        "selected_epoch": int(ep),
        "selected_epoch_source": "original V3 normal-only Train-fit/Train-select epoch selection",
        "source_seed_report": str(source_report_path.resolve()),
        "source_seed_report_sha256": source_report_sha,
        "training_region": [int(b["train_fit_start"]), int(b["train_fit_end"])],
        "train_fit_strict_windows": int(len(pfit)),
        "development_rows_used_in_training": False,
        "V8_used": False,
        "fit_info": jsonable(fit_info),
        "elapsed_seconds": float(time.time() - t0),
        "replica": str(rp.resolve()),
        "replica_sha256": sha256_file(rp),
    }
    dump_json(meta, rr)
    return obj, meta


# =============================================================================
# Representations and method-specific components
# =============================================================================

def collect_base_repr(v3, obj, method: str, rec: np.ndarray, hist: np.ndarray,
                      y: np.ndarray, batch: int = 256) -> Dict[str, np.ndarray]:
    dl = v3.loader([rec, hist, y], batch, False, obj.seed)
    out: Dict[str, List[np.ndarray]] = {}

    def add(k: str, t: torch.Tensor):
        out.setdefault(k, []).append(t.detach().cpu().numpy().astype(np.float64))

    obj.model.eval()
    with torch.no_grad():
        for x, h, yy in dl:
            x = x.to(obj.device); h = h.to(obj.device); yy = yy.to(obj.device)
            if method in ("AE", "LSTM-AE"):
                r = obj.model(x)
                add("ABS_RESID_SEQ", torch.abs(r - x))
            elif method == "InterFusion":
                r, im, iv, tm, tv = obj.model(x, False)
                add("ABS_RESID_SEQ", torch.abs(r - x))
                add("KL_SEQ", obj._kl(im, iv) + obj._kl(tm, tv))
            elif method == "AnomalyTransformer":
                r, d = obj.model(x)
                recerr = ((r - x) ** 2).mean(-1)
                w = torch.softmax(-d, dim=1) * float(x.size(1))
                add("RECERR_SEQ", recerr)
                add("DISC_SEQ", d)
                add("ENERGY_SEQ", recerr * w)
            elif method in ("GANF", "MTGFlow"):
                ctx, g = obj.model.ctx(h)
                z = yy
                ld = torch.zeros(len(yy), device=obj.device)
                for layer in obj.model.flow.layers:
                    z, q = layer(z, ctx)
                    ld = ld + q
                base = .5 * (z * z + math.log(2 * math.pi)).sum(-1)
                add("NLL_RAW", base - ld)
                add("FLOW_BASE_ENERGY", base)
                add("FLOW_NEG_LOGDET", -ld)
                add("FLOW_LATENT_ABS_MAX", z.abs().max(-1).values)
                add("CTX_VECTOR", ctx)
                add("GRAPH_MATRIX", g)
            elif method == "MEMTO":
                r, d = obj.model(x)
                add("ABS_RESID_SEQ", torch.abs(r - x))
                add("MEM_DIST_SEQ", d)
            elif method == "SARAD":
                p, a = obj.model(h)
                add("PRED_ABS", torch.abs(p - yy))
                add("ASSOC_MATRIX", a)
            elif method == "CATCH":
                r, _aux, mask = obj.model(x, detach_mask=False, return_aux=True)
                add("ABS_RESID_SEQ", torch.abs(r - x))
                fd = torch.abs(torch.fft.rfft(x, dim=1) - torch.fft.rfft(r, dim=1))
                add("FREQ_MEAN", fd.mean(dim=(1, 2)))
                add("FREQ_CH_MEAN", fd.mean(dim=1))
                flat = fd.reshape(fd.size(0), -1)
                kk = min(10, flat.size(1))
                add("FREQ_TOP10", torch.topk(flat, kk, dim=1).values.mean(1))
                add("FREQ_MAX", flat.max(1).values)
                add("MASK_MATRIX", mask.mean(1))
            elif method == "MSHTrans":
                p = obj.model(h)
                add("PRED_ABS", torch.abs(p - yy))
            else:
                raise ValueError(method)
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def fit_method_reference(method: str, train: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    st: Dict[str, Any] = {}
    if "ABS_RESID_SEQ" in train:
        last = np.asarray(train["ABS_RESID_SEQ"], np.float64)[:, -1, :]
        c, s = robust_center_scale(last, axis=0)
        st["res_center"] = c; st["res_scale"] = s
    if "PRED_ABS" in train:
        c, s = robust_center_scale(np.asarray(train["PRED_ABS"], np.float64), axis=0)
        st["pred_center"] = c; st["pred_scale"] = s
    if method in ("GANF", "MTGFlow"):
        c, s = robust_center_scale(np.asarray(train["CTX_VECTOR"], np.float64), axis=0)
        st["ctx_center"] = c; st["ctx_scale"] = s
        if method == "MTGFlow":
            st["graph_proto"] = np.mean(np.asarray(train["GRAPH_MATRIX"], np.float64), axis=0)
    elif method == "SARAD":
        A = np.clip(np.asarray(train["ASSOC_MATRIX"], np.float64), 1e-8, None)
        st["assoc_proto"] = np.mean(A, axis=0)
        ent = -(A * np.log(A)).sum(-1).mean(-1)
        c, s = robust_center_scale(ent[:, None], axis=0)
        st["assoc_entropy_center"] = float(c[0]); st["assoc_entropy_scale"] = float(s[0])
    elif method == "CATCH":
        st["mask_proto"] = np.mean(np.asarray(train["MASK_MATRIX"], np.float64), axis=0)
        c, s = robust_center_scale(np.asarray(train["FREQ_CH_MEAN"], np.float64), axis=0)
        st["freq_ch_center"] = c; st["freq_ch_scale"] = s
    return st


def robust_topk_numpy(err: np.ndarray, center: np.ndarray, scale: np.ndarray, k: int = 3) -> np.ndarray:
    z = np.maximum(
        (np.asarray(err, np.float64) - np.asarray(center, np.float64)[None]) /
        (np.abs(np.asarray(scale, np.float64))[None] + 1e-6),
        0.0,
    )
    return .75 * topk_np(z, k, axis=-1) + .25 * np.mean(z, axis=-1)


def trailing_seq_stats(per_t: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    kk = min(int(k), per_t.shape[1])
    q = per_t[:, -kk:]
    return np.mean(q, axis=1), np.max(q, axis=1)


def derive_components(method: str, base: Mapping[str, np.ndarray], ref: Mapping[str, Any],
                      native_extra: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    c: Dict[str, np.ndarray] = {}

    if method in ("AE", "LSTM-AE"):
        e = np.asarray(base["ABS_RESID_SEQ"], np.float64)
        per = topk_np(e, 3, axis=-1)
        c["REC_LAST_TOP3"] = per[:, -1]
        c["REC_LAST_MAX"] = np.max(e[:, -1, :], axis=1)
        c["REC_T5_MEAN_TOP3"], c["REC_T5_MAX_TOP3"] = trailing_seq_stats(per, 5)
        c["REC_T10_MEAN_TOP3"], c["REC_T10_MAX_TOP3"] = trailing_seq_stats(per, 10)
        c["NATIVE_SCORE"] = robust_topk_numpy(e[:, -1, :], native_extra["center"], native_extra["scale"], 3)

    elif method == "InterFusion":
        e = np.asarray(base["ABS_RESID_SEQ"], np.float64)
        per = topk_np(e, 3, axis=-1)
        kl = np.asarray(base["KL_SEQ"], np.float64)
        c["REC_LAST_TOP3"] = per[:, -1]
        c["REC_LAST_MAX"] = np.max(e[:, -1, :], axis=1)
        c["REC_T5_MEAN_TOP3"], c["REC_T5_MAX_TOP3"] = trailing_seq_stats(per, 5)
        c["KL_LAST"] = kl[:, -1]
        c["KL_T5_MEAN"] = np.mean(kl[:, -5:], axis=1)
        c["KL_T5_MAX"] = np.max(kl[:, -5:], axis=1)
        rs = robust_topk_numpy(e[:, -1, :], native_extra["center"], native_extra["scale"], 3)
        kz = np.maximum((kl[:, -1] - float(native_extra["kc"])) / (abs(float(native_extra["ks"])) + 1e-6), 0.0)
        c["NATIVE_SCORE"] = .8 * rs + .2 * kz

    elif method == "AnomalyTransformer":
        en = np.asarray(base["ENERGY_SEQ"], np.float64)
        re = np.asarray(base["RECERR_SEQ"], np.float64)
        c["ENERGY_LAST"] = en[:, -1]
        for k in (5, 10, 20):
            kk = min(k, en.shape[1])
            c["ENERGY_T%d_MEAN" % k] = np.mean(en[:, -kk:], axis=1)
            if k in (5, 10):
                c["ENERGY_T%d_MAX" % k] = np.max(en[:, -kk:], axis=1)
        c["RECERR_LAST"] = re[:, -1]
        c["NATIVE_SCORE"] = np.maximum(
            (en[:, -1] - float(native_extra["c"])) / (abs(float(native_extra["s"])) + 1e-6), 0.0
        )

    elif method in ("GANF", "MTGFlow"):
        nll = np.asarray(base["NLL_RAW"], np.float64)
        c["NLL_RAW"] = nll
        c["FLOW_BASE_ENERGY"] = np.asarray(base["FLOW_BASE_ENERGY"], np.float64)
        c["FLOW_NEG_LOGDET"] = np.asarray(base["FLOW_NEG_LOGDET"], np.float64)
        c["FLOW_LATENT_ABS_MAX"] = np.asarray(base["FLOW_LATENT_ABS_MAX"], np.float64)
        z = np.abs(
            (np.asarray(base["CTX_VECTOR"], np.float64) - np.asarray(ref["ctx_center"])[None]) /
            (np.asarray(ref["ctx_scale"])[None] + 1e-8)
        )
        c["CONTEXT_NOVELTY"] = .75 * topk_np(z, min(8, z.shape[1]), axis=1) + .25 * np.mean(z, axis=1)
        if method == "MTGFlow":
            g = np.asarray(base["GRAPH_MATRIX"], np.float64)
            p = np.asarray(ref["graph_proto"], np.float64)
            c["GRAPH_DEV"] = np.mean(np.abs(g - p[None]), axis=(1, 2))
        c["NATIVE_SCORE"] = np.maximum(
            (nll - float(native_extra["c"])) / (abs(float(native_extra["s"])) + 1e-6), 0.0
        )

    elif method == "MEMTO":
        e = np.asarray(base["ABS_RESID_SEQ"], np.float64)
        per = topk_np(e, 3, axis=-1)
        d = np.asarray(base["MEM_DIST_SEQ"], np.float64)
        c["REC_LAST_TOP3"] = per[:, -1]
        c["REC_LAST_MAX"] = np.max(e[:, -1, :], axis=1)
        c["REC_T5_MEAN_TOP3"], c["REC_T5_MAX_TOP3"] = trailing_seq_stats(per, 5)
        c["MEM_LAST"] = d[:, -1]
        c["MEM_T5_MEAN"] = np.mean(d[:, -5:], axis=1)
        c["MEM_T5_MAX"] = np.max(d[:, -5:], axis=1)
        rs = robust_topk_numpy(e[:, -1, :], native_extra["center"], native_extra["scale"], 3)
        dz = np.maximum((d[:, -1] - float(native_extra["dc"])) / (abs(float(native_extra["ds"])) + 1e-6), 0.0)
        c["NATIVE_SCORE"] = .7 * rs + .3 * dz

    elif method == "SARAD":
        e = np.asarray(base["PRED_ABS"], np.float64)
        c["PRED_MEAN"] = np.mean(e, axis=1)
        c["PRED_TOP3"] = topk_np(e, 3, axis=1)
        c["PRED_MAX"] = np.max(e, axis=1)
        c["PRED_ROBUST_TOP3"] = robust_topk_numpy(e, native_extra["center"], native_extra["scale"], 3)
        A = np.clip(np.asarray(base["ASSOC_MATRIX"], np.float64), 1e-8, None)
        proto = np.asarray(ref["assoc_proto"], np.float64)
        c["ASSOC_MATRIX_DEV"] = np.mean(np.abs(A - proto[None]), axis=(1, 2))
        ent = -(A * np.log(A)).sum(-1).mean(-1)
        c["ASSOC_ENTROPY_DEV"] = np.abs(
            (ent - float(ref["assoc_entropy_center"])) / (float(ref["assoc_entropy_scale"]) + 1e-8)
        )
        nproto = np.asarray(native_extra["proto"], np.float64)
        ndev = np.mean(np.abs(A - nproto[None]), axis=(1, 2))
        ndz = np.maximum((ndev - float(native_extra["dc"])) / (abs(float(native_extra["ds"])) + 1e-6), 0.0)
        c["NATIVE_SCORE"] = .65 * c["PRED_ROBUST_TOP3"] + .35 * ndz

    elif method == "CATCH":
        e = np.asarray(base["ABS_RESID_SEQ"], np.float64)
        per = topk_np(e, 3, axis=-1)
        c["REC_LAST_TOP3"] = per[:, -1]
        c["REC_LAST_MAX"] = np.max(e[:, -1, :], axis=1)
        _, c["REC_T5_MAX_TOP3"] = trailing_seq_stats(per, 5)
        c["FREQ_MEAN"] = np.asarray(base["FREQ_MEAN"], np.float64)
        fch = np.asarray(base["FREQ_CH_MEAN"], np.float64)
        c["FREQ_CH_TOP3"] = topk_np(fch, 3, axis=1)
        c["FREQ_TOP10"] = np.asarray(base["FREQ_TOP10"], np.float64)
        c["FREQ_MAX"] = np.asarray(base["FREQ_MAX"], np.float64)
        fz = np.maximum(
            (fch - np.asarray(ref["freq_ch_center"])[None]) /
            (np.abs(np.asarray(ref["freq_ch_scale"])[None]) + 1e-8), 0.0
        )
        c["FREQ_ROBUST_CH_TOP3"] = .75 * topk_np(fz, 3, axis=1) + .25 * np.mean(fz, axis=1)
        m = np.asarray(base["MASK_MATRIX"], np.float64)
        mp = np.asarray(ref["mask_proto"], np.float64)
        c["MASK_DEV"] = np.mean(np.abs(m - mp[None]), axis=(1, 2))
        rs = robust_topk_numpy(e[:, -1, :], native_extra["center"], native_extra["scale"], 3)
        fzn = np.maximum((c["FREQ_MEAN"] - float(native_extra["fc"])) / (abs(float(native_extra["fs"])) + 1e-6), 0.0)
        c["NATIVE_SCORE"] = .75 * rs + .25 * fzn

    elif method == "MSHTrans":
        e = np.asarray(base["PRED_ABS"], np.float64)
        c["PRED_MEAN"] = np.mean(e, axis=1)
        c["PRED_TOP3"] = topk_np(e, 3, axis=1)
        c["PRED_MAX"] = np.max(e, axis=1)
        c["PRED_ROBUST_TOP3"] = robust_topk_numpy(e, native_extra["center"], native_extra["scale"], 3)
        c["NATIVE_SCORE"] = c["PRED_ROBUST_TOP3"].copy()
    else:
        raise ValueError(method)

    for k, v in c.items():
        q = np.asarray(v, np.float64)
        if q.ndim != 1 or not np.all(np.isfinite(q)):
            raise RuntimeError("Invalid component %s/%s shape=%r" % (method, k, q.shape))
        c[k] = q
    return c


def fit_formula_state(formula: Mapping[str, Any], train_comp: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    if formula["kind"] == "single":
        return {}
    if formula["kind"] != "robust_fusion":
        raise ValueError(formula["kind"])
    st = {}
    for comp in formula["components"]:
        x = np.asarray(train_comp[comp], np.float64)[:, None]
        cc, ss = robust_center_scale(x, axis=0)
        st[comp] = {"center": float(cc[0]), "scale": float(ss[0])}
    return st


def apply_formula(formula: Mapping[str, Any], comp: Mapping[str, np.ndarray], state: Mapping[str, Any]) -> np.ndarray:
    if formula["kind"] == "single":
        return np.asarray(comp[formula["components"][0]], np.float64)
    out = np.zeros(len(next(iter(comp.values()))), dtype=np.float64)
    for name, w in zip(formula["components"], formula["weights"]):
        x = np.asarray(comp[name], np.float64)
        q = state[name]
        z = (x - float(q["center"])) / (abs(float(q["scale"])) + 1e-8)
        out += float(w) * z
    return out


def aggregate_formula(core, formula: Mapping[str, Any], comp: Mapping[str, np.ndarray],
                      state: Mapping[str, Any], points: np.ndarray, starts: np.ndarray,
                      H: int, nrows: int) -> np.ndarray:
    point = apply_formula(formula, comp, state)
    raw = core.aggregate(points, point, starts, H, nrows)
    return causal_post(raw, starts, str(formula.get("post", "none")))


# =============================================================================
# Region inference
# =============================================================================

def build_region(v3, core, obj, method: str, pp, srcdf: pd.DataFrame,
                 starts: np.ndarray, L: int, H: int, ref: Mapping[str, Any]) -> Dict[str, Any]:
    pts = core.score_points_for_starts(starts, H)
    X = pp.transform(srcdf)
    rec, hist, y = core.arrays(X, pts, L)
    base = collect_base_repr(v3, obj, method, rec, hist, y)
    comp = derive_components(method, base, ref, obj.extra)
    return {"starts": np.asarray(starts, np.int64), "points": np.asarray(pts, np.int64), "comp": comp}


def evaluate_candidate(core, cfg, formula: Mapping[str, Any], fstate: Mapping[str, Any],
                       regions: Mapping[str, Any], dev_events: Sequence[Any], nrows: int) -> List[Dict[str, Any]]:
    da = aggregate_formula(core, formula, regions["DevA"]["comp"], fstate,
                           regions["DevA"]["points"], regions["DevA"]["starts"], cfg.response_horizon, nrows)
    db = aggregate_formula(core, formula, regions["DevB"]["comp"], fstate,
                           regions["DevB"]["points"], regions["DevB"]["starts"], cfg.response_horizon, nrows)
    if not np.all(np.isfinite(da)) or not np.all(np.isfinite(db)) or np.std(da) <= 1e-14 or np.std(db) <= 1e-14:
        raise RuntimeError("development calibration score collapsed")
    cal = core.EmpiricalTailCalibrator.fit(da)
    zdb = cal.transform(db)
    threshold = float(np.quantile(zdb, 0.99))
    rows = []
    for tier in TIERS:
        rg = regions[tier]
        raw = aggregate_formula(core, formula, rg["comp"], fstate, rg["points"], rg["starts"], cfg.response_horizon, nrows)
        score = cal.transform(raw)
        labels = core.window_labels_from_events(
            rg["starts"], dev_events, int(cfg.response_horizon),
            float(cfg.controlled_min_overlap_fraction)
        )
        met = core.controlled_metrics(labels, score, raw, threshold, rg["starts"], dev_events, cfg)
        row = {
            "tier": tier,
            "candidate": formula["id"],
            "candidate_kind": formula["kind"],
            "candidate_post": formula.get("post", "none"),
            "threshold": threshold,
            "DevB_exceed_rate": float(np.mean(zdb > threshold)),
        }
        row.update(met)
        rows.append(row)
    return rows


# =============================================================================
# Development per method/seed
# =============================================================================

def seed_cache_path(outdir: Path, method: str, seed: int) -> Path:
    return outdir / "_seed_cache" / method / ("seed_%d.json" % seed)


def run_method_seed(v3, core, method: str, seed: int, root: Path, outdir: Path,
                    df: pd.DataFrame, gross: np.ndarray, b: Mapping[str, int],
                    L: int, H: int, train_points: np.ndarray,
                    dev_points: Mapping[str, np.ndarray], dev_tiers: Mapping[str, pd.DataFrame],
                    dev_events: Sequence[Any], benchmark_sha: str, device,
                    force_replica: bool = False, force_inference: bool = False) -> List[Dict[str, Any]]:
    cache = seed_cache_path(outdir, method, seed)
    obj, rep_meta = train_or_load_replica(
        v3, core, root, outdir, method, seed, df, gross, b, L, H, device,
        force=force_replica
    )
    rep_sha = str(rep_meta["replica_sha256"])
    if cache.exists() and not force_inference and not force_replica:
        try:
            old = load_json(cache)
            if (
                old.get("status") == "COMPLETE"
                and old.get("script_version") == SCRIPT_VERSION
                and old.get("development_benchmark_sha256") == benchmark_sha
                and old.get("replica_sha256") == rep_sha
            ):
                return list(old["rows"])
        except Exception:
            pass

    pp = core.StrictPreproc.fit(df, int(b["train_fit_end"]), gross)
    X = pp.transform(df)
    tr_rec, tr_h, tr_y = core.arrays(X, np.asarray(train_points, np.int64), L)
    tr_base = collect_base_repr(v3, obj, method, tr_rec, tr_h, tr_y)
    ref = fit_method_reference(method, tr_base)
    tr_comp = derive_components(method, tr_base, ref, obj.extra)

    regions = {
        "DevA": build_region(v3, core, obj, method, pp, df, dev_points["DevA"], L, H, ref),
        "DevB": build_region(v3, core, obj, method, pp, df, dev_points["DevB"], L, H, ref),
    }
    for tier in TIERS:
        regions[tier] = build_region(v3, core, obj, method, pp, dev_tiers[tier], dev_points["DevEval"], L, H, ref)

    cfg = core.Config()
    cfg.history = L
    cfg.response_horizon = H
    cfg.anomaly_threshold_quantile = 0.99

    rows = []
    for formula in CANDIDATES[method]:
        try:
            fstate = fit_formula_state(formula, tr_comp)
            sub = evaluate_candidate(core, cfg, formula, fstate, regions, dev_events, len(df))
            for r in sub:
                r.update({"status": "PASS", "method": method, "seed": int(seed)})
                rows.append(r)
        except Exception as e:
            for tier in TIERS:
                rows.append({
                    "status": "FAIL", "error": repr(e), "method": method,
                    "seed": int(seed), "candidate": formula["id"],
                    "candidate_kind": formula["kind"],
                    "candidate_post": formula.get("post", "none"), "tier": tier,
                })

    payload = {
        "status": "COMPLETE", "script_version": SCRIPT_VERSION,
        "method": method, "seed": int(seed),
        "replica_sha256": rep_sha,
        "development_benchmark_sha256": benchmark_sha,
        "rows": rows,
    }
    dump_json(payload, cache)
    del obj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


# =============================================================================
# Candidate summary / selection
# =============================================================================

def summarize_candidates(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ("WindowPrecision", "WindowRecall", "WindowF1", "WindowFAR", "PRAUC", "ROCAUC", "EventF1")
    rows = []
    for (method, candidate, tier), g in df.groupby(["method", "candidate", "tier"]):
        ok = g[g["status"] == "PASS"]
        r = {
            "method": method, "candidate": candidate, "tier": tier,
            "n_seeds": int(len(g)), "n_pass": int(len(ok)),
        }
        for m in metrics:
            a, sd, n = mean_std(ok[m].tolist() if len(ok) else [])
            r[m + "_mean"] = a; r[m + "_std"] = sd; r[m + "_n"] = n
        rows.append(r)
    z = pd.DataFrame(rows)
    mo = {m: i for i, m in enumerate(METHODS)}; to = {t: i for i, t in enumerate(TIERS)}
    z["_m"] = z.method.map(mo); z["_t"] = z.tier.map(to)
    return z.sort_values(["_m", "candidate", "_t"]).drop(columns=["_m", "_t"]).reset_index(drop=True)


def select_methods(summary: pd.DataFrame, methods: Sequence[str], formal_n_seeds: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows, selected = [], {}
    for method in methods:
        sub = summary[summary.method == method]
        cmap = candidate_map(method)
        scored = []
        for cid in sorted(sub.candidate.unique()):
            g = sub[sub.candidate == cid].set_index("tier")
            if any(t not in g.index for t in TIERS):
                continue
            valid = all(int(g.loc[t, "n_pass"]) == formal_n_seeds for t in TIERS)
            ef = float(g.loc["Easy", "WindowF1_mean"]) if pd.notna(g.loc["Easy", "WindowF1_mean"]) else -1.0
            mf = float(g.loc["Moderate", "WindowF1_mean"]) if pd.notna(g.loc["Moderate", "WindowF1_mean"]) else -1.0
            hf = float(g.loc["Hard", "WindowF1_mean"]) if pd.notna(g.loc["Hard", "WindowF1_mean"]) else -1.0
            far = float(g.loc["Easy", "WindowFAR_mean"]) if pd.notna(g.loc["Easy", "WindowFAR_mean"]) else 999.0
            pr = float(g.loc["Easy", "PRAUC_mean"]) if pd.notna(g.loc["Easy", "PRAUC_mean"]) else -1.0
            mean3 = float(np.mean([ef, mf, hf]))
            trend = bool(ef + 1e-12 >= mf and mf + 1e-12 >= hf)
            gate = bool(valid and ef >= DEV_EASY_F1_GATE and far <= DEV_EASY_FAR_GATE)
            scored.append({
                "method": method, "candidate": cid, "valid_all_seeds": valid,
                "Easy_WindowF1_mean": ef, "Moderate_WindowF1_mean": mf,
                "Hard_WindowF1_mean": hf, "Mean3_WindowF1": mean3,
                "Easy_WindowFAR_mean": far, "Easy_PRAUC_mean": pr,
                "DifficultyTrend_Easy_ge_Mod_ge_Hard": trend,
                "DevelopmentGatePass": gate,
            })
        if not scored:
            raise RuntimeError("No candidate summaries for %s" % method)
        pool = [x for x in scored if x["DevelopmentGatePass"]]
        status = "PASS" if pool else "FAIL_NO_CANDIDATE_MEETS_GATE"
        rank_pool = pool if pool else [x for x in scored if x["valid_all_seeds"]]
        if not rank_pool:
            rank_pool = scored
        # Prefer physically sensible difficulty ordering, then overall discrimination.
        rank_pool.sort(key=lambda x: (
            0 if x["DifficultyTrend_Easy_ge_Mod_ge_Hard"] else 1,
            -x["Mean3_WindowF1"], -x["Easy_WindowF1_mean"],
            x["Easy_WindowFAR_mean"], -x["Easy_PRAUC_mean"], x["candidate"],
        ))
        best = dict(rank_pool[0]); best["selection_status"] = status
        rows.append(best)
        selected[method] = {
            "selection_status": status,
            "candidate": cmap[best["candidate"]],
            "development_metrics": {k: v for k, v in best.items() if k not in ("method", "selection_status")},
        }
    return pd.DataFrame(rows), selected


# =============================================================================
# Final full-checkpoint normal-only transfer audit
# =============================================================================

def transfer_seed(v3, core, root: Path, method: str, seed: int, formula: Mapping[str, Any],
                  df: pd.DataFrame, gross: np.ndarray, b: Mapping[str, int],
                  L: int, H: int, device) -> Dict[str, Any]:
    ckpt_dir = root / "02_baselines_V1_0" / "outputs" / method / ("seed_%d" % seed)
    ckpt = ckpt_dir / "model_final.pt"
    obj = v3.load_frozen_v3(method, seed, ckpt_dir, device, L=L, C=8, batch=256)
    pp = core.StrictPreproc.fit(df, int(b["train_end"]), gross)

    ptrain = core.strict_model_points(gross, 0, int(b["train_end"]), L, H)
    if len(ptrain) > TRAIN_REFERENCE_MAX:
        ptrain = ptrain[np.linspace(0, len(ptrain) - 1, TRAIN_REFERENCE_MAX, dtype=int)]
    va = core.strict_model_points(gross, int(b["val_a_start"]), int(b["val_a_end"]), L, H)
    vb = core.strict_model_points(gross, int(b["val_b_start"]), int(b["val_b_end"]), L, H)

    X = pp.transform(df)
    tr_rec, tr_h, tr_y = core.arrays(X, ptrain, L)
    tr_base = collect_base_repr(v3, obj, method, tr_rec, tr_h, tr_y)
    ref = fit_method_reference(method, tr_base)
    tr_comp = derive_components(method, tr_base, ref, obj.extra)
    fstate = fit_formula_state(formula, tr_comp)

    rva = build_region(v3, core, obj, method, pp, df, va, L, H, ref)
    rvb = build_region(v3, core, obj, method, pp, df, vb, L, H, ref)
    sa = aggregate_formula(core, formula, rva["comp"], fstate, rva["points"], va, H, len(df))
    sb = aggregate_formula(core, formula, rvb["comp"], fstate, rvb["points"], vb, H, len(df))
    if not np.all(np.isfinite(sa)) or not np.all(np.isfinite(sb)):
        raise RuntimeError("Transfer score contains NaN/Inf")
    if np.std(sa) <= 1e-14 or np.std(sb) <= 1e-14:
        raise RuntimeError("Transfer score collapsed")
    cal = core.EmpiricalTailCalibrator.fit(sa)
    z = cal.transform(sb)
    thr = float(np.quantile(z, 0.99))
    ex = float(np.mean(z > thr))
    upper = sb[sb >= np.quantile(sb, 0.90)]
    upper_unique = float(len(np.unique(upper)) / max(1, len(upper)))
    row = {
        "method": method,
        "seed": int(seed),
        "candidate": formula["id"],
        "checkpoint": str(ckpt.resolve()),
        "checkpoint_sha256": sha256_file(ckpt),
        "ValA_std": float(np.std(sa)),
        "ValB_std": float(np.std(sb)),
        "ValA_q50": float(np.quantile(sa, .50)),
        "ValA_q99": float(np.quantile(sa, .99)),
        "ValB_q50": float(np.quantile(sb, .50)),
        "ValB_q99": float(np.quantile(sb, .99)),
        "ValB_upper10_unique_ratio": upper_unique,
        "EmpiricalTail_Q0p99": thr,
        "ValB_exceed_rate": ex,
        "ValB_zero_exceed": bool(ex <= 0.0),
        "status": "PASS",
    }
    del obj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def summarize_transfer(df: pd.DataFrame, methods: Sequence[str], nseeds: int) -> Tuple[pd.DataFrame, Dict[str, bool]]:
    rows, passes = [], {}
    for method in methods:
        g = df[(df.method == method) & (df.status == "PASS")]
        ex_vals = g["ValB_exceed_rate"].tolist() if len(g) and "ValB_exceed_rate" in g.columns else []
        uq_vals = g["ValB_upper10_unique_ratio"].tolist() if len(g) and "ValB_upper10_unique_ratio" in g.columns else []
        ex_mean, ex_std, ex_n = mean_std(ex_vals)
        uq_mean, uq_std, uq_n = mean_std(uq_vals)
        zero = int(g["ValB_zero_exceed"].astype(bool).sum()) if len(g) and "ValB_zero_exceed" in g.columns else nseeds
        ok = bool(
            len(g) == nseeds
            and ex_mean is not None
            and TRANSFER_EXCEED_MIN <= ex_mean <= TRANSFER_EXCEED_MAX
            and zero <= TRANSFER_ZERO_EXCEED_SEEDS_MAX
            and uq_mean is not None and uq_mean >= 0.90
        )
        passes[method] = ok
        rows.append({
            "method": method,
            "n_pass": int(len(g)),
            "ValB_exceed_rate_mean": ex_mean,
            "ValB_exceed_rate_std": ex_std,
            "ValB_zero_exceed_seed_count": zero,
            "ValB_upper10_unique_ratio_mean": uq_mean,
            "ValB_upper10_unique_ratio_std": uq_std,
            "NormalOnlyTransferGatePass": ok,
        })
    return pd.DataFrame(rows), passes


# =============================================================================
# Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="09_05B Train-fit replica development of method-specific baseline scores")
    p.add_argument("--project-root", default=None)
    p.add_argument("--outdir", default=None)
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--force-retrain-replicas", action="store_true")
    p.add_argument("--force-inference", action="store_true")
    p.add_argument("--skip-transfer-audit", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    sp = Path(__file__).resolve()
    root = resolve_root(sp, args.project_root)
    bdir = root / "02_baselines_V1_0"
    v3p = bdir / "02_baselines_V3.py"
    v3 = import_module("baseline_v3_09_05B", v3p)
    core = v3._import_core(v3p)
    startup_report = startup(root, v3, core, args.methods, args.seeds)

    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else sp.parent / "outputs_09_05B"
    outdir.mkdir(parents=True, exist_ok=True)

    lockp, manp, auditp, semantic = core.find_protocol_files(root)
    lock = core.json_load(lockp); pa = core.json_load(auditp); b = core.build_boundaries(lock, pa)
    df = core.load_month(str(root / "730T.csv"), str(root / "730V.csv"))
    gross = core.gross_valid_mask(df)
    L = int(lock["history_guard_samples"]); H = int(lock["response_horizon_samples"])

    split = make_dev_split(b, gross, L, H)
    dev_points = strict_split_points(core, gross, split, L, H)
    anchors = choose_dev_anchors(gross, split["DevEval"][0], split["DevEval"][1], L, H, 10, DEV_DURATION)
    event_meta, dev_events = build_dev_events(core, anchors)
    scales = development_scales(df, int(b["train_fit_end"]))
    dev_tiers = {tier: build_dev_tier_df(df, event_meta, scales, tier) for tier in TIERS}

    ptrain = core.strict_model_points(gross, int(b["train_fit_start"]), int(b["train_fit_end"]), L, H)
    if len(ptrain) > TRAIN_REFERENCE_MAX:
        ptrain = ptrain[np.linspace(0, len(ptrain) - 1, TRAIN_REFERENCE_MAX, dtype=int)]

    dev_manifest = {
        "development_benchmark": "TRAINFIT_REPLICA_TRAINSELECT_CAL_EVAL_V1",
        "train_fit_region": [int(b["train_fit_start"]), int(b["train_fit_end"])],
        "train_select_region": [int(b["train_select_start"]), int(b["train_end"])],
        "split": {k: [int(v[0]), int(v[1])] for k, v in split.items()},
        "strict_windows": {k: int(len(v)) for k, v in dev_points.items()},
        "history": L,
        "response_horizon": H,
        "duration": DEV_DURATION,
        "events": event_meta,
        "scales": scales,
        "tier_coefficients": DEV_TIER_COEFF,
        "relation_scaling": "tier coefficient / Easy coefficient",
        "profiles": {
            "occurrence_1": {"thermal": dev_profiles(1)[0].tolist(), "electrical": dev_profiles(1)[1].tolist()},
            "occurrence_2": {"thermal": dev_profiles(2)[0].tolist(), "electrical": dev_profiles(2)[1].tolist()},
        },
        "design_note": "Independent Train-select anchors/profile; same five anomaly-family semantics; no formal V8 rows/anchors/labels/metrics read.",
    }
    dev_sha = canonical_sha(dev_manifest)
    dev_manifest["sha256"] = dev_sha
    dump_json(dev_manifest, outdir / "09_05B_DEVELOPMENT_BENCHMARK.json")

    startup_report.update({
        "history": L,
        "response_horizon": H,
        "train_reference_points": int(len(ptrain)),
        "development_split": dev_manifest["split"],
        "development_windows": dev_manifest["strict_windows"],
        "development_benchmark_sha256": dev_sha,
        "development_easy_f1_gate": DEV_EASY_F1_GATE,
        "development_easy_far_gate": DEV_EASY_FAR_GATE,
        "candidate_formulas": {m: CANDIDATES[m] for m in args.methods},
        "formal_threshold_rule_preserved": "fresh normal Val-A empirical-tail + fresh normal Val-B Q0.99",
    })
    dump_json(startup_report, outdir / "09_05B_STARTUP_AUDIT.json")

    print("=" * 118)
    print("09_05B | TRAIN-FIT REPLICA BASELINE SCORE DEVELOPMENT")
    print("=" * 118)
    print("V8 rows used for training/calibration/selection : NO")
    print("V8 anchors / labels / metrics accessed          : NO")
    print("Final 100 checkpoints modified                : NO")
    print("Replica training                              : Train-fit only")
    print("Dev calibration/evaluation                    : Train-select only")
    print("Dev tiers                                      : Easy=5.0 Moderate=3.0 Hard=1.5")
    print("Formal threshold protocol changed             : NO")
    print("Development benchmark SHA                     : %s" % dev_sha)
    print("Development windows                           : %r" % dev_manifest["strict_windows"])
    print("Gate                                          : Easy F1 >= %.2f, Easy FAR <= %.2f" % (DEV_EASY_F1_GATE, DEV_EASY_FAR_GATE))
    print("=" * 118)

    if args.audit_only:
        print("AUDIT-ONLY PASS. No replica training or inference performed.")
        return

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    partial_path = outdir / "09_05B_CANDIDATE_PER_SEED_TIER_PARTIAL.csv"
    for method in args.methods:
        print("\n[%s] candidates=%d" % (method, len(CANDIDATES[method])))
        for seed in args.seeds:
            print("  seed=%d ..." % int(seed), flush=True)
            sub = run_method_seed(
                v3, core, method, int(seed), root, outdir, df, gross, b, L, H,
                ptrain, dev_points, dev_tiers, dev_events, dev_sha, device,
                force_replica=bool(args.force_retrain_replicas),
                force_inference=bool(args.force_inference),
            )
            rows.extend(sub)
            pd.DataFrame(rows).to_csv(partial_path, index=False, encoding="utf-8-sig")

    per = pd.DataFrame(rows)
    per_path = outdir / "09_05B_CANDIDATE_PER_SEED_TIER.csv"
    per.to_csv(per_path, index=False, encoding="utf-8-sig")
    summary = summarize_candidates(per)
    summary_path = outdir / "09_05B_CANDIDATE_SUMMARY.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    formal_run = tuple(args.methods) == METHODS and tuple(int(s) for s in args.seeds) == SEEDS
    selection, selected = select_methods(summary, args.methods, len(args.seeds))
    selection_path = outdir / "09_05B_METHOD_SELECTION.csv"
    selection.to_csv(selection_path, index=False, encoding="utf-8-sig")
    all_dev_gate = bool(
        formal_run and len(selection) == len(METHODS)
        and selection["DevelopmentGatePass"].astype(bool).all()
    )

    transfer_rows: List[Dict[str, Any]] = []
    transfer_summary = pd.DataFrame()
    transfer_passes: Dict[str, bool] = {m: False for m in args.methods}
    if not args.skip_transfer_audit:
        print("\n" + "-" * 118)
        print("NORMAL-ONLY TRANSFER AUDIT ON FINAL FULL-TRAIN CHECKPOINTS")
        print("-" * 118)
        for method in args.methods:
            formula = selected[method]["candidate"]
            print("[%s] %s" % (method, formula["id"]))
            for seed in args.seeds:
                try:
                    row = transfer_seed(v3, core, root, method, int(seed), formula, df, gross, b, L, H, device)
                except Exception as e:
                    row = {"method": method, "seed": int(seed), "candidate": formula["id"], "status": "FAIL", "error": repr(e)}
                transfer_rows.append(row)
        transfer_df = pd.DataFrame(transfer_rows)
        transfer_df.to_csv(outdir / "09_05B_FINAL_CHECKPOINT_NORMAL_TRANSFER_PER_SEED.csv", index=False, encoding="utf-8-sig")
        transfer_summary, transfer_passes = summarize_transfer(transfer_df, args.methods, len(args.seeds))
        transfer_summary.to_csv(outdir / "09_05B_FINAL_CHECKPOINT_NORMAL_TRANSFER_SUMMARY.csv", index=False, encoding="utf-8-sig")
    else:
        transfer_passes = {m: True for m in args.methods}

    all_transfer = bool(formal_run and all(bool(transfer_passes.get(m, False)) for m in METHODS)) if not args.skip_transfer_audit else False
    freeze_ready = bool(all_dev_gate and all_transfer and not args.skip_transfer_audit)

    # Add transfer status into selected-method manifest without changing the selection.
    for method in args.methods:
        selected[method]["normal_only_transfer_gate_pass"] = bool(transfer_passes.get(method, False)) if not args.skip_transfer_audit else None

    manifest = {
        "status": "CANDIDATE_FREEZE_READY_PENDING_REVIEW" if freeze_ready else "DEVELOPMENT_OR_TRANSFER_GATE_INCOMPLETE",
        "script_version": SCRIPT_VERSION,
        "training_script_version": TRAIN_SCRIPT_VERSION,
        "benchmark_fingerprint": BENCHMARK_FP,
        "protocol_fingerprint": PROTOCOL_FP,
        "development_benchmark_sha256": dev_sha,
        "formal_10_method_10_seed_run": formal_run,
        "all_methods_development_gate_pass": all_dev_gate,
        "all_methods_normal_only_transfer_gate_pass": all_transfer,
        "freeze_ready_pending_review": freeze_ready,
        "development_gate": {
            "Easy_WindowF1_mean_min": DEV_EASY_F1_GATE,
            "Easy_WindowFAR_mean_max": DEV_EASY_FAR_GATE,
        },
        "normal_only_transfer_gate": {
            "ValB_exceed_rate_mean_min": TRANSFER_EXCEED_MIN,
            "ValB_exceed_rate_mean_max": TRANSFER_EXCEED_MAX,
            "zero_exceed_seed_count_max": TRANSFER_ZERO_EXCEED_SEEDS_MAX,
            "ValB_upper10_unique_ratio_mean_min": 0.90,
        },
        "selection_rule": "Development only: among gate-passing candidates prefer Easy>=Moderate>=Hard, then maximize mean Window-F1 across Easy/Moderate/Hard, then Easy F1, lower Easy FAR, Easy PR-AUC. Final Val-A/Val-B normal transfer audit never changes the selected formula; it only gates freeze-readiness.",
        "selected_methods": selected,
        "formal_evaluation_protocol_to_remain_unchanged": {
            "Validation_A": "fresh normal empirical-tail calibration of selected final score",
            "Validation_B": "fresh normal Q0.99 threshold",
            "V8R": "evaluation only after explicit score freeze",
            "benchmark_modified": False,
        },
        "scientific_contract": startup_report["scientific_contract"],
    }
    manifest_path = outdir / "09_05B_CANDIDATE_SCORE_MANIFEST.json"
    dump_json(manifest, manifest_path)

    report = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "elapsed_seconds": float(time.time() - t0),
        "formal_10_method_10_seed_run": formal_run,
        "all_methods_development_gate_pass": all_dev_gate,
        "all_methods_normal_only_transfer_gate_pass": all_transfer,
        "freeze_ready_pending_review": freeze_ready,
        "development_benchmark_sha256": dev_sha,
        "outputs": {
            "startup_audit": str((outdir / "09_05B_STARTUP_AUDIT.json").resolve()),
            "development_benchmark": str((outdir / "09_05B_DEVELOPMENT_BENCHMARK.json").resolve()),
            "per_seed_tier": str(per_path.resolve()),
            "candidate_summary": str(summary_path.resolve()),
            "method_selection": str(selection_path.resolve()),
            "normal_transfer_per_seed": str((outdir / "09_05B_FINAL_CHECKPOINT_NORMAL_TRANSFER_PER_SEED.csv").resolve()) if not args.skip_transfer_audit else None,
            "normal_transfer_summary": str((outdir / "09_05B_FINAL_CHECKPOINT_NORMAL_TRANSFER_SUMMARY.csv").resolve()) if not args.skip_transfer_audit else None,
            "candidate_manifest": str(manifest_path.resolve()),
        },
    }
    dump_json(report, outdir / "09_05B_REPORT.json")

    print("\n" + "=" * 118)
    print("09_05B COMPLETE")
    print("=" * 118)
    print("All development gates PASS      :", all_dev_gate)
    print("All normal transfer gates PASS  :", all_transfer)
    print("Freeze-ready pending review     :", freeze_ready)
    print("Formal V8 labels/anchors/metrics accessed : NO")
    print("Final checkpoints modified      : NO")
    print("Output                          :", outdir)
    print("Send back:")
    print("  - 09_05B_METHOD_SELECTION.csv")
    print("  - 09_05B_CANDIDATE_SUMMARY.csv")
    print("  - 09_05B_FINAL_CHECKPOINT_NORMAL_TRANSFER_SUMMARY.csv")
    print("  - 09_05B_CANDIDATE_SCORE_MANIFEST.json")
    print("  - 09_05B_REPORT.json")
    print("=" * 118)


if __name__ == "__main__":
    main()
