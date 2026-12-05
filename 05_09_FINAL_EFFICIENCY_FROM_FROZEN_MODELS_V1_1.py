#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_09_FINAL_EFFICIENCY_FROM_FROZEN_MODELS_V1_0.py

Formal computational-efficiency benchmark for:

V1.1 fix: accept the finalized local V1.2 02 aggregation source used on the project machine.
All final 02 summary/source-audit identities remain strictly verified.

For:
    - the FINAL 10 baselines:
      AE, LSTM-AE, InterFusion, AnomalyTransformer, GANF,
      MEMTO, SARAD, MSHTrans, TranAD, TimesNet
    - DRC-Net (Full)

This script is aligned to the CURRENT 09-system paper chain:
    02 frozen-09 results define the final baseline set / score interfaces.
    seed-42 V4 baseline checkpoints are used only as architecture-equivalent efficiency artifacts.
    DRC-Net uses 01 outputs_09_trainfit_final/seed_42/drc_trainfit_final.pt.

Efficiency protocol:
    - seed-42 frozen artifact only (architecture / parameter count are seed invariant)
    - batch size = 1
    - warm-up = 10
    - timed iterations = 50
    - CUDA synchronize around timed inference
    - no retraining / optimizer / backward
    - anomaly samples and labels are NOT used
    - all neural methods are re-measured in the same run / hardware process

Reported metrics:
    1) Params
    2) MACs
    3) FLOPs = 2 * MACs
    4) inference latency (ms, mean +/- std)
    5) peak allocated GPU memory (MB)

MAC convention:
    Major multiply-accumulate operations in Linear / Conv1d / Conv2d /
    LSTM / GRU / MultiheadAttention are counted, plus selected explicit
    matrix products used by the frozen V4 architectures. FFT, normalization,
    activation, softmax, top-k, indexing and elementwise operations are not
    included in MAC/FLOP counts. Actual latency includes the full frozen
    score callable.

Python 3.8 compatible.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


SCRIPT_VERSION = "05_09_FINAL_EFFICIENCY_FROM_FROZEN_MODELS_V1_1"

FORMAL_BASELINES = (
    "AE",
    "LSTM-AE",
    "InterFusion",
    "AnomalyTransformer",
    "GANF",
    "MEMTO",
    "SARAD",
    "MSHTrans",
    "TranAD",
    "TimesNet",
)
FORMAL_METHODS = FORMAL_BASELINES + ("DRC-Net",)

DEFAULT_SEED = 42
DEFAULT_WARMUP = 10
DEFAULT_REPEATS = 50
BASELINE_HISTORY = 90
BASELINE_CHANNELS = 8

EXPECTED_FINAL_BENCHMARK_FINGERPRINT = (
    "0553ed4c091a08f63264d49484f1c54f049724c288e9f3d67821e398691fffe2"
)
EXPECTED_FINAL_PROTOCOL_FINGERPRINT = (
    "8cf622f765d81badfb985b9cf7aec64e7bf074935a4745d5fddd36e61314ce37"
)
EXPECTED_09_DEVELOPMENT_BENCHMARK_SHA256 = (
    "e03cf3d0887c8188f527c3dfa711db83edfcef045d844b6eff626a888653e29a"
)
EXPECTED_V4_TRAIN_SCRIPT_VERSION = "02_BASELINES_V4_FINAL_10SEED_TRAIN_ONLY_V1_0"

# Source identities used only to guarantee the same model implementations.
EXPECTED_V4_SOURCE_SHA256 = (
    "2bfb11434c58b60347de3c456fa6a1e1adacc9f85f6f12c447c4113282f5e8a9"
)
EXPECTED_02_09_FINAL_SOURCE_SHA256_ALLOWED = (
    "3a04a32a0d0f4062be76f40c6099555bb5cb0e833a48e8ac8e922c738ac364b7",
    "2ddf9ec8e062f5d35967b730357361a1a42aea68f8c7d1304b688d3ad3d863f7",
)
EXPECTED_01_SOURCE_SHA256 = (
    "0041749a922c281613b1721ace544e05320ce2e2e5343e1ef31afb7b5fc7c7ae"
)
EXPECTED_DRC_PARAMS = 68949


# =============================================================================
# Generic helpers
# =============================================================================

def sha256_file(path: Path) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    return x


def dump_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(obj), f, ensure_ascii=False, indent=2)
    os.replace(str(tmp), str(path))


def dynamic_import(path: Path, module_name: str):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError("Missing source module: %s" % path)
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import module from %s" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def count_params(model: nn.Module) -> int:
    return int(sum(int(p.numel()) for p in model.parameters()))


def _state_dict_semantic_sha256(state_dict: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        value = state_dict[key]
        if torch.is_tensor(value):
            arr = value.detach().cpu().contiguous().numpy()
        else:
            arr = np.asarray(value)
        h.update(str(key).encode("utf-8"))
        h.update(b"\0")
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(b"\0")
        h.update(json.dumps(list(arr.shape), separators=(",", ":")).encode("utf-8"))
        h.update(b"\0")
        h.update(np.ascontiguousarray(arr).tobytes(order="C"))
        h.update(b"\0")
    return h.hexdigest()


def _load_checkpoint_state_dict(checkpoint_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    payload = torch.load(str(checkpoint_path), map_location="cpu")
    if isinstance(payload, dict) and isinstance(payload.get("model_state"), dict):
        state = payload["model_state"]
    elif isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        state = payload["state_dict"]
    elif isinstance(payload, dict) and payload and all(torch.is_tensor(v) for v in payload.values()):
        state = payload
        payload = {"model_state": state}
    else:
        raise RuntimeError("Unsupported checkpoint payload: %s" % checkpoint_path)
    return payload, state


def _verify_drc_state_against_npz(
    checkpoint_path: Path,
    npz_path: Path,
    expected_npz_sha256: Optional[str],
) -> Dict[str, Any]:
    if not npz_path.exists():
        raise FileNotFoundError("Missing DRC portable state backup: %s" % npz_path)

    actual_npz_sha = sha256_file(npz_path)
    if expected_npz_sha256 and actual_npz_sha != str(expected_npz_sha256):
        raise RuntimeError(
            "DRC portable NPZ SHA256 mismatch.\nExpected: %s\nActual:   %s"
            % (expected_npz_sha256, actual_npz_sha)
        )

    payload, state = _load_checkpoint_state_dict(checkpoint_path)
    mismatches = []
    compared = 0
    with np.load(str(npz_path), allow_pickle=False) as z:
        for key in sorted(state.keys()):
            npz_key = "drc__" + str(key).replace(".", "__DOT__")
            if npz_key not in z.files:
                mismatches.append("missing:%s" % npz_key)
                continue
            value = state[key]
            arr = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
            ref = z[npz_key]
            compared += 1
            if arr.shape != ref.shape:
                mismatches.append("shape:%s" % key)
            elif arr.dtype != ref.dtype:
                mismatches.append("dtype:%s" % key)
            elif not np.array_equal(arr, ref):
                mismatches.append("value:%s" % key)

    if mismatches:
        raise RuntimeError(
            "DRC checkpoint differs from frozen NPZ backup: %s"
            % "; ".join(mismatches[:8])
        )

    return {
        "status": "PASS",
        "verification_level": "EXACT_TENSOR_EQUALITY_VIA_FROZEN_NPZ",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_state_semantic_sha256": _state_dict_semantic_sha256(state),
        "portable_npz": str(npz_path),
        "portable_npz_sha256": actual_npz_sha,
        "n_state_tensors_compared": int(compared),
        "payload_role": payload.get("role") if isinstance(payload, dict) else None,
        "payload_seed": payload.get("seed") if isinstance(payload, dict) else None,
    }


# =============================================================================
# Current frozen-09 / Train-fit DRC lineage audit
# =============================================================================

def verify_formal_lineage(
    project_root: Path,
    v4_path: Path,
    final02_path: Path,
    drc_path: Path,
    seed: int,
) -> Dict[str, Any]:
    """
    Final 05 lineage for the CURRENT 09-system paper chain.

    Performance provenance:
      - baselines: 02 outputs_09_frozen_final (the frozen 09 results)
      - DRC-Net : 01 outputs_09_trainfit_final (Train-fit-only FULL)

    Efficiency artifact note:
      - baseline seed-42 V4 checkpoints are used only as weight containers for
        the EXACT SAME frozen architectures / score callables. Parameter count,
        MACs/FLOPs and inference graph do not depend on whether those weights
        were fit on full Train or Train-fit.
      - DRC-Net uses the actual current Train-fit-only seed-42 checkpoint.
      - no anomaly rows/labels are used in 05.
    """
    baseline_dir = project_root / "02_baselines_V1_0"
    full_dir = project_root / "01_full_drc_V1_3"

    v4_sha = sha256_file(v4_path)
    final02_sha = sha256_file(final02_path)
    drc_source_sha = sha256_file(drc_path)

    if v4_sha != EXPECTED_V4_SOURCE_SHA256:
        raise RuntimeError(
            "Baseline implementation source SHA256 mismatch.\nExpected: %s\nActual:   %s"
            % (EXPECTED_V4_SOURCE_SHA256, v4_sha)
        )
    if final02_sha not in EXPECTED_02_09_FINAL_SOURCE_SHA256_ALLOWED:
        raise RuntimeError(
            "02 frozen-09 aggregation source SHA256 is not an accepted finalized V1.2 source.\n"
            "Accepted: %s\nActual:   %s"
            % (", ".join(EXPECTED_02_09_FINAL_SOURCE_SHA256_ALLOWED), final02_sha)
        )
    if drc_source_sha != EXPECTED_01_SOURCE_SHA256:
        raise RuntimeError(
            "01 DRC source SHA256 mismatch.\nExpected: %s\nActual:   %s"
            % (EXPECTED_01_SOURCE_SHA256, drc_source_sha)
        )

    # ---- final 02 baseline performance identity ----
    final02_dir = baseline_dir / "outputs_09_frozen_final"
    base_summary_path = final02_dir / "02_09_FROZEN_BASELINES_SUMMARY.json"
    base_audit_path = final02_dir / "02_09_FROZEN_BASELINES_SOURCE_AUDIT.json"
    for p in (base_summary_path, base_audit_path):
        if not p.exists():
            raise FileNotFoundError("Missing final 02 frozen-09 artifact: %s" % p)

    bs = load_json(base_summary_path)
    ba = load_json(base_audit_path)
    if bs.get("status") != "COMPLETE":
        raise RuntimeError("02 frozen-09 summary is not COMPLETE")
    if not bool(bs.get("formal_10_method_10_seed_complete", False)):
        raise RuntimeError("02 frozen-09 result is not complete for 10 methods x 10 seeds")
    if tuple(bs.get("methods", ())) != FORMAL_BASELINES:
        raise RuntimeError("02 frozen-09 method list mismatch")
    if bs.get("benchmark_fingerprint") != EXPECTED_FINAL_BENCHMARK_FINGERPRINT:
        raise RuntimeError("02 frozen-09 benchmark fingerprint mismatch")
    if bs.get("protocol_fingerprint") != EXPECTED_FINAL_PROTOCOL_FINGERPRINT:
        raise RuntimeError("02 frozen-09 protocol fingerprint mismatch")
    if bs.get("development_benchmark_sha256") != EXPECTED_09_DEVELOPMENT_BENCHMARK_SHA256:
        raise RuntimeError("02 frozen-09 development benchmark SHA mismatch")
    if ba.get("status") != "PASS":
        raise RuntimeError("02 frozen-09 source audit is not PASS")
    if ba.get("development_benchmark_sha256") != EXPECTED_09_DEVELOPMENT_BENCHMARK_SHA256:
        raise RuntimeError("02 frozen-09 source-audit benchmark SHA mismatch")
    if ba.get("score_modified") is not False or ba.get("benchmark_modified") is not False:
        raise RuntimeError("02 frozen-09 source audit reports score/benchmark modification")

    # ---- baseline architecture artifacts ----
    # These are NOT used as performance results. They are seed-42 weight containers
    # for exactly the same frozen architecture and score interface.
    artifacts: Dict[str, Path] = {}
    baseline_checks: Dict[str, Any] = {}
    for method in FORMAL_BASELINES:
        sd = baseline_dir / "outputs_V4_final" / method / ("seed_%d" % int(seed))
        pt = (sd / "model_final.pt").resolve()
        tc = (sd / "TRAINING_COMPLETE.json").resolve()
        if not pt.exists() or not tc.exists():
            raise FileNotFoundError("Missing baseline efficiency artifact: %s seed=%d" % (method, seed))
        tr = load_json(tc)
        if tr.get("status") != "COMPLETE" or str(tr.get("method")) != method or int(tr.get("seed", -1)) != int(seed):
            raise RuntimeError("Baseline seed-%d training metadata mismatch for %s" % (seed, method))
        expected_pt_sha = str((tr.get("model_artifacts") or {}).get("model_final_pt", "") or "")
        actual_pt_sha = sha256_file(pt)
        if expected_pt_sha and actual_pt_sha != expected_pt_sha:
            raise RuntimeError("Baseline checkpoint SHA mismatch: %s seed=%d" % (method, seed))
        artifacts[method] = pt
        baseline_checks[method] = {
            "status": "PASS",
            "checkpoint": str(pt),
            "checkpoint_sha256": actual_pt_sha,
            "architecture_version": tr.get("architecture_version"),
            "architecture_signature": tr.get("architecture_signature"),
            "use_in_05": "architecture/score-callable efficiency artifact only; NOT performance provenance",
        }

    # ---- current DRC Train-fit-only artifact ----
    drc_sd = full_dir / "outputs_09_trainfit_final" / ("seed_%d" % int(seed))
    drc_ckpt = (drc_sd / "drc_trainfit_final.pt").resolve()
    drc_tc_path = (drc_sd / "TRAINING_COMPLETE.json").resolve()
    if not drc_ckpt.exists() or not drc_tc_path.exists():
        raise FileNotFoundError("Missing current DRC Train-fit seed-%d artifact" % seed)
    drc_tc = load_json(drc_tc_path)
    if drc_tc.get("status") != "COMPLETE":
        raise RuntimeError("Current DRC Train-fit metadata is not COMPLETE")
    if [int(x) for x in drc_tc.get("train_fit_raw_region", [])] != [0, 13938]:
        raise RuntimeError("Current DRC Train-fit range mismatch")
    if drc_tc.get("Train_select_used_for_weight_fitting") is not False:
        raise RuntimeError("Current DRC artifact used Train-select for weight fitting")
    actual_drc_sha = sha256_file(drc_ckpt)
    expected_drc_sha = str(drc_tc.get("drc_checkpoint_sha256", "") or "")
    if expected_drc_sha and actual_drc_sha != expected_drc_sha:
        raise RuntimeError("Current DRC Train-fit checkpoint SHA mismatch")
    artifacts["DRC-Net"] = drc_ckpt
    drc_check = {
        "status": "PASS",
        "verification_level": "BYTE_SHA256_FROM_TRAINING_COMPLETE",
        "checkpoint": str(drc_ckpt),
        "checkpoint_sha256": actual_drc_sha,
        "training_metadata": str(drc_tc_path),
        "training_metadata_sha256": sha256_file(drc_tc_path),
        "train_fit_raw_region": [0, 13938],
    }

    return {
        "status": "PASS",
        "seed_artifact": int(seed),
        "benchmark_fingerprint": EXPECTED_FINAL_BENCHMARK_FINGERPRINT,
        "protocol_fingerprint": EXPECTED_FINAL_PROTOCOL_FINGERPRINT,
        "development_benchmark_sha256": EXPECTED_09_DEVELOPMENT_BENCHMARK_SHA256,
        "source_checks": {
            "baseline_implementation_source": {"path": str(v4_path.resolve()), "sha256": v4_sha},
            "02_frozen_09_result_source": {
                "path": str(final02_path.resolve()),
                "sha256": final02_sha,
                "identity_check": "PASS_ACCEPTED_FINAL_V1_2_SOURCE",
            },
            "DRC_source": {"path": str(drc_path.resolve()), "sha256": drc_source_sha},
        },
        "02_frozen_09_summary": str(base_summary_path.resolve()),
        "02_frozen_09_summary_sha256": sha256_file(base_summary_path),
        "02_frozen_09_source_audit": str(base_audit_path.resolve()),
        "02_frozen_09_source_audit_sha256": sha256_file(base_audit_path),
        "baseline_seed42_checks": baseline_checks,
        "DRC_seed42_check": drc_check,
        "artifacts": {k: str(v) for k, v in artifacts.items()},
        "statement": (
            "05 is aligned to the current 09-system paper chain. Baseline performance identity is taken from "
            "outputs_09_frozen_final; seed-42 V4 baseline checkpoints are used only as architecture-equivalent "
            "weight containers for efficiency measurement. DRC-Net uses the actual current Train-fit-only seed-42 "
            "checkpoint. No anomaly samples or labels are used in efficiency measurement."
        ),
    }


# =============================================================================
# Model loading and exact score callables
# =============================================================================

def load_v4_baseline(v4, method: str, checkpoint: Path, device: torch.device, seed: int):
    seed_dir = Path(checkpoint).parent
    obj = v4.load_frozen_v4(
        method,
        int(seed),
        seed_dir,
        device,
        L=BASELINE_HISTORY,
        C=BASELINE_CHANNELS,
        batch=256,
    )
    obj.model.eval()
    return obj


def build_current_drc_cfg_for_efficiency(
    drc,
    project_root: Path,
    seed: int,
    device: torch.device,
):
    t_csv = project_root / "730T.csv"
    v_csv = project_root / "730V.csv"
    lock_path, manifest_path, audit_path = drc.strict_find_protocol_files(project_root, None)
    lock, manifest, audit, fingerprint = drc.strict_verify_protocol(
        project_root, t_csv, v_csv, lock_path, manifest_path, audit_path
    )
    cfg = drc.strict_build_cfg_from_protocol(
        lock=lock,
        audit=audit,
        seed=int(seed),
        outdir=project_root / "05_efficiency_V1_1" / "_drc_cfg_only",
        t_csv=t_csv,
        v_csv=v_csv,
        cpu=bool(device.type != "cuda"),
    )
    return cfg, fingerprint


def load_drc_model_from_frozen_01(
    drc,
    checkpoint: Path,
    device: torch.device,
    cfg,
) -> Tuple[nn.Module, Any]:
    saved = torch.load(str(checkpoint), map_location="cpu")
    state = saved.get("model_state")
    if state is None:
        raise RuntimeError("Current 01 DRC Train-fit checkpoint has no model_state")
    model = drc.DRCNet(cfg)
    model.load_state_dict(state, strict=True)
    model.baseline_frozen = bool(getattr(cfg, "freeze_thermal_baseline", True))
    if model.baseline_frozen:
        for p in model.thermal_encoder.parameters():
            p.requires_grad = False
        for p in model.baseline_decoder.parameters():
            p.requires_grad = False
    model.to(device)
    model.eval()
    return model, cfg


def make_v4_score_callable(
    v4,
    method: str,
    obj,
    device: torch.device,
    seed: int,
) -> Tuple[Callable[[], torch.Tensor], Dict[str, Any]]:
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    rec = torch.randn(
        1, BASELINE_HISTORY, BASELINE_CHANNELS,
        dtype=torch.float32, device=device
    )
    hist = torch.randn(
        1, BASELINE_HISTORY, BASELINE_CHANNELS,
        dtype=torch.float32, device=device
    )
    y = torch.randn(
        1, BASELINE_CHANNELS,
        dtype=torch.float32, device=device
    )
    model = obj.model
    score_spec = dict(v4.FINAL_SCORE_FREEZE[method])

    meta = {
        "score_id": score_spec.get("score_id"),
        "score_definition": score_spec.get("definition"),
        "history": BASELINE_HISTORY,
        "channels": BASELINE_CHANNELS,
        "batch_size": 1,
        "scoring_unit": "one frozen V4 native point-score call",
    }

    if method == "AE":
        def fn():
            r = model(rec)
            return torch.abs(r[:, -1] - rec[:, -1]).max(-1).values
        meta["input_shape"] = list(rec.shape)
        return fn, meta

    if method == "LSTM-AE":
        def fn():
            r = model(rec)
            e = torch.abs(r - rec).max(-1).values
            k = min(10, int(e.size(1)))
            return e[:, -k:].mean(1)
        meta["input_shape"] = list(rec.shape)
        return fn, meta

    if method == "InterFusion":
        def fn():
            r, _, _, _, _ = model(rec, False)
            return torch.abs(r[:, -1] - rec[:, -1]).max(-1).values
        meta["input_shape"] = list(rec.shape)
        return fn, meta

    if method == "AnomalyTransformer":
        def fn():
            r, d = model(rec)
            recerr = ((r - rec) ** 2).mean(-1)
            w = torch.softmax(-d, dim=1) * float(rec.size(1))
            en = recerr * w
            k = min(20, int(en.size(1)))
            return en[:, -k:].mean(1)
        meta["input_shape"] = list(rec.shape)
        return fn, meta

    if method == "GANF":
        def fn():
            return model.nll_map(rec)[:, :, -1].mean(1)
        meta["input_shape"] = list(rec.shape)
        return fn, meta

    if method == "MEMTO":
        def fn():
            r, _ = model(rec)
            return torch.abs(r[:, -1] - rec[:, -1]).max(-1).values
        meta["input_shape"] = list(rec.shape)
        return fn, meta

    if method == "SARAD":
        def fn():
            p, _ = model(hist)
            return torch.abs(p - y).max(-1).values
        meta["history_shape"] = list(hist.shape)
        meta["target_shape"] = list(y.shape)
        return fn, meta

    if method == "MSHTrans":
        def fn():
            p = model(hist)
            return torch.abs(p - y).max(-1).values
        meta["history_shape"] = list(hist.shape)
        meta["target_shape"] = list(y.shape)
        return fn, meta

    if method == "TranAD":
        if "med" not in obj.extra or "scale" not in obj.extra:
            raise RuntimeError("TranAD frozen extra_state lacks med/scale")
        med = torch.tensor(obj.extra["med"], dtype=torch.float32, device=device)
        scale = torch.tensor(obj.extra["scale"], dtype=torch.float32, device=device)

        def fn():
            _, x2, tgt = model(rec)
            e = (x2[:, 0] - tgt[:, 0]).pow(2)
            z = torch.relu((e - med[None]) / (scale[None] + 1e-10))
            return z.max(-1).values

        meta["input_shape"] = list(rec.shape)
        meta["model_internal_window"] = int(model.window)
        meta["train_normalization_included"] = True
        return fn, meta

    if method == "TimesNet":
        if "med" not in obj.extra or "scale" not in obj.extra:
            raise RuntimeError("TimesNet frozen extra_state lacks med/scale")
        med = torch.tensor(obj.extra["med"], dtype=torch.float32, device=device)
        scale = torch.tensor(obj.extra["scale"], dtype=torch.float32, device=device)

        def fn():
            e = (model(rec)[:, -1] - rec[:, -1]).pow(2)
            z = torch.relu((e - med[None]) / (scale[None] + 1e-10))
            return z.max(-1).values

        meta["input_shape"] = list(rec.shape)
        meta["train_normalization_included"] = True
        meta["FFT_in_latency"] = True
        meta["FFT_in_MAC_count"] = False
        return fn, meta

    raise ValueError("Unsupported V4 method: %s" % method)


def make_drc_score_callable(
    model: nn.Module,
    cfg: Any,
    device: torch.device,
    seed: int,
) -> Tuple[Callable[[], torch.Tensor], Dict[str, Any]]:
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    thermal_context = torch.randn(
        1, int(cfg.thermal_context), 2,
        dtype=torch.float32, device=device
    )
    driver_len = int(cfg.lag_max + cfg.driver_context)
    driver_buffer = torch.randn(
        1, driver_len, int(model.driver_dim),
        dtype=torch.float32, device=device
    )
    target = torch.randn(
        1, int(cfg.response_horizon),
        dtype=torch.float32, device=device
    )

    def fn():
        out = model(
            thermal_context=thermal_context,
            driver_buffer=driver_buffer,
            target=None,
        )
        return torch.sqrt(torch.mean((out["pred"] - target).pow(2), dim=1) + 1e-12)

    return fn, {
        "thermal_input_shape": list(thermal_context.shape),
        "driver_input_shape": list(driver_buffer.shape),
        "target_shape_for_rmse": list(target.shape),
        "candidate_lags": int(len(model.lag_values)),
        "scoring_unit": "one frozen DRC H-step response-score call",
    }


# =============================================================================
# MAC counter
# =============================================================================

class MACCounter:
    """
    Reproducible forward MAC estimator for the exact frozen score callable.

    Counted by hooks:
      Linear, Conv1d, Conv2d, LSTM, GRU, MultiheadAttention

    Plus selected explicit model-specific matrix products.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.macs = 0.0
        self.handles = []
        self.mha_out_proj_ids = {
            id(m.out_proj)
            for m in model.modules()
            if isinstance(m, nn.MultiheadAttention)
        }

    @staticmethod
    def _first_tensor(x):
        if torch.is_tensor(x):
            return x
        if isinstance(x, (list, tuple)):
            for z in x:
                if torch.is_tensor(z):
                    return z
        return None

    @staticmethod
    def _output_tensor(y):
        if torch.is_tensor(y):
            return y
        if isinstance(y, (list, tuple)):
            for z in y:
                if torch.is_tensor(z):
                    return z
        return None

    def _linear_hook(self, module, inputs, output):
        if id(module) in self.mha_out_proj_ids:
            return
        y = self._output_tensor(output)
        if y is not None:
            self.macs += float(y.numel()) * float(module.in_features)

    def _conv1d_hook(self, module, inputs, output):
        y = self._output_tensor(output)
        if y is None:
            return
        kernel = int(module.kernel_size[0])
        in_per_group = int(module.in_channels // module.groups)
        self.macs += float(y.numel()) * float(kernel * in_per_group)

    def _conv2d_hook(self, module, inputs, output):
        y = self._output_tensor(output)
        if y is None:
            return
        kh, kw = [int(v) for v in module.kernel_size]
        in_per_group = int(module.in_channels // module.groups)
        self.macs += float(y.numel()) * float(kh * kw * in_per_group)

    @staticmethod
    def _rnn_shape(module, x):
        if module.batch_first:
            B = int(x.shape[0])
            T = int(x.shape[1])
        else:
            T = int(x.shape[0])
            B = int(x.shape[1])
        return B, T

    def _lstm_hook(self, module, inputs, output):
        x = self._first_tensor(inputs)
        if x is None:
            return
        B, T = self._rnn_shape(module, x)
        H = int(module.hidden_size)
        D = 2 if module.bidirectional else 1
        in_dim = int(module.input_size)
        total = 0.0
        for layer in range(int(module.num_layers)):
            layer_input = in_dim if layer == 0 else H * D
            total += (
                float(B) * float(T) * float(D)
                * 4.0 * float(H) * float(layer_input + H)
            )
        self.macs += total

    def _gru_hook(self, module, inputs, output):
        x = self._first_tensor(inputs)
        if x is None:
            return
        B, T = self._rnn_shape(module, x)
        H = int(module.hidden_size)
        D = 2 if module.bidirectional else 1
        in_dim = int(module.input_size)
        total = 0.0
        for layer in range(int(module.num_layers)):
            layer_input = in_dim if layer == 0 else H * D
            total += (
                float(B) * float(T) * float(D)
                * 3.0 * float(H) * float(layer_input + H)
            )
        self.macs += total

    def _mha_hook(self, module, inputs, output):
        if not inputs:
            return
        q = inputs[0]
        k = inputs[1] if len(inputs) > 1 else q
        v = inputs[2] if len(inputs) > 2 else k
        if not (torch.is_tensor(q) and torch.is_tensor(k) and torch.is_tensor(v)):
            return

        if module.batch_first:
            if q.dim() == 3:
                B, Lq, E = [int(z) for z in q.shape]
                Lk = int(k.shape[1])
                Lv = int(v.shape[1])
            else:
                B, Lq, E = 1, int(q.shape[0]), int(q.shape[1])
                Lk, Lv = int(k.shape[0]), int(v.shape[0])
        else:
            if q.dim() == 3:
                Lq, B, E = [int(z) for z in q.shape]
                Lk = int(k.shape[0])
                Lv = int(v.shape[0])
            else:
                B, Lq, E = 1, int(q.shape[0]), int(q.shape[1])
                Lk, Lv = int(k.shape[0]), int(v.shape[0])

        proj = (
            B * Lq * E * E
            + B * Lk * E * E
            + B * Lv * E * E
            + B * Lq * E * E
        )
        attn = B * Lq * Lk * E + B * Lq * Lk * E
        self.macs += float(proj + attn)

    def register(self):
        for m in self.model.modules():
            if isinstance(m, nn.Linear):
                self.handles.append(m.register_forward_hook(self._linear_hook))
            elif isinstance(m, nn.Conv1d):
                self.handles.append(m.register_forward_hook(self._conv1d_hook))
            elif isinstance(m, nn.Conv2d):
                self.handles.append(m.register_forward_hook(self._conv2d_hook))
            elif isinstance(m, nn.LSTM):
                self.handles.append(m.register_forward_hook(self._lstm_hook))
            elif isinstance(m, nn.GRU):
                self.handles.append(m.register_forward_hook(self._gru_hook))
            elif isinstance(m, nn.MultiheadAttention):
                self.handles.append(m.register_forward_hook(self._mha_hook))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    @staticmethod
    def _mha_macs(batch: int, lq: int, lk: int, e: int) -> int:
        proj = (
            batch * lq * e * e
            + batch * lk * e * e
            + batch * lk * e * e
            + batch * lq * e * e
        )
        attn = 2 * batch * lq * lk * e
        return int(proj + attn)

    @staticmethod
    def _ffn_macs(batch: int, length: int, e: int, f: int) -> int:
        return int(batch * length * e * f + batch * length * f * e)

    def _manual_tranad_v4_macs(self, batch_size: int = 1) -> Optional[int]:
        if self.model.__class__.__name__ != "TranADFlexV4":
            return None

        C = int(self.model.C)
        L = int(self.model.window)
        Lt = 1
        enc_layers = list(self.model.encoder.layers)
        dec1_layers = list(self.model.dec1.layers)
        dec2_layers = list(self.model.dec2.layers)
        E = int(enc_layers[0].self_attn.embed_dim)

        total = 0

        # Two phases: each runs src projection + encoder + target projection.
        src_in = 2 * C
        tgt_in = 2 * C
        if isinstance(self.model.src_proj, nn.Linear):
            total += 2 * batch_size * L * src_in * E
        if isinstance(self.model.tgt_proj, nn.Linear):
            total += 2 * batch_size * Lt * tgt_in * E

        for _ in range(2):
            for layer in enc_layers:
                F = int(layer.linear1.out_features)
                total += self._mha_macs(batch_size, L, L, E)
                total += self._ffn_macs(batch_size, L, E, F)

        for decoder_layers in (dec1_layers, dec2_layers):
            for layer in decoder_layers:
                F = int(layer.linear1.out_features)
                total += self._mha_macs(batch_size, Lt, Lt, E)
                total += self._mha_macs(batch_size, Lt, L, E)
                total += self._ffn_macs(batch_size, Lt, E, F)

        # Final output projection once in phase 1 and once in phase 2.
        out_linear = None
        for m in self.model.out.modules():
            if isinstance(m, nn.Linear):
                out_linear = m
                break
        if out_linear is not None:
            total += 2 * batch_size * Lt * int(out_linear.in_features) * int(out_linear.out_features)

        return int(total)

    def extra_model_specific_macs(self, batch_size: int = 1) -> float:
        name = self.model.__class__.__name__

        if name == "AnomTNet":
            # Each AssocBlock has explicit QK^T and attention@V.
            total = 0
            for block in self.model.blocks:
                h = int(block.h)
                dk = int(block.dk)
                L = int(block.dist.shape[-1])
                total += 2 * batch_size * h * L * L * dk
            return float(total)

        if name == "GANFReferenceNetV4":
            C = int(self.model.C)
            H = int(self.model.H)
            L = BASELINE_HISTORY
            # A @ h over every time/hidden position.
            return float(batch_size * L * H * C * C)

        if name == "MemNet2":
            L = BASELINE_HISTORY
            M = int(self.model.mem.shape[0])
            D = int(self.model.mem.shape[1])
            # h @ mem^T + attention @ mem + cdist dot-equivalent term.
            return float(3 * batch_size * L * M * D)

        if name == "SARADNet":
            C = int(self.model.C)
            D = int(self.model.q.out_features)
            return float(batch_size * C * C * D)

        if name == "MSHNet":
            C = int(self.model.C)
            D = int(self.model.tp.out_features)
            total = 0
            for hm in (self.model.h1, self.model.h2):
                E = int(hm.edge.shape[0])
                # q(node)@k(edge)^T, node->edge einsum, edge->node einsum.
                total += 3 * batch_size * C * E * D
            return float(total)

        return 0.0

    def measure(self, fn: Callable[[], Any], batch_size: int = 1) -> int:
        manual_tranad = self._manual_tranad_v4_macs(batch_size=batch_size)
        if manual_tranad is not None:
            # Entire TranAD forward is formula-counted to avoid PyTorch 2.2
            # fused Transformer kernels bypassing child hooks.
            return int(manual_tranad)

        self.macs = 0.0

        mha_backend = getattr(torch.backends, "mha", None)
        old_fastpath = None
        if (
            mha_backend is not None
            and hasattr(mha_backend, "get_fastpath_enabled")
            and hasattr(mha_backend, "set_fastpath_enabled")
        ):
            old_fastpath = bool(mha_backend.get_fastpath_enabled())
            mha_backend.set_fastpath_enabled(False)

        self.register()
        try:
            with torch.inference_mode():
                _ = fn()
        finally:
            self.remove()
            if old_fastpath is not None:
                mha_backend.set_fastpath_enabled(old_fastpath)

        return int(round(
            self.macs + self.extra_model_specific_macs(batch_size=batch_size)
        ))


# =============================================================================
# Timing / memory
# =============================================================================

def cuda_latency_and_memory(
    fn: Callable[[], torch.Tensor],
    warmup: int,
    repeats: int,
) -> Tuple[float, float, float, float]:
    with torch.inference_mode():
        for _ in range(int(warmup)):
            _ = fn()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        baseline_alloc = float(torch.cuda.memory_allocated())
        _ = fn()
        torch.cuda.synchronize()
        peak_alloc = float(torch.cuda.max_memory_allocated())

        times = []
        for _ in range(int(repeats)):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = fn()
            end.record()
            torch.cuda.synchronize()
            times.append(float(start.elapsed_time(end)))

    peak_total_mb = peak_alloc / (1024.0 ** 2)
    peak_incremental_mb = max(0.0, peak_alloc - baseline_alloc) / (1024.0 ** 2)
    return (
        float(np.mean(times)),
        float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        float(peak_total_mb),
        float(peak_incremental_mb),
    )


def cpu_latency(
    fn: Callable[[], Any],
    warmup: int,
    repeats: int,
) -> Tuple[float, float]:
    with torch.inference_mode():
        for _ in range(int(warmup)):
            _ = fn()

        times = []
        for _ in range(int(repeats)):
            t0 = time.perf_counter()
            _ = fn()
            times.append((time.perf_counter() - t0) * 1000.0)

    return (
        float(np.mean(times)),
        float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
    )


def benchmark_neural(
    method: str,
    model: nn.Module,
    fn: Callable[[], torch.Tensor],
    score_meta: Dict[str, Any],
    checkpoint: Path,
    device: torch.device,
    seed: int,
    warmup: int,
    repeats: int,
) -> Dict[str, Any]:
    counter = MACCounter(model)
    macs = int(counter.measure(fn, batch_size=1))
    flops = int(2 * macs)

    if device.type == "cuda":
        lat_mean, lat_std, peak_mb, peak_inc_mb = cuda_latency_and_memory(
            fn, warmup, repeats
        )
        latency_device = "GPU"
    else:
        lat_mean, lat_std = cpu_latency(fn, warmup, repeats)
        peak_mb = None
        peak_inc_mb = None
        latency_device = "CPU_DEBUG_NOT_FOR_PAPER"

    return {
        "Method": method,
        "Params": count_params(model),
        "MACs": macs,
        "FLOPs": flops,
        "InferenceLatency_ms": lat_mean,
        "InferenceLatency_std_ms": lat_std,
        "PeakGPU_MB": peak_mb,
        "PeakGPU_Incremental_MB": peak_inc_mb,
        "LatencyDevice": latency_device,
        "BatchSize": 1,
        "Warmup": int(warmup),
        "TimedRuns": int(repeats),
        "SeedArtifact": int(seed),
        "Checkpoint": str(checkpoint),
        "CheckpointSHA256": sha256_file(checkpoint),
        "ScoreMeta": score_meta,
        "ComplexityScope": (
            "one frozen native score callable; MACs count major Linear/Conv1d/Conv2d/"
            "LSTM/GRU/MHA operations plus selected explicit matrix products; "
            "FFT/norm/activation/softmax/top-k/indexing/elementwise operations excluded; "
            "FLOPs=2*MACs"
        ),
    }


def hardware_info(device: torch.device) -> Dict[str, Any]:
    out = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime": torch.version.cuda,
    }
    if torch.cuda.is_available():
        out["gpu_name"] = torch.cuda.get_device_name(device)
        prop = torch.cuda.get_device_properties(device)
        out["gpu_total_memory_GB"] = float(prop.total_memory / (1024.0 ** 3))
    return out


# =============================================================================
# Preflight
# =============================================================================

def preflight_baselines(
    v4,
    artifacts: Dict[str, Path],
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    results = {}
    print()
    print("=" * 108)
    print("PRE-FLIGHT | FINAL V4 baseline constructor / checkpoint / score / MAC contracts")
    print("=" * 108)

    for method in FORMAL_BASELINES:
        obj = None
        fn = None
        try:
            obj = load_v4_baseline(v4, method, artifacts[method], device, seed)
            fn, meta = make_v4_score_callable(v4, method, obj, device, seed)

            with torch.inference_mode():
                score = fn()
            if not torch.is_tensor(score) or score.numel() == 0:
                raise RuntimeError("score callable returned empty/non-tensor output")
            if not bool(torch.isfinite(score).all().item()):
                raise RuntimeError("score callable returned non-finite output")

            params = count_params(obj.model)
            macs = MACCounter(obj.model).measure(fn, batch_size=1)

            expected_arch = v4.METHOD_REGISTRY[method]["architecture_version"]
            arch_sig = v4.architecture_signature(obj.model)

            results[method] = {
                "status": "PASS",
                "architecture_version": expected_arch,
                "architecture_signature": arch_sig,
                "params": int(params),
                "macs_preflight": int(macs),
                "score_shape": list(score.shape),
                "score_meta": meta,
            }
            print(
                "[PASS] %-19s | Params=%9d | MACs=%10.3fM | score=%s"
                % (method, params, float(macs) / 1e6, str(list(score.shape)))
            )
        except Exception as exc:
            results[method] = {
                "status": "FAIL",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            print("[FAIL] %-19s | %s: %s" % (method, type(exc).__name__, str(exc)))
        finally:
            if fn is not None:
                del fn
            if obj is not None:
                del obj
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    failed = [m for m, r in results.items() if r.get("status") != "PASS"]
    if failed:
        raise RuntimeError(
            "V4 baseline preflight failed for: %s. No formal timing started."
            % ", ".join(failed)
        )
    return results


def preflight_drc(
    drc,
    checkpoint: Path,
    device: torch.device,
    seed: int,
    cfg,
) -> Dict[str, Any]:
    model = None
    fn = None
    print()
    print("=" * 108)
    print("PRE-FLIGHT | frozen DRC-Net constructor / checkpoint / score / MAC contract")
    print("=" * 108)
    try:
        model, cfg = load_drc_model_from_frozen_01(drc, checkpoint, device, cfg)
        fn, meta = make_drc_score_callable(model, cfg, device, seed)
        with torch.inference_mode():
            score = fn()
        if not torch.is_tensor(score) or score.numel() == 0:
            raise RuntimeError("DRC score callable returned empty/non-tensor output")
        if not bool(torch.isfinite(score).all().item()):
            raise RuntimeError("DRC score callable returned non-finite output")

        params = count_params(model)
        if int(params) != int(EXPECTED_DRC_PARAMS):
            raise RuntimeError(
                "DRC parameter count changed: expected=%d actual=%d"
                % (EXPECTED_DRC_PARAMS, params)
            )

        macs = MACCounter(model).measure(fn, batch_size=1)
        rec = {
            "status": "PASS",
            "params": int(params),
            "macs_preflight": int(macs),
            "score_shape": list(score.shape),
            "score_meta": meta,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "config": {
                "thermal_context": int(cfg.thermal_context),
                "driver_context": int(cfg.driver_context),
                "lag_max": int(cfg.lag_max),
                "lag_step": int(cfg.lag_step),
                "response_horizon": int(cfg.response_horizon),
                "matcher_mode": str(cfg.matcher_mode),
                "kernel_mode": str(cfg.kernel_mode),
            },
        }
        print(
            "[PASS] %-19s | Params=%9d | MACs=%10.3fM | score=%s"
            % ("DRC-Net", params, float(macs) / 1e6, str(list(score.shape)))
        )
        return rec
    finally:
        if fn is not None:
            del fn
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


# =============================================================================
# Outputs
# =============================================================================

def _fmt(v, divisor, suffix):
    if v is None:
        return "N/A"
    try:
        if pd.isna(v):
            return "N/A"
    except Exception:
        pass
    return "%.3f%s" % (float(v) / float(divisor), suffix)


def write_tables(rows: List[Dict[str, Any]], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(FORMAL_METHODS)}
    df["_order"] = df["Method"].map(order)
    df = df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    raw_cols = [
        "Method",
        "Params",
        "MACs",
        "FLOPs",
        "InferenceLatency_ms",
        "InferenceLatency_std_ms",
        "PeakGPU_MB",
        "PeakGPU_Incremental_MB",
        "LatencyDevice",
        "BatchSize",
        "Warmup",
        "TimedRuns",
        "SeedArtifact",
        "CheckpointSHA256",
    ]
    df[raw_cols].to_csv(
        outdir / "05_09_FINAL_EFFICIENCY_TABLE.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paper = pd.DataFrame({
        "Method": df["Method"],
        "Params": [_fmt(v, 1e3, "K") for v in df["Params"]],
        "MACs": [_fmt(v, 1e6, "M") for v in df["MACs"]],
        "FLOPs": [_fmt(v, 1e6, "M") for v in df["FLOPs"]],
        "Inference latency (ms)": [
            "%.4f ± %.4f" % (float(m), float(s))
            for m, s in zip(df["InferenceLatency_ms"], df["InferenceLatency_std_ms"])
        ],
        "Peak GPU memory (MB)": [
            "N/A" if v is None or pd.isna(v) else "%.2f" % float(v)
            for v in df["PeakGPU_MB"]
        ],
        "Latency device": df["LatencyDevice"],
    })
    paper.to_csv(
        outdir / "05_09_FINAL_EFFICIENCY_PAPER_TABLE.csv",
        index=False,
        encoding="utf-8-sig",
    )


# =============================================================================
# CLI / main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "05 09-final computational efficiency for 10 frozen V4 baselines + DRC-Net."
        )
    )
    p.add_argument("--project-root", default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    p.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    p.add_argument("--methods", nargs="+", choices=list(FORMAL_METHODS), default=list(FORMAL_METHODS))
    p.add_argument("--outdir", default=None)
    p.add_argument(
        "--audit-only",
        action="store_true",
        help="Run current final-chain source/checkpoint audit only; no efficiency measurement.",
    )
    p.add_argument(
        "--allow-cpu-neural",
        action="store_true",
        help="Debug only. Paper latency/PeakGPU requires CUDA.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    script_path = Path(__file__).resolve()
    script_dir = script_path.parent
    project_root = (
        Path(args.project_root).expanduser().resolve()
        if args.project_root
        else script_dir.parent.resolve()
    )

    baseline_dir = project_root / "02_baselines_V1_0"
    full_dir = project_root / "01_full_drc_V1_3"

    v4_path = baseline_dir / "02_baselines_V4_FINAL_10SEED_TRAIN_ONLY.py"
    final02_path = baseline_dir / "02_FINAL_10BASELINES_FROM_09_FROZEN_RESULTS_V1_2.py"
    drc_path = full_dir / "01_full_drc.py"

    for p in (v4_path, final02_path, drc_path):
        if not p.exists():
            raise FileNotFoundError("Required source file missing: %s" % p)

    outdir = (
        Path(args.outdir).expanduser().resolve()
        if args.outdir
        else (script_dir / "outputs_09_final_frozen").resolve()
    )
    outdir.mkdir(parents=True, exist_ok=True)

    if int(args.seed) != DEFAULT_SEED:
        raise RuntimeError("Formal 05 requires seed artifact 42")
    if int(args.warmup) != DEFAULT_WARMUP:
        raise RuntimeError("Formal 05 requires warm-up=10")
    if int(args.repeats) != DEFAULT_REPEATS:
        raise RuntimeError("Formal 05 requires timed runs=50")

    # Import exact model definitions.
    v4 = dynamic_import(v4_path, "_eff_v4_baselines")
    drc = dynamic_import(drc_path, "_eff_drc_full")

    if str(getattr(v4, "SCRIPT_VERSION", "")) != EXPECTED_V4_TRAIN_SCRIPT_VERSION:
        raise RuntimeError("V4 training script version mismatch")
    if tuple(getattr(v4, "METHODS", ())) != FORMAL_BASELINES:
        raise RuntimeError("V4 method registry differs from final 10-baseline set")

    # Final 09 paper results froze the score interface in 02.  Efficiency must
    # execute that same score callable for every baseline.
    final09_summary = load_json(
        baseline_dir / "outputs_09_frozen_final" / "02_09_FROZEN_BASELINES_SUMMARY.json"
    )
    for method in FORMAL_BASELINES:
        expected_score = str(final09_summary["score_freeze"][method]["score_id"])
        actual_score = str(v4.FINAL_SCORE_FREEZE[method]["score_id"])
        if actual_score != expected_score:
            raise RuntimeError(
                "Final 09 score interface mismatch for %s: 02=%s implementation=%s"
                % (method, expected_score, actual_score)
            )

    seed = int(args.seed)

    lineage = verify_formal_lineage(
        project_root=project_root,
        v4_path=v4_path,
        final02_path=final02_path,
        drc_path=drc_path,
        seed=seed,
    )
    artifacts = {k: Path(v) for k, v in lineage["artifacts"].items()}

    startup = {
        "report_type": "05 current 09-system final efficiency startup audit",
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "project_root": str(project_root),
        "formal_methods": list(FORMAL_METHODS),
        "formal_baselines": list(FORMAL_BASELINES),
        "seed_artifact": seed,
        "batch_size": 1,
        "warmup": int(args.warmup),
        "timed_runs": int(args.repeats),
        "benchmark_fingerprint": EXPECTED_FINAL_BENCHMARK_FINGERPRINT,
        "protocol_fingerprint": EXPECTED_FINAL_PROTOCOL_FINGERPRINT,
        "formal_lineage": lineage,
        "anomaly_data_used_for_efficiency": False,
        "development_benchmark_sha256": EXPECTED_09_DEVELOPMENT_BENCHMARK_SHA256,
        "training_performed": False,
        "optimizer_created": False,
        "backward_performed": False,
        "metric_contract": {
            "Params": "all nn.Module parameter elements",
            "MACs": (
                "major Linear/Conv1d/Conv2d/LSTM/GRU/MHA MACs plus selected explicit "
                "attention/einsum/distance matrix products in one native score call"
            ),
            "FLOPs": "2 * MACs",
            "InferenceLatency": "batch=1 exact frozen native score callable",
            "PeakGPU": (
                "torch.cuda.max_memory_allocated during one batch=1 native score call; "
                "includes resident model + active inference allocations"
            ),
            "excluded_from_MAC_FLOP": (
                "FFT, normalization, activation, softmax, top-k, indexing, elementwise operations"
            ),
        },
    }
    dump_json(startup, outdir / "05_09_FINAL_EFFICIENCY_STARTUP_AUDIT.json")

    print("=" * 108)
    print("05 | 09-FINAL COMPUTATIONAL EFFICIENCY STARTUP AUDIT: PASS")
    print("=" * 108)
    print("Project root :", project_root)
    print("Methods      :", ", ".join(FORMAL_METHODS))
    print("Seed artifact:", seed)
    print("Protocol     : batch=1, warm-up=%d, timed=%d" % (args.warmup, args.repeats))
    print("02 frozen-09 : PASS / final 10-baseline result identity")
    print("01 DRC        : PASS / current Train-fit-only seed-42 artifact")
    print("Anomaly samples/labels used in 05: NO")
    print("Output       :", outdir)
    print("=" * 108)

    if args.audit_only:
        print("Audit-only requested. No efficiency benchmark started.")
        return

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.allow_cpu_neural:
        device = torch.device("cpu")
    else:
        raise RuntimeError(
            "CUDA unavailable. Formal paper latency/PeakGPU measurement requires CUDA. "
            "Use --allow-cpu-neural only for debugging."
        )

    print("Device       :", device)
    if device.type == "cuda":
        print("GPU          :", torch.cuda.get_device_name(device))

    current_drc_cfg, current_drc_protocol_fp = build_current_drc_cfg_for_efficiency(
        drc, project_root, seed, device
    )

    # Validate every model before timing any of them.
    baseline_preflight = preflight_baselines(v4, artifacts, device, seed)
    drc_preflight = preflight_drc(
        drc, artifacts["DRC-Net"], device, seed, current_drc_cfg
    )

    requested = tuple(str(x) for x in args.methods)
    rows = []
    partial_path = outdir / "05_09_FINAL_EFFICIENCY_PARTIAL.json"

    for method in requested:
        print()
        print("-" * 108)
        print("[05 09-FINAL] Benchmarking:", method)
        print("-" * 108)

        model = None
        obj = None
        fn = None
        try:
            if method in FORMAL_BASELINES:
                obj = load_v4_baseline(v4, method, artifacts[method], device, seed)
                model = obj.model
                fn, meta = make_v4_score_callable(v4, method, obj, device, seed)
            elif method == "DRC-Net":
                model, cfg = load_drc_model_from_frozen_01(
                    drc, artifacts[method], device, current_drc_cfg
                )
                fn, meta = make_drc_score_callable(model, cfg, device, seed)
            else:
                raise ValueError(method)

            row = benchmark_neural(
                method=method,
                model=model,
                fn=fn,
                score_meta=meta,
                checkpoint=artifacts[method],
                device=device,
                seed=seed,
                warmup=int(args.warmup),
                repeats=int(args.repeats),
            )
            rows.append(row)

            print(
                "%-19s | Params=%9d | MACs=%10.3fM | FLOPs=%10.3fM | "
                "latency=%8.4f ± %8.4f ms | PeakGPU=%s"
                % (
                    method,
                    int(row["Params"]),
                    float(row["MACs"]) / 1e6,
                    float(row["FLOPs"]) / 1e6,
                    float(row["InferenceLatency_ms"]),
                    float(row["InferenceLatency_std_ms"]),
                    (
                        "%.2f MB" % float(row["PeakGPU_MB"])
                        if row["PeakGPU_MB"] is not None
                        else "N/A"
                    ),
                )
            )

            dump_json(
                {
                    "status": "PARTIAL",
                    "script_version": SCRIPT_VERSION,
                    "completed_methods": [r["Method"] for r in rows],
                    "rows": rows,
                    "hardware": hardware_info(device),
                },
                partial_path,
            )
        finally:
            if fn is not None:
                del fn
            if obj is not None:
                del obj
            if model is not None:
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    completed = [r["Method"] for r in rows]
    formal_complete = tuple(completed) == FORMAL_METHODS

    if formal_complete:
        write_tables(rows, outdir)
        status = "COMPLETE"
        report_name = "05_09_FINAL_EFFICIENCY_REPORT.json"
    else:
        pd.DataFrame(rows).to_csv(
            outdir / "05_09_FINAL_EFFICIENCY_SUBSET.csv",
            index=False,
            encoding="utf-8-sig",
        )
        status = "SUBSET_COMPLETE"
        report_name = "05_09_FINAL_EFFICIENCY_SUBSET_REPORT.json"

    report = {
        "report_type": "05 current 09-system frozen 10-baseline + DRC-Net computational efficiency",
        "status": status,
        "script_version": SCRIPT_VERSION,
        "formal_method_order": list(FORMAL_METHODS),
        "completed_methods": completed,
        "formal_all11_complete": bool(formal_complete),
        "seed_artifact": seed,
        "protocol": {
            "batch_size": 1,
            "warmup": int(args.warmup),
            "timed_runs": int(args.repeats),
            "cuda_synchronize": bool(device.type == "cuda"),
            "retraining_performed": False,
            "model_selection_performed": False,
            "anomaly_data_used": False,
            "neural_latency_device": (
                "GPU" if device.type == "cuda" else "CPU_DEBUG_NOT_FOR_PAPER"
            ),
            "mac_definition": startup["metric_contract"]["MACs"],
            "flop_definition": "FLOPs = 2 * MACs",
            "peak_gpu_definition": startup["metric_contract"]["PeakGPU"],
            "mac_flop_exclusions": startup["metric_contract"]["excluded_from_MAC_FLOP"],
        },
        "formal_lineage": lineage,
        "baseline_preflight": baseline_preflight,
        "drc_preflight": drc_preflight,
        "hardware": hardware_info(device),
        "rows": rows,
    }
    dump_json(report, outdir / report_name)

    if formal_complete:
        dump_json(
            {
                "status": "COMPLETE",
                "script_version": SCRIPT_VERSION,
                "formal_all11_complete": True,
                "seed_artifact": seed,
                "batch_size": 1,
                "warmup": int(args.warmup),
                "timed_runs": int(args.repeats),
                "benchmark_fingerprint": EXPECTED_FINAL_BENCHMARK_FINGERPRINT,
                "protocol_fingerprint": EXPECTED_FINAL_PROTOCOL_FINGERPRINT,
                "training_performed": False,
                "anomaly_data_used": False,
                "lineage_audit_pass": True,
            },
            outdir / "COMPLETE.json",
        )

    print()
    print("=" * 108)
    print("05 09-FINAL EFFICIENCY:", status)
    print("=" * 108)
    print("Completed:", ", ".join(completed))
    if formal_complete:
        print("Raw table   :", outdir / "05_09_FINAL_EFFICIENCY_TABLE.csv")
        print("Paper table :", outdir / "05_09_FINAL_EFFICIENCY_PAPER_TABLE.csv")
        print("JSON report :", outdir / report_name)
        print("COMPLETE    :", outdir / "COMPLETE.json")
    else:
        print("Subset CSV  :", outdir / "05_09_FINAL_EFFICIENCY_SUBSET.csv")
        print("Subset JSON :", outdir / report_name)
    print("=" * 108)


if __name__ == "__main__":
    main()
