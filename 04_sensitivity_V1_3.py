#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_sensitivity.py

Strict 10-seed one-factor-at-a-time (OFAT) sensitivity analysis for DRC-Net.

Scientific design
-----------------
The final 04 sensitivity grid is frozen BEFORE any formal 04 training.
To preserve the exact 90-min Train/Validation/Test support used by 01/02/03,
all tested settings are constrained to the same maximum dependency support:

  lag_max              : 30, 45, 60 min        (default 60)
  lag_step             : 1, 2, 4 min           (default 2)
  lambda_kernel_match  : 0.25, 0.50, 1.00      (default 0.50)
  beta                 : 0.20, 0.35, 0.70      (default 0.35)

Only ONE factor changes at a time.  The frozen default (BASE) is NOT retrained
inside 04.  Its formal 10-seed results are imported directly from the completed
01 FULL experiment.

Dependency-support rule
-----------------------
The frozen 01 BASE uses 90 min of maximum historical dependency
(max(thermal_context=60, lag_max=60 + driver_context=30)).

Every 04 sensitivity configuration uses the SAME strict 90-min left guard and
therefore the exact same Train-fit / Train-select / full-Train / Validation-A /
Validation-B / Test target-start support as 01/02/03.  No 04 configuration is
allowed to require more than 90 min of history.  This is why the final grid
uses lag_max <= 60 and varies lag resolution (lag_step) instead of extending
lag_max or driver_context beyond the frozen dependency support.

Protocol invariants inherited from 00/01
----------------------------------------
* raw data and 55/15/30 chronological split unchanged
* frozen controlled-event manifest and severities unchanged
* raw zero-valued electrical rows are NEVER removed or interpolated
* frozen 01 BASE results are imported directly; BASE is never retrained in 04
* exact 01 thermal baseline checkpoint reused per seed and kept frozen for every new variant
* epoch selection uses Train-fit / Train-select only
* final sensitivity model refit uses full 55% Train only
* auxiliary q uses Train-only purged blocked cross-fitting
* Validation-A is normal score reference only
* Validation-B provides the normal Q0.99 operating threshold only
* Test is never used for fitting, epoch selection, hyperparameter selection,
  score calibration, or threshold selection
* all 12 frozen controlled scenarios are evaluated and saved
* primary paper sensitivity summary focuses on six core scenarios:
  lag drift (6/12/20 min) + unexplained thermal response (5/10/20 C)
* formal run uses the same 10 seeds as 01/02/03

Python 3.8 compatible.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


FORMAL_SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
BASE_HISTORY = 90
MAX_GRID_HISTORY = 90

CONFIG_REGISTRY = {
    "BASE": {
        "name": "Central setting",
        "factor": "central",
        "value": None,
        "change": "Frozen 01 FULL central setting; imported directly and never retrained in 04.",
    },
    "LMAX30": {
        "name": "lag_max = 30 min",
        "factor": "lag_max",
        "value": 30,
        "change": "Change maximum candidate lag from 60 to 30 min only.",
    },
    "LMAX45": {
        "name": "lag_max = 45 min",
        "factor": "lag_max",
        "value": 45,
        "change": "Change maximum candidate lag from 60 to 45 min only.",
    },
    "LSTEP1": {
        "name": "lag_step = 1 min",
        "factor": "lag_step",
        "value": 1,
        "change": "Change candidate-lag sampling interval from 2 to 1 min only.",
    },
    "LSTEP4": {
        "name": "lag_step = 4 min",
        "factor": "lag_step",
        "value": 4,
        "change": "Change candidate-lag sampling interval from 2 to 4 min only.",
    },
    "LK025": {
        "name": "lambda_kernel_match = 0.25",
        "factor": "lambda_kernel_match",
        "value": 0.25,
        "change": "Change auxiliary kernel-matching loss weight from 0.50 to 0.25 only.",
    },
    "LK100": {
        "name": "lambda_kernel_match = 1.00",
        "factor": "lambda_kernel_match",
        "value": 1.00,
        "change": "Change auxiliary kernel-matching loss weight from 0.50 to 1.00 only.",
    },
    "BETA020": {
        "name": "beta = 0.20",
        "factor": "beta",
        "value": 0.20,
        "change": "Change response-energy temperature beta from 0.35 to 0.20 only.",
    },
    "BETA070": {
        "name": "beta = 0.70",
        "factor": "beta",
        "value": 0.70,
        "change": "Change response-energy temperature beta from 0.35 to 0.70 only.",
    },
}

CONFIG_IDS = tuple(CONFIG_REGISTRY.keys())
TRAINABLE_CONFIG_IDS = tuple(x for x in CONFIG_IDS if x != "BASE")

FACTOR_CURVES = {
    "lag_max": [
        (30, "LMAX30"),
        (45, "LMAX45"),
        (60, "BASE"),
    ],
    "lag_step": [
        (1, "LSTEP1"),
        (2, "BASE"),
        (4, "LSTEP4"),
    ],
    "lambda_kernel_match": [
        (0.25, "LK025"),
        (0.50, "BASE"),
        (1.00, "LK100"),
    ],
    "beta": [
        (0.20, "BETA020"),
        (0.35, "BASE"),
        (0.70, "BETA070"),
    ],
}

CENTRAL_SETTINGS = {
    "lag_max": 60,
    "lag_step": 2,
    "lambda_kernel_match": 0.50,
    "beta": 0.35,
}

CORE_SCENARIOS = {
    ("lag_drift", 1),
    ("lag_drift", 2),
    ("lag_drift", 3),
    ("unexplained_thermal_response", 1),
    ("unexplained_thermal_response", 2),
    ("unexplained_thermal_response", 3),
}

PAPER_METRICS = ["WindowF1", "EventF1", "PRAUC", "ROCAUC", "WindowFAR", "MeanDetectionDelay_min"]
PAPER_SENSITIVITY_CORE_METRICS = ["WindowF1", "PRAUC", "EventF1", "WindowFAR"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def json_load(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(x: Any) -> Any:
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    raise TypeError(type(x).__name__)


def json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    os.replace(str(tmp), str(path))


def resolve_project_root(script_path: Path, explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    return script_path.parent.parent.resolve()


def find_full_dir(project_root: Path, explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not (p / "01_full_drc.py").exists():
            raise FileNotFoundError("01_full_drc.py not found in --full-dir: %s" % p)
        return p

    preferred = project_root / "01_full_drc_V1_3"
    if (preferred / "01_full_drc.py").exists():
        return preferred.resolve()

    hits = []
    for p in project_root.iterdir():
        if p.is_dir() and p.name.startswith("01_full_drc") and (p / "01_full_drc.py").exists():
            hits.append(p.resolve())
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError("Could not find 01_full_drc.py under %s" % project_root)
    raise RuntimeError("Multiple 01_full_drc folders found; pass --full-dir explicitly: %s" % hits)


def load_base_module(full_dir: Path):
    path = full_dir / "01_full_drc.py"
    spec = importlib.util.spec_from_file_location("drc01_for_04", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import %s" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def get_01_seed_dir(full_dir: Path, seed: int) -> Path:
    p = full_dir / "outputs" / ("seed_%d" % int(seed))
    if not p.exists():
        raise FileNotFoundError("Missing 01 seed folder: %s" % p)
    return p


def verify_01_seed_artifacts(full_dir: Path, seed: int) -> Dict[str, str]:
    p = get_01_seed_dir(full_dir, seed)
    req = {
        "selection_temp": p / "selection" / "temp_only_best_model.pt",
        "selection_json": p / "selection" / "INTERNAL_SELECTION.json",
        "final_temp": p / "thermal_baseline_final.pt",
        "complete": p / "COMPLETE.json",
    }
    for name, path in req.items():
        if not path.exists():
            raise FileNotFoundError("01 artifact missing for seed %d: %s" % (seed, path))
    return {k: str(v) for k, v in req.items()}


def configure_cfg(base, lock, audit, seed: int, outdir: Path,
                  t_csv: Path, v_csv: Path, cpu: bool, config_id: str):
    if config_id not in CONFIG_REGISTRY:
        raise ValueError("Unknown sensitivity config: %s" % config_id)

    cfg = base.strict_build_cfg_from_protocol(
        lock=lock,
        audit=audit,
        seed=seed,
        outdir=outdir,
        t_csv=t_csv,
        v_csv=v_csv,
        cpu=cpu,
    )

    # Keep the complete frozen method unchanged unless the selected OFAT factor
    # explicitly says otherwise.
    cfg.driver_mode = "raw"
    cfg.matcher_mode = "explicit"
    cfg.kernel_mode = "soft"
    cfg.fixed_lag_value = 0

    rec = CONFIG_REGISTRY[config_id]
    factor = rec["factor"]
    if factor != "central":
        setattr(cfg, factor, rec["value"])

    cfg.sensitivity_config_id = str(config_id)
    return cfg


def support_history_for_cfg(cfg) -> int:
    """Exact frozen 90-min left guard used by every 04 configuration."""
    actual = int(max(cfg.thermal_context, cfg.lag_max + cfg.driver_context))
    if actual > BASE_HISTORY:
        raise RuntimeError(
            "Sensitivity config requires %d min history, exceeding frozen 90-min support." % actual
        )
    return int(BASE_HISTORY)

def sensitivity_region_starts(prepared, cfg, region_start: int, region_end: int) -> np.ndarray:
    """
    Exact frozen target-start support used by 01/02/03 and all 04 settings.

    Even when a sensitivity setting needs less than 90 min of actual history,
    the 90-min left guard is retained so every curve point uses identical
    Train/Validation/Test target indices.
    """
    history = support_history_for_cfg(cfg)
    lo = int(region_start + history)
    hi = int(region_end - cfg.response_horizon + 1)
    if hi <= lo:
        return np.empty(0, dtype=np.int64)

    starts = np.arange(lo, hi, dtype=np.int64)
    keep = []
    for s in starts:
        keep.append(bool(np.all(prepared.gross_valid[s-history:s+cfg.response_horizon])))
    return starts[np.asarray(keep, dtype=bool)]


def assert_sensitivity_region_dependencies(starts: np.ndarray, region_start: int,
                                           region_end: int, cfg, name: str) -> None:
    history = support_history_for_cfg(cfg)
    if len(starts) == 0:
        raise AssertionError("%s has zero sensitivity windows." % name)
    if int(np.min(starts - history)) < int(region_start):
        raise AssertionError("%s history crosses left boundary." % name)
    if int(np.max(starts + cfg.response_horizon)) > int(region_end):
        raise AssertionError("%s target crosses right boundary." % name)


def assert_sensitivity_disjoint(starts_a: np.ndarray, starts_b: np.ndarray, cfg,
                                name_a: str, name_b: str) -> None:
    history = support_history_for_cfg(cfg)
    a0 = int(np.min(starts_a - history))
    a1 = int(np.max(starts_a + cfg.response_horizon))
    b0 = int(np.min(starts_b - history))
    b1 = int(np.max(starts_b + cfg.response_horizon))
    if not (a1 <= b0 or b1 <= a0):
        raise AssertionError("%s and %s share raw dependencies." % (name_a, name_b))


def sensitivity_counts(base, df, cfg, audit) -> Dict[str, int]:
    train_end = int(audit["outer_split"]["train_end_exclusive"])
    val_end = int(audit["outer_split"]["validation_end_exclusive"])
    train_cut = int(audit["future_training_code_contract"]["internal_model_selection"]["selection_raw_region"][0])
    val_mid = int(audit["future_training_code_contract"]["validation_score_calibration"]["threshold_region"][0])
    p = base.strict_prepare_data(df, cfg, scaler_fit_end=train_cut,
                                 logical_train_end=train_cut, logical_val_end=train_end)
    return {
        "train_fit": int(len(sensitivity_region_starts(p, cfg, 0, train_cut))),
        "train_select": int(len(sensitivity_region_starts(p, cfg, train_cut, train_end))),
        "final_train": int(len(sensitivity_region_starts(p, cfg, 0, train_end))),
        "validation_reference": int(len(sensitivity_region_starts(p, cfg, train_end, val_mid))),
        "validation_threshold": int(len(sensitivity_region_starts(p, cfg, val_mid, val_end))),
        "test": int(len(sensitivity_region_starts(p, cfg, val_end, len(df)))),
    }


def extended_event_zero_audit(base, df, manifest, cfg) -> Dict[str, Any]:
    """Worst-case audit over the largest history used anywhere in the grid."""
    raw_driver = df[base.RAW_DRIVER_COLS].to_numpy(np.float64)
    zero_rows = np.any(raw_driver == 0.0, axis=1)
    bad = []
    checked = 0
    for family, fam in manifest["anomaly_families"].items():
        for event in fam["events"]:
            checked += 1
            s = int(event["response_start_index"])
            e = int(event["response_end_index_exclusive"])
            a = s - MAX_GRID_HISTORY
            b = e + int(cfg.response_horizon)
            idx = np.where(zero_rows[max(a, 0):min(b, len(df))])[0] + max(a, 0)
            if len(idx):
                bad.append({
                    "anomaly_type": family,
                    "event_id": int(event["event_id"]),
                    "response_start_index": s,
                    "zero_indices_in_extended_dependency": [int(x) for x in idx],
                })
    return {
        "max_grid_history_samples": MAX_GRID_HISTORY,
        "events_checked": checked,
        "all_extended_dependency_blocks_zero_free": len(bad) == 0,
        "violations": bad,
        "raw_zero_rows_removed": False,
        "pass": len(bad) == 0,
    }


def architecture_check(base, model, temp, loader, device, cfg) -> Dict[str, Any]:
    model.eval()
    temp.eval()
    thermal, driver, target, _ = next(iter(loader))
    thermal = thermal[:8].to(device)
    driver = driver[:8].to(device)
    target = target[:8].to(device)

    with torch.no_grad():
        a = model(thermal, driver, target)
        b = model(thermal, driver, target=None)
        tp = temp(thermal)

    p = a["p"]
    rebuilt = torch.sum(p.unsqueeze(-1) * a["candidate_correction"], dim=1)
    checks = {
        "thermal_input_shape": list(thermal.shape),
        "driver_buffer_shape": list(driver.shape),
        "target_shape": list(target.shape),
        "number_of_lag_candidates": int(p.shape[1]),
        "expected_number_of_lag_candidates": int(len(base.lag_values(cfg))),
        "actual_model_history": int(max(cfg.thermal_context, cfg.lag_max + cfg.driver_context)),
        "support_history_samples": int(support_history_for_cfg(cfg)),
        "kernel_sum_max_abs_error": float(torch.max(torch.abs(p.sum(dim=1) - 1)).cpu()),
        "baseline_matches_reused_temperature_max_abs_error": float(torch.max(torch.abs(a["baseline"] - tp)).cpu()),
        "weighted_correction_reconstruction_max_abs_error": float(torch.max(torch.abs(a["weighted_correction"] - rebuilt)).cpu()),
        "final_additive_link_max_abs_error": float(torch.max(torch.abs(a["pred"] - (a["baseline"] + a["weighted_correction"]))).cpu()),
        "prediction_target_independence_max_abs_error": float(torch.max(torch.abs(a["pred"] - b["pred"])).cpu()),
        "kernel_target_independence_max_abs_error": float(torch.max(torch.abs(a["p"] - b["p"])).cpu()),
    }
    tol = 1e-6
    checks["pass"] = bool(
        checks["actual_model_history"] <= support_history_for_cfg(cfg)
        and checks["number_of_lag_candidates"] == checks["expected_number_of_lag_candidates"]
        and checks["kernel_sum_max_abs_error"] < tol
        and checks["baseline_matches_reused_temperature_max_abs_error"] < tol
        and checks["weighted_correction_reconstruction_max_abs_error"] < tol
        and checks["final_additive_link_max_abs_error"] < tol
        and checks["prediction_target_independence_max_abs_error"] < tol
        and checks["kernel_target_independence_max_abs_error"] < tol
    )
    return checks


def internal_selection(base, df, cfg, device, seed_dir: Path, full_dir: Path,
                       train_end: int, train_cut: int) -> Dict[str, Any]:
    selection_dir = seed_dir / "selection"
    selection_dir.mkdir(parents=True, exist_ok=True)
    out_json = selection_dir / "INTERNAL_SELECTION.json"
    if out_json.exists():
        return json_load(out_json)

    base.seed_everything(cfg.seed)
    p = base.strict_prepare_data(
        df, cfg,
        scaler_fit_end=train_cut,
        logical_train_end=train_cut,
        logical_val_end=train_end,
    )
    fit_starts = sensitivity_region_starts(p, cfg, 0, train_cut)
    select_starts = sensitivity_region_starts(p, cfg, train_cut, train_end)
    assert_sensitivity_region_dependencies(fit_starts, 0, train_cut, cfg, "Train-fit")
    assert_sensitivity_region_dependencies(select_starts, train_cut, train_end, cfg, "Train-select")
    assert_sensitivity_disjoint(fit_starts, select_starts, cfg, "Train-fit", "Train-select")

    fit_loader = base.make_loader(p, fit_starts, cfg, shuffle=False)
    select_loader = base.make_loader(p, select_starts, cfg, shuffle=False)

    src = get_01_seed_dir(full_dir, cfg.seed)
    temp_ckpt = src / "selection" / "temp_only_best_model.pt"
    temp = base.load_temperature_model(cfg, temp_ckpt, device)
    fit_temp = base.infer_temp_only(temp, fit_loader, device)
    select_temp = base.infer_temp_only(temp, select_loader, device)

    evidence_bank = base.fit_lag_evidence_bank(p, cfg, fit_starts, fit_temp)
    fit_ev = base.crossfit_train_direct_q(p, cfg, fit_starts, fit_temp, n_folds=5)
    select_ev = evidence_bank.evaluate(
        p, select_starts, select_temp["pred"], select_temp["target"], cfg
    )
    fit_q_lookup = base.build_q_lookup(len(p.raw), fit_starts, fit_ev["q_direct"])
    select_q_lookup = base.build_q_lookup(len(p.raw), select_starts, select_ev["q_direct"])

    model = base.DRCNet(cfg).to(device)
    model.load_temperature_baseline(temp, freeze=True)
    base.train_drc(
        model=model,
        train_loader=fit_loader,
        val_loader=select_loader,
        device=device,
        cfg=cfg,
        outdir=selection_dir,
        train_q_lookup=fit_q_lookup,
        val_q_lookup=select_q_lookup,
    )
    saved = torch.load(selection_dir / "drc_best_model.pt", map_location="cpu")
    epoch = int(saved["epoch"])
    best_val = float(saved["best_val"])

    source_sel = json_load(src / "selection" / "INTERNAL_SELECTION.json")
    out = {
        "seed": int(cfg.seed),
        "sensitivity_config_id": str(cfg.sensitivity_config_id),
        "support_history_samples": int(support_history_for_cfg(cfg)),
        "train_fit_raw_region": [0, int(train_cut)],
        "train_select_raw_region": [int(train_cut), int(train_end)],
        "train_fit_window_count": int(len(fit_starts)),
        "train_select_window_count": int(len(select_starts)),
        "internal_scaler_fit_end_exclusive": int(train_cut),
        "thermal_baseline_reused_from_01": True,
        "thermal_source_selected_epoch": int(source_sel["thermal_selected_epoch"]),
        "drc_selected_epoch": int(epoch),
        "drc_best_selection_loss": float(best_val),
        "reference_lag_train_fit_min": int(evidence_bank.reference_lag),
        "q_crossfit_purge_radius_samples": int(fit_ev["purge_radius"][0]),
        "actual_model_history_samples": int(max(cfg.thermal_context, cfg.lag_max + cfg.driver_context)),
        "uses_outer_validation_15pct": False,
        "uses_test": False,
        "pass": True,
    }
    json_dump(out, out_json)
    return out


def final_train(base, df, cfg, device, seed_dir: Path, full_dir: Path,
                train_end: int, val_end: int, selected: Dict[str, Any],
                protocol_fingerprint: Dict[str, Any]):
    done = seed_dir / "TRAINING_COMPLETE.json"
    ckpt = seed_dir / "drc_sensitivity_final.pt"
    state_npz = seed_dir / "model_state_backup.npz"

    p = base.strict_prepare_data(
        df, cfg,
        scaler_fit_end=train_end,
        logical_train_end=train_end,
        logical_val_end=val_end,
    )
    starts = sensitivity_region_starts(p, cfg, 0, train_end)
    assert_sensitivity_region_dependencies(starts, 0, train_end, cfg, "Final full Train")
    loader = base.make_loader(p, starts, cfg, shuffle=False)

    temp_src = get_01_seed_dir(full_dir, cfg.seed) / "thermal_baseline_final.pt"
    temp = base.load_temperature_model(cfg, temp_src, device)

    if done.exists() and ckpt.exists() and state_npz.exists():
        rec = json_load(done)
        if rec.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError("Existing training artifacts belong to another protocol.")
        if rec.get("sensitivity_config_id") != cfg.sensitivity_config_id:
            raise RuntimeError("Existing training artifacts belong to another sensitivity config.")
        model = base.DRCNet(cfg).to(device)
        saved = torch.load(ckpt, map_location=device)
        model.load_state_dict(saved["model_state"])
        model.baseline_frozen = True
        for q in model.thermal_encoder.parameters():
            q.requires_grad = False
        for q in model.baseline_decoder.parameters():
            q.requires_grad = False
        model.eval()
        return p, temp, model, rec

    # Recompute q for each sensitivity geometry/config on the SAME common full-Train
    # target starts. This is intentionally Train-only and avoids assuming the 01 q
    # cache remains valid after lag-grid/loss-hyperparameter changes.
    full_temp = base.infer_temp_only(temp, loader, device)
    q_ev = base.crossfit_train_direct_q(p, cfg, starts, full_temp, n_folds=5)
    q_lookup = base.build_q_lookup(len(p.raw), starts, q_ev["q_direct"])

    base.seed_everything(cfg.seed)
    model = base.DRCNet(cfg).to(device)
    model.load_temperature_baseline(temp, freeze=True)
    t0 = time.time()
    hist = base.strict_train_drc_fixed_epochs(
        model=model,
        train_loader=loader,
        device=device,
        cfg=cfg,
        epochs=int(selected["drc_selected_epoch"]),
        train_q_lookup=q_lookup,
    )
    seconds = float(time.time() - t0)
    hist.to_csv(seed_dir / "drc_final_training_history.csv", index=False, encoding="utf-8-sig")

    payload = {
        "model_state": model.state_dict(),
        "sensitivity_config_id": str(cfg.sensitivity_config_id),
        "seed": int(cfg.seed),
        "selected_epoch": int(selected["drc_selected_epoch"]),
        "protocol_fingerprint": protocol_fingerprint,
    }
    torch.save(payload, ckpt)
    base.strict_save_state_dict_npz(
        state_npz,
        {"drc": model},
        {
            "seed": int(cfg.seed),
            "sensitivity_config_id": str(cfg.sensitivity_config_id),
            "protocol_fingerprint": protocol_fingerprint,
            "selected_epoch": int(selected["drc_selected_epoch"]),
        },
    )
    np.savez_compressed(
        str(seed_dir / "training_auxiliary_cache.npz"),
        train_starts=starts.astype(np.int64),
        train_q_direct=q_ev["q_direct"].astype(np.float32),
        reference_lag_min=q_ev["reference_lag"].astype(np.int64),
        purge_radius_samples=q_ev["purge_radius"].astype(np.int64),
    )

    clone = base.DRCNet(cfg).to(device)
    saved = torch.load(ckpt, map_location=device)
    clone.load_state_dict(saved["model_state"])
    clone.eval()
    model.eval()
    thermal, driver, _, _ = next(iter(loader))
    thermal = thermal[:8].to(device)
    driver = driver[:8].to(device)
    with torch.no_grad():
        y1 = model(thermal, driver, target=None)["pred"]
        y2 = clone(thermal, driver, target=None)["pred"]
    reload_err = float(torch.max(torch.abs(y1 - y2)).cpu())
    arch = architecture_check(base, model, temp, loader, device, cfg)
    if reload_err > 1e-6 or not arch["pass"]:
        raise RuntimeError("Sensitivity checkpoint/architecture verification failed.")

    rec = {
        "seed": int(cfg.seed),
        "sensitivity_config_id": str(cfg.sensitivity_config_id),
        "protocol_fingerprint": protocol_fingerprint,
        "support_history_samples": int(support_history_for_cfg(cfg)),
        "full_train_raw_region": [0, int(train_end)],
        "full_train_window_count": int(len(starts)),
        "scaler_fit_source": "full 55% Train only",
        "thermal_baseline_reused_from_01": True,
        "thermal_source_checkpoint": str(temp_src),
        "drc_selected_epoch": int(selected["drc_selected_epoch"]),
        "drc_training_seconds": seconds,
        "auxiliary_q_recomputed_for_sensitivity_config": True,
        "reference_lag_full_train_min": int(q_ev["reference_lag"][0]),
        "q_crossfit_purge_radius_samples": int(q_ev["purge_radius"][0]),
        "checkpoint_reload_max_abs_error": reload_err,
        "architecture_integrity": arch,
        "uses_outer_validation_15pct_for_model_training": False,
        "uses_test_for_model_training": False,
        "pass": True,
    }
    json_dump(rec, done)
    return p, temp, model, rec


class _FrozenProtocolReferenceLagPatch(object):
    """
    During controlled evaluation, force the benchmark injection reference lag
    to the frozen TRAIN-only protocol value.

    Sensitivity variants may change lag_max / lag_step, which can change the
    candidate grid or the earliest samples used by the helper that originally
    re-estimated the reference lag. That reference lag is part of the frozen
    controlled-benchmark construction, not a model hyperparameter, so it must
    remain identical to 01/02/03.
    """
    def __init__(self, base, frozen_lag):
        self.base = base
        self.frozen_lag = int(frozen_lag)
        self.original = None

    def __enter__(self):
        self.original = self.base.select_fixed_lag_from_train_raw

        def _frozen_selector(df, prepared, cfg):
            return {
                "selected_lag": int(self.frozen_lag),
                "criterion": (
                    "frozen TRAIN-only reference lag from protocol audit; "
                    "held constant for all sensitivity configurations"
                ),
                "lag_curve": [],
            }

        self.base.select_fixed_lag_from_train_raw = _frozen_selector
        return self

    def __exit__(self, exc_type, exc, tb):
        self.base.select_fixed_lag_from_train_raw = self.original
        return False


class _SensitivityStartPatch(object):
    """Temporarily make 01 evaluation use this config\'s strict sensitivity support."""
    def __init__(self, base):
        self.base = base
        self.original = None

    def __enter__(self):
        self.original = self.base.strict_region_starts
        self.base.strict_region_starts = sensitivity_region_starts
        return self

    def __exit__(self, exc_type, exc, tb):
        self.base.strict_region_starts = self.original
        return False


def evaluate(base, df, cfg, prepared, temp, model, device, seed_dir: Path,
             manifest, audit, fingerprint) -> Dict[str, Any]:
    # Replace only the EXPECTED COUNTS passed to the unchanged 01 evaluator.
    # The underlying frozen split boundaries, manifest, severities, calibration,
    # metric definitions and injection machinery remain unchanged.
    audit_eval = copy.deepcopy(audit)
    counts = sensitivity_counts(base, df, cfg, audit)
    audit_eval["strict_window_counts"] = {
        "train_fit": int(counts["train_fit"]),
        "train_select": int(counts["train_select"]),
        "final_train": int(counts["final_train"]),
        "validation_reference": int(counts["validation_reference"]),
        "validation_threshold": int(counts["validation_threshold"]),
        "test": int(counts["test"]),
    }

    frozen_reference_lag = int(
        audit["fixed_lag_train_only"]["selected_lag_min"]
    )

    with _SensitivityStartPatch(base), _FrozenProtocolReferenceLagPatch(
        base, frozen_reference_lag
    ):
        out = base.strict_clean_and_controlled_evaluation(
            df=df,
            cfg=cfg,
            prepared=prepared,
            temp=temp,
            drc=model,
            device=device,
            seed_dir=seed_dir,
            manifest=manifest,
            audit=audit_eval,
            protocol_fingerprint=fingerprint,
        )

    # 04 aggregates only the sensitivity DRC configuration. Temperature-only is
    # still computed inside 01 evaluation for invariant checking but is not a
    # sensitivity point.
    rows = []
    for r in out["controlled_rows"]:
        if r.get("method") != "DRC_full":
            continue
        x = dict(r)
        x["method"] = str(cfg.sensitivity_config_id)
        x["config_id"] = str(cfg.sensitivity_config_id)
        x["config_name"] = CONFIG_REGISTRY[str(cfg.sensitivity_config_id)]["name"]
        rows.append(x)
    out["controlled_rows"] = rows
    out["sensitivity_config_id"] = str(cfg.sensitivity_config_id)
    out["support_history_samples"] = int(support_history_for_cfg(cfg))
    out["support_window_counts"] = counts
    out["controlled_injection_reference_lag_min"] = int(frozen_reference_lag)
    out["controlled_injection_reference_lag_source"] = (
        "frozen 01/00 TRAIN-only protocol audit; not recomputed per sensitivity config"
    )
    out["normal_response_modeling_sensitivity_config"] = out["normal_response_modeling"].get("DRC_full")
    pd.DataFrame(rows).to_csv(seed_dir / "controlled_metrics.csv", index=False, encoding="utf-8-sig")
    return out


def one_seed(base, df, lock, manifest, audit, fingerprint, t_csv, v_csv,
             output_root: Path, full_dir: Path, config_id: str, seed: int,
             device, cpu: bool, force_retrain: bool) -> Dict[str, Any]:
    seed_dir = output_root / config_id / ("seed_%d" % int(seed))
    seed_dir.mkdir(parents=True, exist_ok=True)
    report_path = seed_dir / ("seed_%d_report.json" % int(seed))
    complete_path = seed_dir / "COMPLETE.json"

    if complete_path.exists() and report_path.exists() and not force_retrain:
        c = json_load(complete_path)
        if c.get("protocol_fingerprint") != fingerprint or c.get("sensitivity_config_id") != config_id:
            raise RuntimeError("Existing completed seed belongs to another protocol/config: %s" % seed_dir)
        print("[RESUME] %s seed=%d already COMPLETE; skipping." % (config_id, seed))
        return json_load(report_path)

    if force_retrain and seed_dir.exists():
        backup = seed_dir.with_name(seed_dir.name + "_backup_before_force_retrain")
        if backup.exists():
            raise RuntimeError("Backup path already exists: %s" % backup)
        shutil.copytree(str(seed_dir), str(backup))
        for p in seed_dir.iterdir():
            if p.is_dir():
                shutil.rmtree(str(p))
            else:
                p.unlink()

    cfg = configure_cfg(base, lock, audit, seed, seed_dir, t_csv, v_csv, cpu, config_id)
    train_end = int(lock["train_end_exclusive"])
    val_end = int(lock["validation_end_exclusive"])
    train_cut = int(audit["future_training_code_contract"]["internal_model_selection"]["selection_raw_region"][0])

    json_dump({
        "status": "RUNNING",
        "seed": int(seed),
        "sensitivity_config_id": config_id,
        "protocol_fingerprint": fingerprint,
        "started_unix_time": float(time.time()),
    }, seed_dir / "RUNNING.json")

    try:
        selected = internal_selection(
            base, df, cfg, device, seed_dir, full_dir, train_end, train_cut
        )
        prepared, temp, model, training = final_train(
            base, df, cfg, device, seed_dir, full_dir,
            train_end, val_end, selected, fingerprint
        )
        ev = evaluate(
            base, df, cfg, prepared, temp, model, device,
            seed_dir, manifest, audit, fingerprint
        )

        report = {
            "report_type": "04 DRC-Net sensitivity seed report",
            "status": "COMPLETE",
            "seed": int(seed),
            "sensitivity_config_id": config_id,
            "config_name": CONFIG_REGISTRY[config_id]["name"],
            "factor": CONFIG_REGISTRY[config_id]["factor"],
            "factor_value": CONFIG_REGISTRY[config_id]["value"],
            "settings": {
                "lag_max": int(cfg.lag_max),
                "lag_step": int(cfg.lag_step),
                "driver_context": int(cfg.driver_context),
                "lambda_kernel_match": float(cfg.lambda_kernel_match),
                "beta": float(cfg.beta),
                "support_history_samples": int(support_history_for_cfg(cfg)),
            },
            "protocol_fingerprint": fingerprint,
            "selection": selected,
            "training": training,
            "evaluation": ev,
        }
        json_dump(report, report_path)

        complete = {
            "status": "COMPLETE",
            "seed": int(seed),
            "sensitivity_config_id": config_id,
            "protocol_fingerprint": fingerprint,
            "report_sha256": sha256_file(report_path),
            "model_sha256": sha256_file(seed_dir / "drc_sensitivity_final.pt"),
            "evaluation_cache_sha256": sha256_file(seed_dir / ("seed_%d_cache.npz" % int(seed))),
        }
        json_dump(complete, complete_path)
        running = seed_dir / "RUNNING.json"
        if running.exists():
            running.unlink()
        return report

    except Exception:
        json_dump({
            "status": "FAILED",
            "seed": int(seed),
            "sensitivity_config_id": config_id,
            "protocol_fingerprint": fingerprint,
            "traceback": traceback.format_exc(),
        }, seed_dir / "FAILED.json")
        raise


def mean_std(vals: Sequence[Any]) -> Dict[str, Any]:
    a = np.asarray([float(x) for x in vals if x is not None and np.isfinite(float(x))], dtype=float)
    if len(a) == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


def collect_existing_reports(output_root: Path) -> List[Dict[str, Any]]:
    reports = []
    for cid in TRAINABLE_CONFIG_IDS:
        root = output_root / cid
        if not root.exists():
            continue
        for seed in FORMAL_SEEDS:
            p = root / ("seed_%d" % seed) / ("seed_%d_report.json" % seed)
            c = root / ("seed_%d" % seed) / "COMPLETE.json"
            if p.exists() and c.exists():
                r = json_load(p)
                if r.get("status") == "COMPLETE":
                    reports.append(r)
    return reports


def collect_base_reference_reports(full_dir: Path, fingerprint: Dict[str, Any]) -> List[Dict[str, Any]]:
    # Import frozen 01 FULL per-seed results as the central sensitivity point.
    # No BASE training or evaluation is performed in 04.
    reports = []
    for seed in FORMAL_SEEDS:
        p = get_01_seed_dir(full_dir, seed) / ("seed_%d_report.json" % int(seed))
        if not p.exists():
            raise FileNotFoundError("Missing frozen 01 seed report: %s" % p)
        src = json_load(p)
        src_fp = src.get("protocol_fingerprint")
        if isinstance(src_fp, dict) and src_fp != fingerprint:
            raise RuntimeError("01 protocol fingerprint mismatch for seed %d." % int(seed))

        ev_src = src.get("evaluation", src)
        rows_src = ev_src.get("controlled_rows")
        if not isinstance(rows_src, list):
            raise RuntimeError("No controlled_rows found in frozen 01 report: %s" % p)

        rows = []
        for r in rows_src:
            if r.get("method") != "DRC_full":
                continue
            x = dict(r)
            x["method"] = "BASE"
            x["config_id"] = "BASE"
            x["config_name"] = CONFIG_REGISTRY["BASE"]["name"]
            rows.append(x)
        if len(rows) != 12:
            raise RuntimeError(
                "Frozen 01 seed %d has %d DRC_full controlled rows; expected 12."
                % (int(seed), len(rows))
            )

        normal_src = ev_src.get("normal_response_modeling", src.get("normal_response_modeling", {}))
        normal = normal_src.get("DRC_full") if isinstance(normal_src, dict) else None

        reports.append({
            "report_type": "04 imported frozen 01 BASE reference",
            "status": "COMPLETE",
            "seed": int(seed),
            "sensitivity_config_id": "BASE",
            "config_name": CONFIG_REGISTRY["BASE"]["name"],
            "factor": "central",
            "factor_value": None,
            "protocol_fingerprint": fingerprint,
            "source_01_report": str(p),
            "imported_without_retraining": True,
            "evaluation": {
                "controlled_rows": rows,
                "normal_response_modeling_sensitivity_config": normal,
            },
        })
    return reports


def collect_all_reports(output_root: Path, full_dir: Path,
                        fingerprint: Dict[str, Any]) -> List[Dict[str, Any]]:
    return collect_base_reference_reports(full_dir, fingerprint) + collect_existing_reports(output_root)


def aggregate_controlled(reports: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    flat = []
    for rep in reports:
        cid = rep["sensitivity_config_id"]
        for r in rep["evaluation"]["controlled_rows"]:
            x = dict(r)
            x["config_id"] = cid
            x["config_name"] = CONFIG_REGISTRY[cid]["name"]
            flat.append(x)
    if not flat:
        return []

    metrics = [
        "WindowPrecision", "WindowRecall", "WindowF1", "WindowFAR", "WindowMDR",
        "PRAUC", "ROCAUC", "EventPrecision", "EventRecall", "EventF1",
        "FalseAlarmEventsPerDay", "MeanDetectionDelay_min", "MedianDetectionDelay_min",
        "AnomalyPrevalence",
    ]
    df = pd.DataFrame(flat)
    out = []
    group_cols = ["config_id", "config_name", "anomaly_type", "severity_level", "severity_value"]
    for key, g in df.groupby(group_cols, sort=False):
        row = dict(zip(group_cols, key))
        row["n_seeds"] = int(g["seed"].nunique())
        for m in metrics:
            if m in g.columns:
                row[m] = mean_std(g[m].tolist())
        out.append(row)
    return out


def aggregate_normal(reports: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for rep in reports:
        metric = rep["evaluation"].get("normal_response_modeling_sensitivity_config")
        if not isinstance(metric, dict):
            continue
        rows.append({
            "config_id": rep["sensitivity_config_id"],
            "config_name": rep["config_name"],
            "seed": int(rep["seed"]),
            **metric,
        })
    if not rows:
        return []
    df = pd.DataFrame(rows)
    out = []
    value_cols = [c for c in df.columns if c not in ("config_id", "config_name", "seed")]
    for (cid, name), g in df.groupby(["config_id", "config_name"], sort=False):
        row = {"config_id": cid, "config_name": name, "n_seeds": int(g["seed"].nunique())}
        for c in value_cols:
            try:
                row[c] = mean_std(g[c].tolist())
            except Exception:
                pass
        out.append(row)
    return out


def aggregate_core_per_seed(reports: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for rep in reports:
        core = []
        for r in rep["evaluation"]["controlled_rows"]:
            key = (str(r["anomaly_type"]), int(r["severity_level"]))
            if key in CORE_SCENARIOS:
                core.append(r)
        if len(core) != 6:
            raise RuntimeError(
                "%s seed=%s has %d core scenario rows; expected 6."
                % (rep["sensitivity_config_id"], rep["seed"], len(core))
            )
        row = {
            "config_id": rep["sensitivity_config_id"],
            "config_name": rep["config_name"],
            "seed": int(rep["seed"]),
        }
        for m in PAPER_SENSITIVITY_CORE_METRICS:
            vals = [float(x[m]) for x in core if x.get(m) is not None and np.isfinite(float(x[m]))]
            row[m] = float(np.mean(vals)) if vals else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def build_factor_curve_table(reports: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    per_seed = aggregate_core_per_seed(reports)
    rows = []
    for factor, points in FACTOR_CURVES.items():
        for value, cid in points:
            g = per_seed[per_seed["config_id"] == cid]
            if len(g) == 0:
                continue
            row = {
                "factor": factor,
                "value": value,
                "config_id": cid,
                "config_name": CONFIG_REGISTRY[cid]["name"],
                "is_central": bool(cid == "BASE"),
                "n_seeds": int(g["seed"].nunique()),
            }
            for m in PAPER_SENSITIVITY_CORE_METRICS:
                s = mean_std(g[m].tolist())
                row[m + "_mean"] = s["mean"]
                row[m + "_std"] = s["std"]
            rows.append(row)
    return pd.DataFrame(rows)


def write_scenario_tables(rows: List[Dict[str, Any]], tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    simple = []
    for r in rows:
        x = {
            "config_id": r["config_id"],
            "config_name": r["config_name"],
            "anomaly_type": r["anomaly_type"],
            "severity_level": r["severity_level"],
            "severity_value": r["severity_value"],
            "n_seeds": r["n_seeds"],
        }
        for m in PAPER_METRICS:
            if m in r and isinstance(r[m], dict):
                x[m + "_mean"] = r[m]["mean"]
                x[m + "_std"] = r[m]["std"]
        simple.append(x)
    pd.DataFrame(simple).to_csv(tables_dir / "04_all_scenarios_mean_std.csv", index=False, encoding="utf-8-sig")


def startup_audit(base, project_root: Path, full_dir: Path, t_csv: Path, v_csv: Path,
                  lock, manifest, audit, fingerprint, cpu: bool) -> Dict[str, Any]:
    base_audit = base.strict_startup_audit(
        project_root, t_csv, v_csv, lock, manifest, audit, fingerprint, cpu
    )

    summary = full_dir / "outputs" / "01_FULL_DRC_10SEED_SUMMARY.json"
    if not summary.exists():
        raise FileNotFoundError("Missing 01 formal summary: %s" % summary)
    s = json_load(summary)
    if not bool(s.get("formal_10_seed_complete")) or int(s.get("n_completed_seeds", 0)) != 10:
        raise RuntimeError("01 FULL summary is not a complete formal 10-seed run.")

    artifacts = {str(seed): verify_01_seed_artifacts(full_dir, seed) for seed in FORMAL_SEEDS}

    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    df = base.load_month(str(t_csv), str(v_csv))

    # Verify that the frozen defaults exactly match the predeclared central point.
    central_cfg = configure_cfg(base, lock, audit, 42, Path("_audit"), t_csv, v_csv, cpu, "BASE")
    central_actual = {
        "lag_max": int(central_cfg.lag_max),
        "lag_step": int(central_cfg.lag_step),
        "lambda_kernel_match": float(central_cfg.lambda_kernel_match),
        "beta": float(central_cfg.beta),
    }
    if central_actual != CENTRAL_SETTINGS:
        raise RuntimeError("Frozen 01 defaults differ from predeclared 04 central settings: %s" % central_actual)

    support_counts = {}
    for cid in CONFIG_IDS:
        cfg_i = configure_cfg(base, lock, audit, 42, Path("_audit") / cid,
                              t_csv, v_csv, cpu, cid)
        counts_i = sensitivity_counts(base, df, cfg_i, audit)
        support_counts[cid] = {
            "support_history_samples": int(support_history_for_cfg(cfg_i)),
            "strict_window_counts": counts_i,
        }

    expected_90 = {
        "train_fit": 13839,
        "train_select": 3386,
        "final_train": 17324,
        "validation_reference": 2277,
        "validation_threshold": 2277,
        "test": 9405,
    }
    for cid, info in support_counts.items():
        expected = expected_90
        if info["support_history_samples"] != 90:
            raise RuntimeError("04 support history must remain exactly 90 min for %s." % cid)
        if info["strict_window_counts"] != expected:
            raise RuntimeError(
                "04 support counts changed unexpectedly for %s: %s"
                % (cid, info["strict_window_counts"])
            )

    zero_audit = extended_event_zero_audit(base, df, manifest, central_cfg)
    if not zero_audit["pass"]:
        raise RuntimeError(
            "At least one frozen controlled event is not zero-free under "
            "the frozen 90-min sensitivity dependency."
        )

    # No-training forward audit for all 9 curve points using the real seed-42
    # frozen final thermal baseline. BASE is audited only and never trained in 04.
    checks = {}
    temp_ckpt = get_01_seed_dir(full_dir, 42) / "thermal_baseline_final.pt"
    train_end = int(lock["train_end_exclusive"])
    val_end = int(lock["validation_end_exclusive"])
    for cid in CONFIG_IDS:
        cfg = configure_cfg(base, lock, audit, 42, Path("_audit") / cid, t_csv, v_csv, cpu, cid)
        actual_history = int(max(cfg.thermal_context, cfg.lag_max + cfg.driver_context))
        if actual_history > MAX_GRID_HISTORY:
            raise RuntimeError(
                "Config %s requires history=%d > MAX_GRID_HISTORY=%d"
                % (cid, actual_history, MAX_GRID_HISTORY)
            )
        p = base.strict_prepare_data(df, cfg, scaler_fit_end=train_end,
                                     logical_train_end=train_end, logical_val_end=val_end)
        starts = sensitivity_region_starts(p, cfg, 0, train_end)[:max(16, cfg.batch_size)]
        loader = base.make_loader(p, starts, cfg, shuffle=False)
        temp = base.load_temperature_model(cfg, temp_ckpt, device)
        model = base.DRCNet(cfg).to(device)
        model.load_temperature_baseline(temp, freeze=True)
        ch = architecture_check(base, model, temp, loader, device, cfg)
        if not ch["pass"]:
            raise RuntimeError("04 forward audit failed for %s" % cid)
        checks[cid] = ch

    return {
        "status": "PASS",
        "report_type": "04 sensitivity startup protocol audit",
        "protocol_fingerprint": fingerprint,
        "base_01_startup_audit": base_audit,
        "full_reference_dir": str(full_dir),
        "full_reference_summary": str(summary),
        "frozen_01_seed_artifacts": artifacts,
        "predeclared_factor_grid": FACTOR_CURVES,
        "central_settings": CENTRAL_SETTINGS,
        "support_policy": {
            "base_history_samples": int(BASE_HISTORY),
            "max_grid_history_samples": int(MAX_GRID_HISTORY),
            "rule": "exact frozen 90-min support for every sensitivity configuration",
            "base_is_imported_from_01_without_retraining": True,
            "per_config": support_counts,
            "controlled_event_extended_zero_audit": zero_audit,
        },
        "config_registry": CONFIG_REGISTRY,
        "forward_checks": checks,
        "leakage_contract": {
            "internal_scaler_source": "Train-fit only",
            "internal_epoch_selection_source": "Train-fit / Train-select only",
            "final_scaler_source": "full 55% Train only",
            "final_model_fit_source": "full 55% Train only",
            "auxiliary_q_source": "Train only with purged blocked cross-fitting, recomputed per sensitivity config",
            "validation_A_role": "normal reference distribution only",
            "validation_B_role": "normal Q0.99 threshold only",
            "validation_anomaly_labels_used": False,
            "test_used_for_model_or_threshold_selection": False,
            "test_target_passed_into_drc_forward_at_inference": False,
            "controlled_positions_source": "frozen manifest only",
            "controlled_positions_model_score_independent": True,
            "raw_zero_rows_removed": False,
        },
        "interpretation_contract": (
            "04 is robustness/sensitivity analysis around frozen defaults, not hyperparameter optimization. "
            "A neighboring value performing better does not trigger a change to the frozen main model."
        ),
    }


def parse_args():
    p = argparse.ArgumentParser(description="04_sensitivity: strict 10-seed DRC-Net OFAT sensitivity analysis")
    p.add_argument("--project-root", default=None)
    p.add_argument("--full-dir", default=None, help="Existing frozen 01_full_drc_V1_3 directory")
    p.add_argument("--protocol-dir", default=None)
    p.add_argument("--outdir", default=None, help="Default: <this 04 folder>/outputs")
    p.add_argument("--configs", nargs="+", default=list(TRAINABLE_CONFIG_IDS), choices=list(TRAINABLE_CONFIG_IDS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(FORMAL_SEEDS))
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    script_path = Path(__file__).resolve()
    project_root = resolve_project_root(script_path, args.project_root)
    full_dir = find_full_dir(project_root, args.full_dir)
    base = load_base_module(full_dir)

    t_csv = project_root / "730T.csv"
    v_csv = project_root / "730V.csv"
    if not t_csv.exists() or not v_csv.exists():
        raise FileNotFoundError("Expected 730T.csv and 730V.csv directly under %s" % project_root)

    lock_path, manifest_path, audit_path = base.strict_find_protocol_files(project_root, args.protocol_dir)
    lock, manifest, audit, fingerprint = base.strict_verify_protocol(
        project_root, t_csv, v_csv, lock_path, manifest_path, audit_path
    )

    output_root = Path(args.outdir).expanduser().resolve() if args.outdir else script_path.parent / "outputs"
    output_root.mkdir(parents=True, exist_ok=True)

    start = startup_audit(
        base, project_root, full_dir, t_csv, v_csv,
        lock, manifest, audit, fingerprint, bool(args.cpu)
    )
    json_dump(start, output_root / "04_STARTUP_PROTOCOL_AUDIT.json")

    print("=" * 92)
    print("04 SENSITIVITY STARTUP AUDIT: PASS")
    print("=" * 92)
    print("Project root:", project_root)
    print("01 FULL reference:", full_dir)
    print("Output root:", output_root)
    print("BASE reference: imported from frozen 01; not retrained in 04")
    print("Support rule: max(90 min, actual model history)")
    print("Per-config support:", start["support_policy"]["per_config"])
    print("Frozen event positions and severities: unchanged")
    print("Formal seeds:", FORMAL_SEEDS)
    print("04 purpose: sensitivity/robustness only; NOT post-hoc parameter optimization")

    if args.audit_only:
        print("Audit-only requested. No sensitivity training started.")
        return

    seeds = [int(x) for x in args.seeds]
    configs = [str(x) for x in args.configs]
    if len(seeds) != 10 or set(seeds) != set(FORMAL_SEEDS):
        print("[NOTE] Formal paper protocol uses exactly 10 seeds; current invocation is a smoke/partial run.")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print("Device:", device)
    df = base.load_month(str(t_csv), str(v_csv))

    for cid in configs:
        print("\n" + "=" * 92)
        print("04 CONFIG %s | %s" % (cid, CONFIG_REGISTRY[cid]["name"]))
        print("=" * 92)
        for seed in seeds:
            print("\n" + "#" * 92)
            print("%s | seed=%d" % (cid, seed))
            print("#" * 92)
            one_seed(
                base, df, lock, manifest, audit, fingerprint,
                t_csv, v_csv, output_root, full_dir,
                cid, seed, device, bool(args.cpu), bool(args.force_retrain)
            )

            existing_new = collect_existing_reports(output_root)
            all_reports = collect_all_reports(output_root, full_dir, fingerprint)
            controlled = aggregate_controlled(all_reports)
            normal = aggregate_normal(all_reports)
            curves = build_factor_curve_table(all_reports)
            partial = {
                "status": "PARTIAL",
                "protocol_fingerprint": fingerprint,
                "reference_config_imported_from_01": "BASE",
                "support_policy": "max(90 min, actual model history)",
                "completed_new_config_seed_pairs": [
                    [r["sensitivity_config_id"], int(r["seed"])] for r in existing_new
                ],
                "controlled_mean_std": controlled,
                "normal_response_mean_std": normal,
                "factor_curve_core_six_scenarios": curves.to_dict(orient="records"),
                "registry": CONFIG_REGISTRY,
            }
            json_dump(partial, output_root / "04_SENSITIVITY_PARTIAL_SUMMARY.json")

    existing_new = collect_existing_reports(output_root)
    all_reports = collect_all_reports(output_root, full_dir, fingerprint)
    controlled = aggregate_controlled(all_reports)
    normal = aggregate_normal(all_reports)
    curves = build_factor_curve_table(all_reports)

    formal_pairs = {(cid, seed) for cid in TRAINABLE_CONFIG_IDS for seed in FORMAL_SEEDS}
    got_pairs = {(r["sensitivity_config_id"], int(r["seed"])) for r in existing_new}
    formal_complete = (formal_pairs == got_pairs)

    summary = {
        "report_type": "04 DRC-Net 10-seed OFAT sensitivity aggregate",
        "protocol_version": base.STRICT_PROTOCOL_VERSION,
        "protocol_fingerprint": fingerprint,
        "formal_seeds": list(FORMAL_SEEDS),
        "reference_config_imported_from_01": "BASE",
        "support_policy": "max(90 min, actual model history)",
        "central_settings": CENTRAL_SETTINGS,
        "factor_curves": FACTOR_CURVES,
        "registry": CONFIG_REGISTRY,
        "completed_config_seed_pairs": sorted([[a, b] for a, b in got_pairs], key=lambda x: (x[0], x[1])),
        "n_completed_pairs": int(len(got_pairs)),
        "expected_formal_pairs": int(len(formal_pairs)),
        "controlled_mean_std": controlled,
        "normal_response_mean_std": normal,
        "factor_curve_core_six_scenarios": curves.to_dict(orient="records"),
        "paper_main_metrics": PAPER_METRICS,
        "paper_sensitivity_core_metrics": PAPER_SENSITIVITY_CORE_METRICS,
        "formal_10seed_all8_new_configs_complete": bool(formal_complete),
        "interpretation_contract": (
            "Sensitivity results assess robustness around the already frozen central configuration. "
            "They are not used to retune 01 or replace the paper's frozen default settings."
        ),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "device": str(device),
        },
    }
    json_dump(summary, output_root / "04_SENSITIVITY_10SEED_SUMMARY.json")

    tables = output_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    curves.to_csv(tables / "04_FACTOR_CURVES_CORE6.csv", index=False, encoding="utf-8-sig")
    write_scenario_tables(controlled, tables)
    pd.DataFrame([
        {"config_id": r["sensitivity_config_id"], "seed": int(r["seed"])} for r in existing_new
    ]).sort_values(["config_id", "seed"]).to_csv(
        tables / "04_COMPLETION_MATRIX.csv", index=False, encoding="utf-8-sig"
    )

    print("\n04 complete/current aggregate:", output_root / "04_SENSITIVITY_10SEED_SUMMARY.json")
    print("Completed pairs: %d/%d" % (len(got_pairs), len(formal_pairs)))
    print("Formal all-8-new-config x 10-seed complete:", formal_complete)


if __name__ == "__main__":
    main()
