#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

默认输出：
  03_ablations_V1_0/outputs_09_trainfit_final/

Python 3.8+
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch

SCRIPT_VERSION = "03_09_ABLATIONS_TRAINFIT_10SEED_TRAIN_ONLY_V1_0"
FORMAL_SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
EXPECTED_VARIANTS = ("A2", "A3", "A4", "A5", "A6", "V1", "V2", "V3", "V4", "V5", "V6")
DEV_SHA = "e03cf3d0887c8188f527c3dfa711db83edfcef045d844b6eff626a888653e29a"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _j(x):
    if isinstance(x, dict): return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_j(v) for v in x]
    if isinstance(x, Path): return str(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating):
        y = float(x); return y if np.isfinite(y) else None
    if isinstance(x, float): return x if np.isfinite(x) else None
    return x


def json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_j(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def resolve_root(sp: Path, explicit: Optional[str]) -> Path:
    root = Path(explicit).expanduser().resolve() if explicit else sp.parent.parent.resolve()
    req = [
        root / "730T.csv",
        root / "730V.csv",
        root / "01_full_drc_V1_3" / "01_full_drc.py",
        root / "03_ablations_V1_0" / "03_ablations_V1_1.py",
        root / "01_full_drc_V1_3" / "outputs_09_trainfit_final" / "COMPLETE.json",
    ]
    miss = [str(p) for p in req if not p.exists()]
    if miss:
        raise FileNotFoundError("缺少项目文件：\n- " + "\n- ".join(miss))
    return root


def verify_registry(old03) -> None:
    got = tuple(old03.VARIANT_IDS)
    if got != EXPECTED_VARIANTS:
        raise RuntimeError("03 变体集合发生变化：%r" % (got,))
    for vid in EXPECTED_VARIANTS:
        if vid not in old03.VARIANT_REGISTRY:
            raise RuntimeError("缺少变体定义 %s" % vid)
        if not bool(old03.VARIANT_REGISTRY[vid].get("retrain")):
            raise RuntimeError("变体 %s 未标记为 retrain" % vid)


def load_new_01_artifacts(d01: Path, seed: int) -> Dict[str, Any]:
    sd = d01 / "outputs_09_trainfit_final" / ("seed_%d" % seed)
    temp = sd / "thermal_trainfit_final.pt"
    drc = sd / "drc_trainfit_final.pt"
    done = sd / "TRAINING_COMPLETE.json"
    for p in (temp, drc, done):
        if not p.exists():
            raise FileNotFoundError("新 01 Train-fit artifact 缺失: %s" % p)
    rec = json_load(done)
    if rec.get("status") != "COMPLETE":
        raise RuntimeError("新 01 seed=%d 未 COMPLETE" % seed)
    if rec.get("training_scope") != "Train-fit normal only":
        raise RuntimeError("新 01 seed=%d training_scope 不一致" % seed)
    if rec.get("Train_select_used_for_weight_fitting") is not False:
        raise RuntimeError("新 01 seed=%d Train-select 被用于权重拟合" % seed)
    return {
        "seed_dir": sd,
        "thermal": temp,
        "full_drc": drc,
        "complete": done,
        "record": rec,
    }


def select_variant_epoch(base, old03, VariantDRCNet, df, cfg, device, seed_dir: Path,
                         thermal_pt: Path, train_cut: int, train_end: int,
                         force: bool) -> Dict[str, Any]:
    sdir = seed_dir / "selection"
    sdir.mkdir(parents=True, exist_ok=True)
    out = sdir / "INTERNAL_SELECTION.json"
    if out.exists() and not force:
        rec = json_load(out)
        if (rec.get("variant_id") == cfg.variant_id
                and [int(x) for x in rec.get("train_fit_raw_region", [])] == [0, train_cut]
                and [int(x) for x in rec.get("train_select_raw_region", [])] == [train_cut, train_end]):
            return rec

    base.seed_everything(int(cfg.seed))
    p = base.strict_prepare_data(
        df=df, cfg=cfg,
        scaler_fit_end=train_cut,
        logical_train_end=train_cut,
        logical_val_end=train_end,
    )
    fit_starts = base.strict_region_starts(p, cfg, 0, train_cut)
    sel_starts = base.strict_region_starts(p, cfg, train_cut, train_end)
    base.strict_assert_region_dependencies(fit_starts, 0, train_cut, cfg, "Train-fit")
    base.strict_assert_region_dependencies(sel_starts, train_cut, train_end, cfg, "Train-select")
    base.strict_assert_disjoint_dependencies(fit_starts, sel_starts, cfg, "Train-fit", "Train-select")
    fit_loader = base.make_loader(p, fit_starts, cfg, shuffle=False)
    sel_loader = base.make_loader(p, sel_starts, cfg, shuffle=False)

    temp = base.load_temperature_model(cfg, thermal_pt, device)
    fit_temp = base.infer_temp_only(temp, fit_loader, device)
    sel_temp = base.infer_temp_only(temp, sel_loader, device)

    bank = base.fit_lag_evidence_bank(p, cfg, fit_starts, fit_temp)
    fit_ev = base.crossfit_train_direct_q(p, cfg, fit_starts, fit_temp, n_folds=5)
    sel_ev = bank.evaluate(p, sel_starts, sel_temp["pred"], sel_temp["target"], cfg)
    fit_q = base.build_q_lookup(len(p.raw), fit_starts, fit_ev["q_direct"])
    sel_q = base.build_q_lookup(len(p.raw), sel_starts, sel_ev["q_direct"])

    model = VariantDRCNet(cfg).to(device)
    model.load_temperature_baseline(temp, freeze=True)
    epoch, best_val = old03.train_variant_selection(
        base, model, fit_loader, sel_loader, device, cfg, sdir, fit_q, sel_q
    )

    rec = {
        "status": "COMPLETE",
        "seed": int(cfg.seed),
        "variant_id": cfg.variant_id,
        "train_fit_raw_region": [0, train_cut],
        "train_select_raw_region": [train_cut, train_end],
        "train_fit_window_count": int(len(fit_starts)),
        "train_select_window_count": int(len(sel_starts)),
        "scaler_fit_end_exclusive": train_cut,
        "thermal_baseline_source": str(thermal_pt),
        "thermal_baseline_sha256": sha256_file(thermal_pt),
        "variant_selected_epoch": int(epoch),
        "variant_best_selection_loss": float(best_val),
        "reference_lag_train_fit_min": int(bank.reference_lag),
        "q_crossfit_purge_radius_samples": int(fit_ev["purge_radius"][0]),
        "Train_select_used_for_weight_fitting": False,
        "09_anomaly_labels_used": False,
        "V8R_accessed": False,
    }
    json_dump(rec, out)
    del model, temp
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return rec


def final_train_trainfit(base, old03, VariantDRCNet, df, cfg, device, seed_dir: Path,
                         thermal_pt: Path, train_cut: int, train_end: int,
                         selected: Dict[str, Any], old03_sha: str,
                         force: bool) -> Dict[str, Any]:
    done = seed_dir / "TRAINING_COMPLETE.json"
    ckpt = seed_dir / "variant_trainfit_final.pt"
    if done.exists() and ckpt.exists() and not force:
        rec = json_load(done)
        if (rec.get("status") == "COMPLETE"
                and rec.get("variant_id") == cfg.variant_id
                and [int(x) for x in rec.get("train_fit_raw_region", [])] == [0, train_cut]
                and int(rec.get("variant_selected_epoch", -1)) == int(selected["variant_selected_epoch"])
                and rec.get("variant_checkpoint_sha256") == sha256_file(ckpt)):
            return rec

    p = base.strict_prepare_data(
        df=df, cfg=cfg,
        scaler_fit_end=train_cut,
        logical_train_end=train_cut,
        logical_val_end=train_end,
    )
    starts = base.strict_region_starts(p, cfg, 0, train_cut)
    base.strict_assert_region_dependencies(starts, 0, train_cut, cfg, "Final Train-fit")
    loader = base.make_loader(p, starts, cfg, shuffle=False)

    temp = base.load_temperature_model(cfg, thermal_pt, device)
    tr_temp = base.infer_temp_only(temp, loader, device)
    bank = base.fit_lag_evidence_bank(p, cfg, starts, tr_temp)
    ev = base.crossfit_train_direct_q(p, cfg, starts, tr_temp, n_folds=5)
    q_lookup = base.build_q_lookup(len(p.raw), starts, ev["q_direct"])

    base.seed_everything(int(cfg.seed))
    model = VariantDRCNet(cfg).to(device)
    model.load_temperature_baseline(temp, freeze=True)
    t0 = time.time()
    hist = old03.train_variant_fixed_epochs(
        base, model, loader, device, cfg,
        int(selected["variant_selected_epoch"]), q_lookup
    )
    seconds = float(time.time() - t0)
    hist.to_csv(seed_dir / "variant_trainfit_training_history.csv", index=False, encoding="utf-8-sig")

    torch.save({
        "role": "03_09_trainfit_variant",
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "variant_id": cfg.variant_id,
        "seed": int(cfg.seed),
        "selected_epoch": int(selected["variant_selected_epoch"]),
        "train_fit_raw_region": [0, train_cut],
        "source_03_sha256": old03_sha,
    }, str(ckpt))

    clone = VariantDRCNet(cfg).to(device)
    saved = torch.load(str(ckpt), map_location=device)
    clone.load_state_dict(saved["model_state"])
    clone.eval(); model.eval()
    thermal, driver, _, _ = next(iter(loader))
    thermal = thermal[:8].to(device); driver = driver[:8].to(device)
    with torch.no_grad():
        y1 = model(thermal, driver, target=None)["pred"]
        y2 = clone(thermal, driver, target=None)["pred"]
    reload_err = float(torch.max(torch.abs(y1-y2)).cpu())
    arch = old03.architecture_check(base, model, temp, loader, device, cfg)
    if reload_err > 1e-6 or not bool(arch.get("pass")):
        raise RuntimeError("%s seed=%d checkpoint/architecture check failed" % (cfg.variant_id, cfg.seed))

    rec = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "seed": int(cfg.seed),
        "variant_id": cfg.variant_id,
        "variant_name": old03.VARIANT_REGISTRY[cfg.variant_id]["name"],
        "train_fit_raw_region": [0, train_cut],
        "train_fit_window_count": int(len(starts)),
        "scaler_fit_source": "Train-fit normal only",
        "thermal_baseline_source": str(thermal_pt),
        "thermal_baseline_sha256": sha256_file(thermal_pt),
        "variant_selected_epoch": int(selected["variant_selected_epoch"]),
        "variant_training_seconds": seconds,
        "auxiliary_q_source": "recomputed from Train-fit normal only",
        "reference_lag_train_fit_min": int(bank.reference_lag),
        "q_crossfit_purge_radius_samples": int(ev["purge_radius"][0]),
        "variant_checkpoint": str(ckpt),
        "variant_checkpoint_sha256": sha256_file(ckpt),
        "checkpoint_reload_max_abs_error": reload_err,
        "architecture_integrity": arch,
        "Train_select_used_for_weight_fitting": False,
        "ValA_used_for_weight_fitting": False,
        "ValB_used_for_weight_fitting": False,
        "09_anomaly_labels_used_for_training": False,
        "V8R_accessed": False,
    }
    json_dump(rec, done)
    del model, clone, temp
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return rec


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=None)
    p.add_argument("--outdir", default=None)
    p.add_argument("--configs", nargs="+", default=list(EXPECTED_VARIANTS), choices=list(EXPECTED_VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(FORMAL_SEEDS))
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--force-retrain", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    t_all = time.perf_counter()
    sp = Path(__file__).resolve()
    root = resolve_root(sp, args.project_root)
    d01 = root / "01_full_drc_V1_3"
    d03 = root / "03_ablations_V1_0"
    p01 = d01 / "01_full_drc.py"
    p03 = d03 / "03_ablations_V1_1.py"

    base = import_module("drc01_for_03_09_train", p01)
    old03 = import_module("old03_for_03_09_train", p03)
    verify_registry(old03)
    VariantDRCNet = old03.make_variant_model_class(base)

    t_csv = root / "730T.csv"; v_csv = root / "730V.csv"
    lockp, manifestp, auditp = base.strict_find_protocol_files(root, None)
    lock, manifest, audit, fingerprint = base.strict_verify_protocol(
        root, t_csv, v_csv, lockp, manifestp, auditp
    )
    train_end = int(lock["train_end_exclusive"])
    train_cut = int(audit["future_training_code_contract"]["internal_model_selection"]["selection_raw_region"][0])
    if train_cut != 13938 or train_end != 17423:
        raise RuntimeError("Train-fit/Train-select boundary changed: cut=%d end=%d" % (train_cut, train_end))

    seeds = tuple(int(x) for x in args.seeds)
    configs = tuple(str(x) for x in args.configs)
    if any(s not in FORMAL_SEEDS for s in seeds): raise ValueError("只允许正式 10 seeds")
    outroot = Path(args.outdir).expanduser().resolve() if args.outdir else d03 / "outputs_09_trainfit_final"
    outroot.mkdir(parents=True, exist_ok=True)
    old03_sha = sha256_file(p03)

    src01 = {str(seed): load_new_01_artifacts(d01, seed) for seed in seeds}
    audit_rec = {
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "development_benchmark_sha256_for_later_evaluation": DEV_SHA,
        "source_01": str(p01), "source_01_sha256": sha256_file(p01),
        "source_03": str(p03), "source_03_sha256": old03_sha,
        "train_fit_raw_region": [0, train_cut],
        "train_select_raw_region": [train_cut, train_end],
        "seeds": list(seeds), "configs": list(configs),
        "variant_registry": {k: old03.VARIANT_REGISTRY[k] for k in configs},
        "contract": {
            "variant_definitions_reused_from_original_03": True,
            "final_variant_weights_fit_on_Train_fit_only": True,
            "final_scaler_fit_on_Train_fit_only": True,
            "auxiliary_q_recomputed_on_Train_fit_only": True,
            "Train_select_used_only_for_variant_epoch_selection": True,
            "09_anomaly_labels_used_for_training": False,
            "V8R_accessed": False,
            "FULL_retrained_here": False,
            "A1_retrained_here": False,
            "FULL_A1_source": "01 outputs_09_trainfit_final",
        },
    }
    json_dump(audit_rec, outroot / "03_09_TRAINING_STARTUP_AUDIT.json")
    print("03 09-system ablation training audit: PASS")
    print("Train-fit: [0,%d) | Train-select: [%d,%d)" % (train_cut, train_cut, train_end))
    print("Source variant definitions:", p03)
    if args.audit_only:
        return

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    df = base.load_month(str(t_csv), str(v_csv))
    completed = []
    for vid in configs:
        print("\n" + "="*96)
        print("CONFIG %s | %s" % (vid, old03.VARIANT_REGISTRY[vid]["name"]))
        print("="*96)
        for seed in seeds:
            print("\n[%s] seed=%d" % (vid, seed), flush=True)
            sd = outroot / vid / ("seed_%d" % seed)
            sd.mkdir(parents=True, exist_ok=True)
            cfg = old03.configure_cfg(base, lock, audit, seed, sd, t_csv, v_csv, bool(args.cpu), vid)
            thermal_pt = Path(src01[str(seed)]["thermal"])
            selected = select_variant_epoch(
                base, old03, VariantDRCNet, df, cfg, device, sd,
                thermal_pt, train_cut, train_end, bool(args.force_retrain)
            )
            rec = final_train_trainfit(
                base, old03, VariantDRCNet, df, cfg, device, sd,
                thermal_pt, train_cut, train_end, selected, old03_sha,
                bool(args.force_retrain)
            )
            completed.append({
                "variant_id": vid, "seed": seed,
                "selected_epoch": int(selected["variant_selected_epoch"]),
                "checkpoint": rec["variant_checkpoint"],
                "checkpoint_sha256": rec["variant_checkpoint_sha256"],
            })
            json_dump({
                "status": "PARTIAL",
                "script_version": SCRIPT_VERSION,
                "completed": completed,
            }, outroot / "03_09_TRAINING_PARTIAL.json")

    formal = set(configs) == set(EXPECTED_VARIANTS) and set(seeds) == set(FORMAL_SEEDS)
    manifest_out = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "development_benchmark_sha256_for_later_evaluation": DEV_SHA,
        "train_fit_raw_region": [0, train_cut],
        "train_select_raw_region": [train_cut, train_end],
        "configs": list(configs), "seeds": list(seeds),
        "n_config_seed_pairs": len(completed),
        "formal_11variants_x_10seeds_complete": bool(formal),
        "training_scope": "Train-fit normal only",
        "V8R_accessed": False,
        "completed": completed,
        "elapsed_seconds": float(time.perf_counter()-t_all),
    }
    json_dump(manifest_out, outroot / "TRAINING_MANIFEST.json")
    json_dump({
        "status": "COMPLETE",
        "formal_11variants_x_10seeds_complete": bool(formal),
        "n_config_seed_pairs": len(completed),
        "training_scope": "Train-fit normal only",
        "V8R_accessed": False,
        "manifest": str(outroot / "TRAINING_MANIFEST.json"),
    }, outroot / "COMPLETE.json")
    print("\n03 Train-fit-only ablation training COMPLETE")
    print("Output:", outroot)


if __name__ == "__main__":
    main()
