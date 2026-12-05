#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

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
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


SCRIPT_VERSION = "01_09_DRCNET_TRAINFIT_10SEED_TRAIN_ONLY_V1_0"
FROZEN_01_SHA256 = "0041749a922c281613b1721ace544e05320ce2e2e5343e1ef31afb7b5fc7c7ae"
SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def json_safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        y = float(x)
        return y if np.isfinite(y) else None
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    return x


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(json_safe(obj), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(str(tmp), str(path))


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("Cannot import %s" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def resolve_project_root(script_path: Path, explicit: Optional[str]) -> Path:
    root = (
        Path(explicit).expanduser().resolve()
        if explicit
        else script_path.parent.parent.resolve()
    )
    req = [
        root / "730T.csv",
        root / "730V.csv",
        root / "01_full_drc_V1_3" / "01_full_drc.py",
    ]
    miss = [str(p) for p in req if not p.exists()]
    if miss:
        raise FileNotFoundError("项目结构不完整，缺少：\n- " + "\n- ".join(miss))
    return root


def load_frozen_epoch_selection(
    d01: Path,
    seed: int,
    train_cut: int,
    train_end: int,
) -> Tuple[Dict[str, Any], Path]:
    p = (
        d01
        / "outputs"
        / ("seed_%d" % int(seed))
        / "selection"
        / "INTERNAL_SELECTION.json"
    )
    if not p.exists():
        raise FileNotFoundError("缺少原 01 INTERNAL_SELECTION.json: %s" % p)
    s = load_json(p)

    if [int(x) for x in s.get("train_fit_raw_region", [])] != [0, int(train_cut)]:
        raise RuntimeError("seed=%d 原 01 Train-fit 区域不一致" % seed)
    if [int(x) for x in s.get("train_select_raw_region", [])] != [int(train_cut), int(train_end)]:
        raise RuntimeError("seed=%d 原 01 Train-select 区域不一致" % seed)
    if s.get("uses_outer_validation_15pct") not in (False, None):
        raise RuntimeError("seed=%d epoch selection 使用了 outer validation" % seed)
    if s.get("uses_test") not in (False, None):
        raise RuntimeError("seed=%d epoch selection 使用了 test" % seed)

    te = int(s.get("thermal_selected_epoch", 0))
    de = int(s.get("drc_selected_epoch", 0))
    if te <= 0 or de <= 0:
        raise RuntimeError("seed=%d selected epoch 非法" % seed)
    return s, p


def train_one_seed(
    base,
    df,
    cfg,
    device: torch.device,
    seed_dir: Path,
    train_cut: int,
    train_end: int,
    selected: Dict[str, Any],
    source_01_sha: str,
    protocol_semantic_fingerprint: Dict[str, Any],
    force_retrain: bool,
) -> Dict[str, Any]:
    seed_dir.mkdir(parents=True, exist_ok=True)
    temp_pt = seed_dir / "thermal_trainfit_final.pt"
    drc_pt = seed_dir / "drc_trainfit_final.pt"
    complete = seed_dir / "TRAINING_COMPLETE.json"

    expected = {
        "script_version": SCRIPT_VERSION,
        "seed": int(cfg.seed),
        "source_01_sha256": source_01_sha,
        "train_fit_raw_region": [0, int(train_cut)],
        "thermal_selected_epoch": int(selected["thermal_selected_epoch"]),
        "drc_selected_epoch": int(selected["drc_selected_epoch"]),
    }

    if (
        not force_retrain
        and temp_pt.exists()
        and drc_pt.exists()
        and complete.exists()
    ):
        old = load_json(complete)
        ok = (
            old.get("status") == "COMPLETE"
            and old.get("script_version") == SCRIPT_VERSION
            and int(old.get("seed", -1)) == int(cfg.seed)
            and old.get("source_01_sha256") == source_01_sha
            and [int(x) for x in old.get("train_fit_raw_region", [])] == [0, int(train_cut)]
            and int(old.get("thermal_selected_epoch", -1)) == int(selected["thermal_selected_epoch"])
            and int(old.get("drc_selected_epoch", -1)) == int(selected["drc_selected_epoch"])
            and old.get("thermal_checkpoint_sha256") == sha256_file(temp_pt)
            and old.get("drc_checkpoint_sha256") == sha256_file(drc_pt)
        )
        if ok:
            print("  reuse completed seed=%d" % int(cfg.seed), flush=True)
            return old

    base.seed_everything(int(cfg.seed))

    # scaler / model fitting: Train-fit normal only.
    prepared = base.strict_prepare_data(
        df=df,
        cfg=cfg,
        scaler_fit_end=int(train_cut),
        logical_train_end=int(train_cut),
        logical_val_end=int(train_end),
    )
    starts = base.strict_region_starts(
        prepared,
        cfg,
        0,
        int(train_cut),
    )
    base.strict_assert_region_dependencies(
        starts,
        0,
        int(train_cut),
        cfg,
        "09-comparison Train-fit",
    )
    loader = base.make_loader(
        prepared,
        starts,
        cfg,
        shuffle=False,
    )

    # A. thermal baseline
    temp = base.TemperatureOnlyNet(cfg).to(device)
    t0 = time.time()
    temp_hist = base.strict_train_temp_fixed_epochs(
        model=temp,
        train_loader=loader,
        device=device,
        cfg=cfg,
        epochs=int(selected["thermal_selected_epoch"]),
    )
    temp_seconds = float(time.time() - t0)

    torch.save(
        {
            "role": "09_comparison_trainfit_thermal",
            "script_version": SCRIPT_VERSION,
            "seed": int(cfg.seed),
            "selected_epochs": int(selected["thermal_selected_epoch"]),
            "train_fit_raw_region": [0, int(train_cut)],
            "source_01_sha256": source_01_sha,
            "protocol_semantic_fingerprint": protocol_semantic_fingerprint,
            "model_state": {
                k: v.detach().cpu()
                for k, v in temp.state_dict().items()
            },
        },
        str(temp_pt),
    )

    # B. Train-fit-only auxiliary q / lag evidence
    train_temp = base.infer_temp_only(temp, loader, device)
    evidence_bank = base.fit_lag_evidence_bank(
        prepared=prepared,
        cfg=cfg,
        train_starts=starts,
        train_temp_result=train_temp,
    )
    train_ev = base.crossfit_train_direct_q(
        prepared=prepared,
        cfg=cfg,
        train_starts=starts,
        train_temp_result=train_temp,
        n_folds=5,
    )
    q_lookup = base.build_q_lookup(
        len(prepared.raw),
        starts,
        train_ev["q_direct"],
    )

    # C. DRC-Net
    drc = base.DRCNet(cfg).to(device)
    drc.load_temperature_baseline(temp, freeze=True)
    t0 = time.time()
    drc_hist = base.strict_train_drc_fixed_epochs(
        model=drc,
        train_loader=loader,
        device=device,
        cfg=cfg,
        epochs=int(selected["drc_selected_epoch"]),
        train_q_lookup=q_lookup,
    )
    drc_seconds = float(time.time() - t0)

    torch.save(
        {
            "role": "09_comparison_trainfit_drc",
            "script_version": SCRIPT_VERSION,
            "seed": int(cfg.seed),
            "selected_epochs": int(selected["drc_selected_epoch"]),
            "train_fit_raw_region": [0, int(train_cut)],
            "source_01_sha256": source_01_sha,
            "protocol_semantic_fingerprint": protocol_semantic_fingerprint,
            "model_state": {
                k: v.detach().cpu()
                for k, v in drc.state_dict().items()
            },
        },
        str(drc_pt),
    )

    temp_hist.to_csv(
        seed_dir / "thermal_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    drc_hist.to_csv(
        seed_dir / "drc_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Immediate reload verification.
    temp2 = base.load_temperature_model(cfg, temp_pt, device)
    drc2 = base.load_drc_model(cfg, drc_pt, device)
    thermal, driver_buf, _, _ = next(iter(loader))
    thermal = thermal[: min(16, len(thermal))].to(device)
    driver_buf = driver_buf[: len(thermal)].to(device)
    temp.eval(); drc.eval(); temp2.eval(); drc2.eval()
    with torch.no_grad():
        temp_err = float(
            torch.max(
                torch.abs(temp(thermal) - temp2(thermal))
            ).detach().cpu()
        )
        drc_err = float(
            torch.max(
                torch.abs(
                    drc(thermal, driver_buf, target=None)["pred"]
                    - drc2(thermal, driver_buf, target=None)["pred"]
                )
            ).detach().cpu()
        )
    if temp_err > 1e-6 or drc_err > 1e-6:
        raise RuntimeError(
            "seed=%d checkpoint reload failed: temp=%.3e drc=%.3e"
            % (int(cfg.seed), temp_err, drc_err)
        )

    rec = dict(expected)
    rec.update(
        {
            "status": "COMPLETE",
            "training_scope": "Train-fit normal only",
            "scaler_fit_scope": "Train-fit normal only",
            "train_fit_window_count": int(len(starts)),
            "thermal_training_seconds": temp_seconds,
            "drc_training_seconds": drc_seconds,
            "reference_lag_train_fit_min": int(evidence_bank.reference_lag),
            "q_crossfit_purge_radius_samples": int(train_ev["purge_radius"][0]),
            "thermal_checkpoint": str(temp_pt),
            "thermal_checkpoint_sha256": sha256_file(temp_pt),
            "drc_checkpoint": str(drc_pt),
            "drc_checkpoint_sha256": sha256_file(drc_pt),
            "reload_temp_max_abs_error": temp_err,
            "reload_drc_max_abs_error": drc_err,
            "Train_select_used_for_weight_fitting": False,
            "09_anomaly_labels_used_for_training": False,
            "ValA_used_for_weight_fitting": False,
            "ValB_used_for_weight_fitting": False,
            "V8R_accessed": False,
        }
    )
    dump_json(rec, complete)

    del temp, drc, temp2, drc2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=None)
    p.add_argument("--outdir", default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    return p.parse_args()


def main():
    args = parse_args()
    t_all = time.perf_counter()
    sp = Path(__file__).resolve()
    root = resolve_project_root(sp, args.project_root)
    d01 = root / "01_full_drc_V1_3"
    p01 = d01 / "01_full_drc.py"

    source_01_sha = sha256_file(p01)
    if source_01_sha != FROZEN_01_SHA256:
        raise RuntimeError(
            "01_full_drc.py 不是冻结版本。\nexpected=%s\ngot=%s"
            % (FROZEN_01_SHA256, source_01_sha)
        )

    base = import_module("drc01_trainfit09_trainonly", p01)
    t_csv = root / "730T.csv"
    v_csv = root / "730V.csv"

    lock_path, manifest_path, audit_path = base.strict_find_protocol_files(root)
    lock, _, audit, protocol_fp = base.strict_verify_protocol(
        project_root=root,
        t_csv=t_csv,
        v_csv=v_csv,
        lock_path=lock_path,
        manifest_path=manifest_path,
        audit_path=audit_path,
    )

    train_end = int(lock["train_end_exclusive"])
    train_cut = int(
        audit["future_training_code_contract"]
        ["internal_model_selection"]
        ["selection_raw_region"][0]
    )

    if not (0 < train_cut < train_end):
        raise RuntimeError("Train-fit boundary invalid")

    seeds = tuple(int(s) for s in args.seeds)
    if any(s not in SEEDS for s in seeds):
        raise ValueError("只允许正式 seeds: %s" % (SEEDS,))

    outdir = (
        Path(args.outdir).expanduser().resolve()
        if args.outdir
        else d01 / "outputs_09_trainfit_final"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    selections = {}
    selection_rows = []
    for seed in seeds:
        sel, selp = load_frozen_epoch_selection(
            d01=d01,
            seed=seed,
            train_cut=train_cut,
            train_end=train_end,
        )
        selections[seed] = sel
        selection_rows.append(
            {
                "seed": seed,
                "selection_json": str(selp),
                "selection_json_sha256": sha256_file(selp),
                "thermal_selected_epoch": int(sel["thermal_selected_epoch"]),
                "drc_selected_epoch": int(sel["drc_selected_epoch"]),
            }
        )

    manifest = {
        "status": "FROZEN_BEFORE_09_COMPARISON_TRAINING",
        "script_version": SCRIPT_VERSION,
        "source_01": str(p01),
        "source_01_sha256": source_01_sha,
        "protocol_semantic_fingerprint": protocol_fp,
        "train_fit_raw_region": [0, train_cut],
        "outer_train_raw_region": [0, train_end],
        "seeds": list(seeds),
        "epoch_source": selection_rows,
        "scientific_contract": {
            "weights_fit_on_Train_fit_only": True,
            "scaler_fit_on_Train_fit_only": True,
            "auxiliary_q_fit_on_Train_fit_only": True,
            "Train_select_used_for_weight_fitting": False,
            "09_benchmark_accessed": False,
            "09_anomaly_labels_accessed": False,
            "V8R_accessed": False,
            "architecture_modified": False,
            "loss_modified": False,
            "default_hyperparameters_modified": False,
        },
    }
    dump_json(manifest, outdir / "TRAINING_MANIFEST.json")

    if args.audit_only:
        print("AUDIT-ONLY PASS")
        print("01 SHA256:", source_01_sha)
        print("Train-fit raw: [0, %d)" % train_cut)
        print("Seeds:", seeds)
        return

    df = base.load_month(str(t_csv), str(v_csv))
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    print("Device:", device)
    print("Train-fit raw: [0, %d)" % train_cut)

    records = []
    for seed in seeds:
        print("\n[01 Train-fit DRC] seed=%d" % seed, flush=True)
        seed_dir = outdir / ("seed_%d" % seed)
        cfg = base.strict_build_cfg_from_protocol(
            lock=lock,
            audit=audit,
            seed=seed,
            outdir=seed_dir,
            t_csv=t_csv,
            v_csv=v_csv,
            cpu=bool(args.cpu),
        )
        rec = train_one_seed(
            base=base,
            df=df,
            cfg=cfg,
            device=device,
            seed_dir=seed_dir,
            train_cut=train_cut,
            train_end=train_end,
            selected=selections[seed],
            source_01_sha=source_01_sha,
            protocol_semantic_fingerprint=protocol_fp,
            force_retrain=bool(args.force_retrain),
        )
        records.append(rec)

    if len(records) != len(seeds):
        raise RuntimeError("训练记录数量不完整")
    if not all(r.get("status") == "COMPLETE" for r in records):
        raise RuntimeError("存在未完成 seed")

    complete = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "train_fit_raw_region": [0, train_cut],
        "all_seeds_complete": True,
        "09_benchmark_accessed": False,
        "V8R_accessed": False,
        "records": records,
        "elapsed_seconds": float(time.perf_counter() - t_all),
    }
    dump_json(complete, outdir / "COMPLETE.json")

    print("\n" + "=" * 96)
    print("01 DRC-Net Train-fit-only 10-seed training: COMPLETE")
    print("Output:", outdir)
    print("=" * 96)


if __name__ == "__main__":
    main()
