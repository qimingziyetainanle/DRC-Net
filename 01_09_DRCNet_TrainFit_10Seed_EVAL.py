#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

"""

from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

SCRIPT_VERSION = "01_09_DRCNET_TRAINFIT_10SEED_EVAL_V1_0"
TRAIN_SCRIPT_VERSION = "01_09_DRCNET_TRAINFIT_10SEED_TRAIN_ONLY_V1_0"
BENCHMARK_FP = "0553ed4c091a08f63264d49484f1c54f049724c288e9f3d67821e398691fffe2"
PROTOCOL_FP = "8cf622f765d81badfb985b9cf7aec64e7bf074935a4745d5fddd36e61314ce37"
DEV_SHA = "e03cf3d0887c8188f527c3dfa711db83edfcef045d844b6eff626a888653e29a"
FROZEN_01_SHA = "0041749a922c281613b1721ace544e05320ce2e2e5343e1ef31afb7b5fc7c7ae"
FROZEN_09_HELPER_SHA = "deb078fe183fa38e87d543e34cea519c75c42689dc69291d531965064423085c"
SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
TIERS = ("Easy", "Moderate", "Hard")


def jsonable(x):
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [jsonable(v) for v in x]
    if isinstance(x, Path): return str(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating):
        x = float(x); return x if np.isfinite(x) else None
    if isinstance(x, float): return x if np.isfinite(x) else None
    if torch.is_tensor(x): return x.detach().cpu().tolist()
    return x


def dump_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def canonical_sha(obj):
    b = json.dumps(jsonable(obj), ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def import_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None: raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def resolve_root(sp, explicit):
    root = Path(explicit).expanduser().resolve() if explicit else sp.parent.parent.resolve()
    req = [
        root / "730T.csv", root / "730V.csv",
        root / "01_full_drc_V1_3" / "01_full_drc.py",
        root / "01_full_drc_V1_3" / "outputs_09_trainfit_final" / "COMPLETE.json",
        root / "02_baselines_V1_0" / "02_baselines_V3.py",
        root / "09_baseline_score_diagnostics_V1_0" / "09_05B_baseline_score_development.py",
    ]
    miss = [str(p) for p in req if not p.exists()]
    if miss: raise FileNotFoundError("缺少项目文件：\n- " + "\n- ".join(miss))
    return root


def build_09(core, helper, df, b, gross, L, H):
    split = helper.make_dev_split(b, gross, L, H)
    points = helper.strict_split_points(core, gross, split, L, H)
    anchors = helper.choose_dev_anchors(
        gross, split["DevEval"][0], split["DevEval"][1],
        L, H, 10, helper.DEV_DURATION
    )
    event_meta, events = helper.build_dev_events(core, anchors)
    scales = helper.development_scales(df, int(b["train_fit_end"]))
    tiers = {t: helper.build_dev_tier_df(df, event_meta, scales, t) for t in TIERS}
    manifest = {
        "development_benchmark": "TRAINFIT_REPLICA_TRAINSELECT_CAL_EVAL_V1",
        "train_fit_region": [int(b["train_fit_start"]), int(b["train_fit_end"])],
        "train_select_region": [int(b["train_select_start"]), int(b["train_end"])],
        "split": {k: [int(v[0]), int(v[1])] for k, v in split.items()},
        "strict_windows": {k: int(len(v)) for k, v in points.items()},
        "history": L,
        "response_horizon": H,
        "duration": helper.DEV_DURATION,
        "events": event_meta,
        "scales": scales,
        "tier_coefficients": helper.DEV_TIER_COEFF,
        "relation_scaling": "tier coefficient / Easy coefficient",
        "profiles": {
            "occurrence_1": {
                "thermal": helper.dev_profiles(1)[0].tolist(),
                "electrical": helper.dev_profiles(1)[1].tolist(),
            },
            "occurrence_2": {
                "thermal": helper.dev_profiles(2)[0].tolist(),
                "electrical": helper.dev_profiles(2)[1].tolist(),
            },
        },
        "design_note": (
            "Independent Train-select anchors/profile; same five anomaly-family semantics; "
            "no formal V8 rows/anchors/labels/metrics read."
        ),
    }
    got = canonical_sha(manifest)
    if got != DEV_SHA:
        raise RuntimeError("09 benchmark SHA 不一致：expected=%s got=%s" % (DEV_SHA, got))
    return manifest, points, events, tiers


def prepared_with_trainfit_stats(base, clean_p, df2, cfg, train_cut, val_b_end):
    """对注入后的 09 数据只 transform，绝不重新拟合 scaler。"""
    T = df2["T"].to_numpy(np.float32)
    ddf = base.build_driver_feature_frame(df2, cfg)
    if list(ddf.columns) != list(clean_p.driver_feature_names):
        raise RuntimeError("driver features changed")
    X = ddf.to_numpy(np.float32)
    dT = np.zeros_like(T, np.float32)
    dT[1:] = T[1:] - T[:-1]
    gv = np.isfinite(T) & np.all(
        np.isfinite(df2[base.RAW_DRIVER_COLS].to_numpy(np.float32)), axis=1
    )
    if cfg.temp_gross_min is not None: gv &= (T > cfg.temp_gross_min)
    if cfg.temp_gross_max is not None: gv &= (T < cfg.temp_gross_max)
    return base.PreparedData(
        raw=df2,
        time=df2["时间"].to_numpy(),
        T_scaled=clean_p.t_stats.transform(T[:, None]).astype(np.float32).squeeze(1),
        dT_scaled=clean_p.dt_stats.transform(dT[:, None]).astype(np.float32).squeeze(1),
        drivers_scaled=clean_p.driver_stats.transform(X).astype(np.float32),
        gross_valid=gv,
        train_end=int(train_cut),
        val_end=int(val_b_end),
        t_stats=clean_p.t_stats,
        dt_stats=clean_p.dt_stats,
        driver_stats=clean_p.driver_stats,
        driver_feature_names=list(ddf.columns),
    )


def infer_region(base, model, p, starts, cfg, device):
    dl = base.make_loader(p, np.asarray(starts, np.int64), cfg, shuffle=False)
    return base.strict_infer_drc_causal(model, dl, device)


def aggregate(per):
    metrics = [
        "WindowPrecision", "WindowRecall", "WindowF1", "WindowFAR", "WindowMDR",
        "PRAUC", "ROCAUC", "EventPrecision", "EventRecall", "EventF1",
        "MeanDetectionDelay_min", "MedianDetectionDelay_min",
        "FalseAlarmEvents", "FalseAlarmEventsPerDay",
    ]
    out = []
    for tier in TIERS:
        g = per[per.tier == tier]
        r = {"Method": "DRC-Net", "Tier": tier, "n_seeds": int(g.seed.nunique())}
        for k in metrics:
            if k not in g.columns: continue
            v = pd.to_numeric(g[k], errors="coerce").to_numpy(float)
            v = v[np.isfinite(v)]
            if len(v):
                r[k + "_mean"] = float(v.mean())
                r[k + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        if "threshold" in g.columns:
            v = pd.to_numeric(g["threshold"], errors="coerce").dropna().to_numpy(float)
            if len(v):
                r["threshold_mean"] = float(v.mean())
                r["threshold_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = ap.parse_args()
    t0 = time.perf_counter()

    sp = Path(__file__).resolve()
    root = resolve_root(sp, args.project_root)
    d01 = root / "01_full_drc_V1_3"
    d02 = root / "02_baselines_V1_0"
    d09 = root / "09_baseline_score_diagnostics_V1_0"
    outdir = (
        Path(args.outdir).expanduser().resolve()
        if args.outdir else d01 / "outputs_09_trainfit_eval"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    p01 = d01 / "01_full_drc.py"
    p02v3 = d02 / "02_baselines_V3.py"
    p09 = d09 / "09_05B_baseline_score_development.py"

    if sha256_file(p01) != FROZEN_01_SHA:
        raise RuntimeError("01_full_drc.py 不是冻结版本")
    if sha256_file(p09) != FROZEN_09_HELPER_SHA:
        raise RuntimeError("09_05B helper 不是昨天冻结版本")

    base = import_module("drc01_eval09", p01)
    v3 = import_module("v3_eval09", p02v3)
    core = v3._import_core(p02v3)
    helper = import_module("helper_eval09", p09)

    lockp, _, auditp, _ = core.find_protocol_files(root)
    lock = core.json_load(lockp)
    audit00 = core.json_load(auditp)
    b = core.build_boundaries(lock, audit00)
    if str(lock.get("benchmark_fingerprint", BENCHMARK_FP)) != BENCHMARK_FP:
        raise RuntimeError("benchmark fingerprint changed")

    df = core.load_month(str(root / "730T.csv"), str(root / "730V.csv"))
    gross = core.gross_valid_mask(df)
    L = int(lock["history_guard_samples"])
    H = int(lock["response_horizon_samples"])
    if (L, H) != (90, 10):
        raise RuntimeError("Expected L=90/H=10")

    manifest, dev_points, events, tiers = build_09(core, helper, df, b, gross, L, H)
    dev_eval = np.asarray(dev_points["DevEval"], np.int64)
    val_a = core.strict_model_points(
        gross, int(b["val_a_start"]), int(b["val_a_end"]), L, H
    )
    val_b = core.strict_model_points(
        gross, int(b["val_b_start"]), int(b["val_b_end"]), L, H
    )

    train_cut = int(b["train_fit_end"])
    val_b_end = int(b["val_b_end"])
    seeds = tuple(int(x) for x in args.seeds)
    if any(s not in SEEDS for s in seeds):
        raise ValueError("seed 不在正式 10 seeds 内")

    train_root = d01 / "outputs_09_trainfit_final"
    train_complete = load_json(train_root / "COMPLETE.json")
    if train_complete.get("status") != "COMPLETE":
        raise RuntimeError("01 Train-fit 训练总 COMPLETE 未通过")
    if train_complete.get("09_benchmark_accessed") is not False:
        raise RuntimeError("训练阶段不应访问 09 benchmark")
    if train_complete.get("V8R_accessed") is not False:
        raise RuntimeError("训练阶段不应访问 V8-R")

    ckpts = []
    for s in seeds:
        sd = train_root / ("seed_%d" % s)
        done = sd / "TRAINING_COMPLETE.json"
        pt = sd / "drc_trainfit_final.pt"
        if not done.exists() or not pt.exists():
            raise FileNotFoundError("seed=%d 缺少 Train-fit checkpoint" % s)
        rec = load_json(done)
        if rec.get("status") != "COMPLETE":
            raise RuntimeError("seed=%d training incomplete" % s)
        if rec.get("script_version") != TRAIN_SCRIPT_VERSION:
            raise RuntimeError("seed=%d training script version mismatch" % s)
        if rec.get("Train_select_used_for_weight_fitting") is not False:
            raise RuntimeError("seed=%d used Train-select for weight fitting" % s)
        if rec.get("09_anomaly_labels_used_for_training") is not False:
            raise RuntimeError("seed=%d used 09 anomaly labels for training" % s)
        if rec.get("V8R_accessed") is not False:
            raise RuntimeError("seed=%d training accessed V8-R" % s)
        if rec.get("drc_checkpoint_sha256") != sha256_file(pt):
            raise RuntimeError("seed=%d checkpoint SHA mismatch" % s)
        if [int(x) for x in rec.get("train_fit_raw_region", [])] != [0, train_cut]:
            raise RuntimeError("seed=%d train-fit range mismatch" % s)
        ckpts.append({"seed": s, "checkpoint": str(pt), "sha256": sha256_file(pt)})

    startup = {
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "benchmark_fingerprint": BENCHMARK_FP,
        "protocol_fingerprint": PROTOCOL_FP,
        "development_benchmark_sha256": DEV_SHA,
        "development_benchmark": manifest,
        "train_fit_raw_region": [0, train_cut],
        "seeds": list(seeds),
        "checkpoints": ckpts,
        "training_performed": False,
        "checkpoint_modified": False,
        "benchmark_modified": False,
        "V8R_accessed": False,
        "note": (
            "Evaluation-only: Train-fit-only DRC-Net checkpoints from 01 evaluated "
            "on the exact frozen 09 benchmark."
        ),
    }
    audit_path = outdir / "01_09_DRCNET_EVAL_STARTUP_AUDIT.json"
    dump_json(startup, audit_path)

    if args.audit_only:
        print("AUDIT-ONLY PASS | exact 09 benchmark SHA:", DEV_SHA)
        print("Train-fit checkpoints:", len(ckpts))
        return

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print("Device:", device)
    print("09 benchmark SHA:", DEV_SHA)
    print("Train-fit raw: [0, %d)" % train_cut)

    mcfg = core.Config()
    mcfg.history = L
    mcfg.response_horizon = H
    mcfg.anomaly_threshold_quantile = 0.99
    rows = []

    for seed in seeds:
        print("\n[01 DRC-Net 09 eval] seed=%d" % seed, flush=True)
        sd = train_root / ("seed_%d" % seed)
        cfg = base.strict_build_cfg_from_protocol(
            lock, audit00, seed, sd,
            root / "730T.csv", root / "730V.csv", bool(args.cpu)
        )
        if int(base.strict_history(cfg)) != L or int(cfg.response_horizon) != H:
            raise RuntimeError("DRC history/horizon 与 09 不一致")
        mcfg.controlled_min_overlap_fraction = float(cfg.controlled_min_overlap_fraction)

        clean_p = base.strict_prepare_data(
            df, cfg,
            scaler_fit_end=train_cut,
            logical_train_end=train_cut,
            logical_val_end=val_b_end,
        )
        model = base.load_drc_model(cfg, sd / "drc_trainfit_final.pt", device)

        va = infer_region(base, model, clean_p, val_a, cfg, device)
        vb = infer_region(base, model, clean_p, val_b, cfg, device)
        cal = base.strict_fit_score_calibration(va, vb, clean_p, cfg)
        labels = core.window_labels_from_events(
            dev_eval, events, H, float(mcfg.controlled_min_overlap_fraction)
        )

        for tier in TIERS:
            p2 = prepared_with_trainfit_stats(
                base, clean_p, tiers[tier], cfg, train_cut, val_b_end
            )
            rr = infer_region(base, model, p2, dev_eval, cfg, device)
            raw = base.response_rmse_raw(rr["target"], rr["pred"], p2)
            score = cal.calibrator.transform(raw)
            met = core.controlled_metrics(
                labels, score, raw, float(cal.threshold),
                dev_eval, events, mcfg
            )
            row = {
                "status": "PASS",
                "Method": "DRC-Net",
                "seed": seed,
                "tier": tier,
                "threshold": float(cal.threshold),
                "checkpoint": str(sd / "drc_trainfit_final.pt"),
                "checkpoint_sha256": sha256_file(sd / "drc_trainfit_final.pt"),
                "development_benchmark_sha256": DEV_SHA,
            }
            row.update(met)
            rows.append(row)
            print(
                "  %-8s WindowF1=%.6f EventF1=%.6f PRAUC=%.6f ROC=%.6f FAR=%.6f" % (
                    tier,
                    float(met.get("WindowF1", np.nan)),
                    float(met.get("EventF1", np.nan)),
                    float(met.get("PRAUC", np.nan)),
                    float(met.get("ROCAUC", np.nan)),
                    float(met.get("WindowFAR", np.nan)),
                ),
                flush=True,
            )

        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    per = pd.DataFrame(rows)
    if len(per) != len(seeds) * 3:
        raise RuntimeError("结果行数不完整")
    if per[["seed", "tier"]].duplicated().any():
        raise RuntimeError("存在重复 seed-tier 结果")
    if not bool((per["status"] == "PASS").all()):
        raise RuntimeError("存在非 PASS 结果")

    per_path = outdir / "01_09_DRCNET_PER_SEED_TIER.csv"
    per.to_csv(per_path, index=False, encoding="utf-8-sig")
    agg = aggregate(per)
    agg_path = outdir / "01_09_DRCNET_AGGREGATE.csv"
    agg.to_csv(agg_path, index=False, encoding="utf-8-sig")

    summary = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "benchmark_fingerprint": BENCHMARK_FP,
        "protocol_fingerprint": PROTOCOL_FP,
        "development_benchmark_sha256": DEV_SHA,
        "method": "DRC-Net",
        "training_scope": "Train-fit normal only",
        "train_fit_raw_region": [0, train_cut],
        "seeds": list(seeds),
        "training_performed": False,
        "checkpoint_modified": False,
        "benchmark_modified": False,
        "V8R_accessed": False,
        "aggregate": agg.to_dict(orient="records"),
        "outputs": {
            "startup_audit": str(audit_path),
            "per_seed_tier": str(per_path),
            "aggregate": str(agg_path),
        },
        "elapsed_seconds": float(time.perf_counter() - t0),
        "interpretation": (
            "Train-fit-only DRC-Net evaluated on the exact frozen 09 benchmark, "
            "using unchanged normal-only calibration and the same controlled metric implementation as 09 baselines."
        ),
    }
    summary_path = outdir / "01_09_DRCNET_SUMMARY.json"
    dump_json(summary, summary_path)
    dump_json({
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "development_benchmark_sha256": DEV_SHA,
        "n_rows": int(len(per)),
        "n_seeds": int(len(seeds)),
        "training_performed": False,
        "checkpoint_modified": False,
        "benchmark_modified": False,
        "V8R_accessed": False,
        "summary": str(summary_path),
    }, outdir / "COMPLETE.json")

    print("\n" + "=" * 100)
    print("01 DRC-Net Train-fit-only on frozen 09 benchmark: COMPLETE")
    print(agg.to_string(index=False))
    print("Output:", outdir)
    print("=" * 100)


if __name__ == "__main__":
    main()
