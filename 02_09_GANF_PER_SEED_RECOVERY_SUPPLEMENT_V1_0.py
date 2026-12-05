#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_09_GANF_PER_SEED_RECOVERY_SUPPLEMENT_V1_0.py

Purpose
-------
Recover the exact 10-seed x 3-tier GANF rows belonging to the already-frozen
09_06 reference-structure result, WITHOUT retraining, retuning, or changing the
frozen 02 package.

Why this supplement exists
--------------------------
The current 02 frozen package intentionally rejected ambiguous GANF per-seed
CSV rows, so GANF aggregate means were retained from 09_06_REPORT.json but the
per-seed standard deviations were unavailable. The 06 Word formatter therefore
showed N/A for GANF because it required mean±std.

This script does not use V8 and does not use the later V4-on-09 replay. It only
searches the original frozen 09_06 reference-structure output and accepts a
per-seed subset if it uniquely reconstructs the frozen GANF three-tier F1:
  Easy      0.31333483859405664
  Moderate  0.1179683744510358
  Hard      0.026426599705444385
and is consistent with the authoritative 09_06 Easy aggregate metrics when
those metrics are present in the recovered rows.

Place in:
  730final/02_baselines_V1_0/

Output (supplement only; existing 02 files are NOT modified):
  outputs_09_frozen_final/02_09_GANF_PER_SEED_SUPPLEMENT.csv
  outputs_09_frozen_final/02_09_GANF_SUPPLEMENT_REPORT.json

Python 3.8+
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_VERSION = "02_09_GANF_PER_SEED_RECOVERY_SUPPLEMENT_V1_0"
DEV_SHA = "e03cf3d0887c8188f527c3dfa711db83edfcef045d844b6eff626a888653e29a"
SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
TIERS = ("Easy", "Moderate", "Hard")
SCORE_ID = "GANF_REF_NLL_LAST_SENSOR_MEAN"
TARGET_F1 = {
    "Easy": 0.31333483859405664,
    "Moderate": 0.1179683744510358,
    "Hard": 0.026426599705444385,
}
TARGET_EASY = {
    "WindowFAR": 0.0031982942430703624,
    "PRAUC": 0.7188489259187232,
    "ROCAUC": 0.778017604286261,
}

METRIC_ALIASES = {
    "WindowPrecision": ("WindowPrecision", "window_precision", "precision"),
    "WindowRecall": ("WindowRecall", "window_recall", "recall"),
    "WindowF1": ("WindowF1", "window_f1", "f1"),
    "WindowFAR": ("WindowFAR", "window_far", "far"),
    "WindowMDR": ("WindowMDR", "window_mdr", "mdr"),
    "PRAUC": ("PRAUC", "PR_AUC", "pr_auc"),
    "ROCAUC": ("ROCAUC", "ROC_AUC", "roc_auc"),
    "EventPrecision": ("EventPrecision", "event_precision"),
    "EventRecall": ("EventRecall", "event_recall"),
    "EventF1": ("EventF1", "event_f1"),
    "MeanDetectionDelay_min": ("MeanDetectionDelay_min", "mean_detection_delay_min", "delay"),
    "MedianDetectionDelay_min": ("MedianDetectionDelay_min", "median_detection_delay_min"),
    "FalseAlarmEvents": ("FalseAlarmEvents", "false_alarm_events"),
    "FalseAlarmEventsPerDay": ("FalseAlarmEventsPerDay", "false_alarm_events_per_day"),
}


def norm(x: Any) -> str:
    return "".join(ch.lower() for ch in str(x) if ch.isalnum())


def finite(x: Any) -> Optional[float]:
    try:
        y = float(x)
    except Exception:
        return None
    return y if np.isfinite(y) else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump_json(obj: Any, path: Path) -> None:
    def cv(x: Any) -> Any:
        if isinstance(x, dict): return {str(k): cv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [cv(v) for v in x]
        if isinstance(x, Path): return str(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.floating):
            y = float(x); return y if np.isfinite(y) else None
        if isinstance(x, float): return x if np.isfinite(x) else None
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(cv(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def find_col(df: pd.DataFrame, aliases: Sequence[str], required: bool = False) -> Optional[str]:
    lookup = {norm(c): c for c in df.columns}
    for a in aliases:
        if norm(a) in lookup:
            return lookup[norm(a)]
    if required:
        raise RuntimeError("Missing column aliases=%r columns=%r" % (tuple(aliases), list(df.columns)))
    return None


def resolve_root(sp: Path, explicit: Optional[str]) -> Path:
    root = Path(explicit).expanduser().resolve() if explicit else sp.parent.parent.resolve()
    if not (root / "09_baseline_score_diagnostics_V1_0").exists():
        raise FileNotFoundError("Missing 09_baseline_score_diagnostics_V1_0 under %s" % root)
    if not (root / "02_baselines_V1_0").exists():
        raise FileNotFoundError("Missing 02_baselines_V1_0 under %s" % root)
    return root


def find_09_06_dirs(d09: Path) -> List[Path]:
    hits = []
    for p in d09.iterdir():
        if p.is_dir() and "09_06" in p.name.lower():
            hits.append(p)
    # also allow nested historical folders, but only those containing 09_06 in path
    for p in d09.rglob("*"):
        if p.is_dir() and "09_06" in p.name.lower() and p not in hits:
            hits.append(p)
    return sorted(hits)


def find_report(dirs: Sequence[Path]) -> Tuple[Path, Mapping[str, Any], Mapping[str, Any]]:
    candidates = []
    for d in dirs:
        for p in d.rglob("*.json"):
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if str(obj.get("development_benchmark_sha256", "")) != DEV_SHA:
                continue
            for rec in obj.get("method_results", []) if isinstance(obj.get("method_results"), list) else []:
                if str(rec.get("method", "")) == "GANF" and rec.get("selection_status") == "PASS_REFERENCE_STRUCTURE_DEV":
                    f1 = finite(rec.get("Easy_WindowF1_mean"))
                    if f1 is not None and abs(f1 - TARGET_F1["Easy"]) <= 1e-12:
                        candidates.append((p, obj, rec))
    if not candidates:
        raise RuntimeError("Cannot find authoritative frozen 09_06 GANF report")
    candidates.sort(key=lambda x: len(str(x[0])))
    return candidates[0]


def canonical_rows_from_csv(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()

    method_col = find_col(df, ("Method", "method", "model", "baseline"), required=False)
    if method_col is not None:
        df = df[df[method_col].astype(str).map(norm) == norm("GANF")].copy()
        if df.empty:
            return pd.DataFrame()

    seed_col = find_col(df, ("seed", "Seed", "random_seed"), required=False)
    tier_col = find_col(df, ("tier", "Tier", "severity", "level", "difficulty"), required=False)
    f1_col = find_col(df, METRIC_ALIASES["WindowF1"], required=False)
    if seed_col is None or tier_col is None or f1_col is None:
        return pd.DataFrame()

    metric_cols = {}
    for m, aliases in METRIC_ALIASES.items():
        c = find_col(df, aliases, required=False)
        if c is not None:
            metric_cols[m] = c

    rows = []
    for idx, r in df.iterrows():
        try:
            seed = int(r[seed_col])
        except Exception:
            continue
        if seed not in SEEDS:
            continue
        tier = next((t for t in TIERS if norm(r[tier_col]) == norm(t)), None)
        if tier is None:
            continue
        f1 = finite(r[f1_col])
        if f1 is None:
            continue
        rec: Dict[str, Any] = {
            "seed": seed,
            "tier": tier,
            "__source_file__": str(path),
            "__source_row__": int(idx),
        }
        for m, c in metric_cols.items():
            v = finite(r[c])
            if v is not None:
                rec[m] = v
        # retain potential discriminator fields verbatim
        for c in df.columns:
            if c in (seed_col, tier_col) or c in metric_cols.values() or c == method_col:
                continue
            v = r[c]
            if pd.isna(v):
                continue
            rec["__raw__" + str(c)] = str(v)
        rows.append(rec)
    return pd.DataFrame(rows)


def metric_signature(df: pd.DataFrame) -> Tuple[Any, ...]:
    cols = [m for m in METRIC_ALIASES if m in df.columns]
    z = df.sort_values(["seed", "tier"])
    sig: List[Any] = []
    for _, r in z.iterrows():
        sig.extend([int(r["seed"]), str(r["tier"])])
        for c in cols:
            v = finite(r.get(c))
            sig.append(None if v is None else round(v, 14))
    return tuple(sig)


def dedupe_if_identical(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    out = []
    metric_cols = [m for m in METRIC_ALIASES if m in df.columns]
    for (seed, tier), g in df.groupby(["seed", "tier"], sort=False):
        if len(g) == 1:
            out.append(g.iloc[0])
            continue
        # duplicates are acceptable only if all available metric values agree
        base = g.iloc[0]
        ok = True
        for _, r in g.iloc[1:].iterrows():
            for c in metric_cols:
                a = finite(base.get(c)); b = finite(r.get(c))
                if a is None and b is None:
                    continue
                if a is None or b is None or abs(a - b) > 1e-12:
                    ok = False; break
            if not ok:
                break
        if not ok:
            return None
        out.append(base)
    if not out:
        return None
    return pd.DataFrame(out)


def matches_target(df: pd.DataFrame) -> Tuple[bool, Dict[str, float]]:
    z = dedupe_if_identical(df)
    if z is None:
        return False, {}
    expected = {(s, t) for s in SEEDS for t in TIERS}
    got = set(zip(z["seed"].astype(int), z["tier"].astype(str)))
    if got != expected:
        return False, {}
    means = {}
    for tier in TIERS:
        g = z[z["tier"] == tier]
        means[tier] = float(pd.to_numeric(g["WindowF1"], errors="coerce").mean())
        if abs(means[tier] - TARGET_F1[tier]) > 1e-10:
            return False, means
    return True, means


def candidate_group_columns(df: pd.DataFrame) -> List[str]:
    out = []
    for c in df.columns:
        if not c.startswith("__raw__"):
            continue
        nun = df[c].nunique(dropna=True)
        if 1 < nun <= 40:
            out.append(c)
    # prioritize columns that sound like variant/config/score/architecture/stage
    keys = ("variant", "config", "score", "arch", "stage", "candidate", "model", "mode", "tag")
    out.sort(key=lambda c: (0 if any(k in norm(c) for k in keys) else 1, df[c].nunique(dropna=True), c))
    return out[:12]


def find_unique_matching_subset(all_rows: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    candidates = []

    def try_add(sub: pd.DataFrame, selector: Dict[str, Any]):
        if sub.empty:
            return
        ok, means = matches_target(sub)
        if not ok:
            return
        z = dedupe_if_identical(sub)
        if z is None:
            return
        # known Easy aggregate cross-check when metrics are available
        easy = z[z["tier"] == "Easy"]
        checks = {}
        for metric, target in TARGET_EASY.items():
            if metric in easy.columns:
                got = float(pd.to_numeric(easy[metric], errors="coerce").mean())
                checks[metric] = {"expected": target, "got": got, "abs_diff": abs(got-target)}
                if abs(got-target) > 1e-8:
                    return
        candidates.append((z.copy(), selector, means, checks))

    # Entire source file groups first.
    for src, g in all_rows.groupby("__source_file__"):
        try_add(g, {"source_file": src, "group": "entire_file"})

        cols = candidate_group_columns(g)
        for c in cols:
            for val, sg in g.groupby(c, dropna=False):
                try_add(sg, {"source_file": src, "group_columns": [c], "values": [str(val)]})

        # Pairwise discriminators, limited to avoid combinatorial explosion.
        for c1, c2 in itertools.combinations(cols[:8], 2):
            for vals, sg in g.groupby([c1, c2], dropna=False):
                try_add(sg, {"source_file": src, "group_columns": [c1, c2], "values": [str(vals[0]), str(vals[1])]})

    if not candidates:
        raise RuntimeError(
            "No unique 30-row GANF subset reconstructs the frozen three-tier F1. "
            "The script made no changes. Inspect 09_06 CSV schema before proceeding."
        )

    # Collapse selectors that produce the same exact per-seed metric rows.
    by_sig: Dict[Tuple[Any, ...], List[Tuple[pd.DataFrame, Dict[str, Any], Dict[str, float], Dict[str, Any]]]] = {}
    for cand in candidates:
        by_sig.setdefault(metric_signature(cand[0]), []).append(cand)

    if len(by_sig) != 1:
        detail = [
            {
                "signature_index": i,
                "n_selectors": len(v),
                "selectors": [x[1] for x in v[:10]],
            }
            for i, v in enumerate(by_sig.values())
        ]
        raise RuntimeError(
            "Multiple DIFFERENT GANF per-seed subsets reproduce the frozen F1; refusing ambiguous recovery.\n%s"
            % json.dumps(detail, ensure_ascii=False, indent=2)
        )

    group = next(iter(by_sig.values()))
    z, selector, means, checks = group[0]
    selector = dict(selector)
    selector["equivalent_selectors_found"] = len(group)
    selector["three_tier_f1_means"] = means
    selector["easy_aggregate_checks"] = checks
    return z.sort_values(["seed", "tier"]).reset_index(drop=True), selector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    sp = Path(__file__).resolve()
    root = resolve_root(sp, args.project_root)
    d09 = root / "09_baseline_score_diagnostics_V1_0"
    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else root / "02_baselines_V1_0" / "outputs_09_frozen_final"
    outdir.mkdir(parents=True, exist_ok=True)

    dirs = find_09_06_dirs(d09)
    if not dirs:
        raise FileNotFoundError("No 09_06 output directory found under %s" % d09)

    report_path, report, ganf_report = find_report(dirs)
    if report.get("development_benchmark_sha256") != DEV_SHA:
        raise RuntimeError("09_06 report development benchmark SHA mismatch")

    frames = []
    csv_files = []
    for d in dirs:
        for p in d.rglob("*.csv"):
            z = canonical_rows_from_csv(p)
            if not z.empty:
                frames.append(z)
                csv_files.append(p)
    if not frames:
        raise RuntimeError("No usable GANF per-seed CSV rows found under 09_06 outputs")

    all_rows = pd.concat(frames, ignore_index=True, sort=False)
    recovered, selector = find_unique_matching_subset(all_rows)

    # Final strict verification.
    ok, means = matches_target(recovered)
    if not ok:
        raise RuntimeError("Internal recovery verification failed")

    recovered.insert(0, "Method", "GANF")
    recovered.insert(1, "ScoreID", SCORE_ID)
    # Strip raw discriminator columns from the public supplement.
    keep = ["Method", "ScoreID", "seed", "tier"] + [m for m in METRIC_ALIASES if m in recovered.columns]
    public = recovered[keep].copy()

    supplement_csv = outdir / "02_09_GANF_PER_SEED_SUPPLEMENT.csv"
    public.to_csv(supplement_csv, index=False, encoding="utf-8-sig")

    tier_stats = {}
    for tier in TIERS:
        g = public[public["tier"] == tier]
        tier_stats[tier] = {}
        for m in [x for x in METRIC_ALIASES if x in g.columns]:
            vals = pd.to_numeric(g[m], errors="coerce").dropna().to_numpy(float)
            if len(vals):
                tier_stats[tier][m] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "n": int(len(vals)),
                }

    report_out = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "method": "GANF",
        "score_id": SCORE_ID,
        "development_benchmark_sha256": DEV_SHA,
        "training_performed": False,
        "V8R_accessed": False,
        "existing_02_files_modified": False,
        "authoritative_09_06_report": str(report_path.resolve()),
        "authoritative_09_06_report_sha256": sha256_file(report_path),
        "source_csv_files_scanned": [str(p.resolve()) for p in csv_files],
        "source_csv_sha256": {str(p.resolve()): sha256_file(p) for p in csv_files},
        "selector": selector,
        "target_f1": TARGET_F1,
        "recovered_tier_stats": tier_stats,
        "supplement_csv": str(supplement_csv.resolve()),
        "supplement_csv_sha256": sha256_file(supplement_csv),
        "scientific_contract": {
            "uses_only_original_09_06_reference_structure_outputs": True,
            "does_not_use_V4_on_09_replay": True,
            "does_not_use_V8": True,
            "does_not_retrain": True,
            "accepts_only_unique_metric_signature_matching_frozen_3tier_F1": True,
            "cross_checks_authoritative_easy_metrics_when_available": True,
        },
    }
    report_json = outdir / "02_09_GANF_SUPPLEMENT_REPORT.json"
    dump_json(report_out, report_json)

    print("=" * 96)
    print("GANF frozen-09 per-seed supplement: COMPLETE")
    print("=" * 96)
    print("09_06 report :", report_path)
    print("Rows          :", len(public), "(expected 30)")
    for tier in TIERS:
        st = tier_stats[tier].get("WindowF1", {})
        print("%-8s F1 = %.12f ± %.12f" % (tier, st.get("mean", float("nan")), st.get("std", float("nan"))))
    print("Supplement    :", supplement_csv)
    print("Report        :", report_json)
    print("Existing 02 files modified: NO")
    print("=" * 96)


if __name__ == "__main__":
    main()
