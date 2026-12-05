#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPT_VERSION = "02_FINAL_10BASELINES_FROM_09_FROZEN_RESULTS_V1_2"
BENCHMARK_FP = "0553ed4c091a08f63264d49484f1c54f049724c288e9f3d67821e398691fffe2"
PROTOCOL_FP = "8cf622f765d81badfb985b9cf7aec64e7bf074935a4745d5fddd36e61314ce37"
DEV_SHA = "e03cf3d0887c8188f527c3dfa711db83edfcef045d844b6eff626a888653e29a"
SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
TIERS = ("Easy", "Moderate", "Hard")
METHODS = (
    "AE", "LSTM-AE", "InterFusion", "AnomalyTransformer", "GANF",
    "MEMTO", "SARAD", "MSHTrans", "TranAD", "TimesNet",
)

LOCK = {
    "AE": {"score_id": "AE_REC_LAST_MAX", "easy_f1": 0.48401243899181523, "source_tags": ("09_05C",)},
    "LSTM-AE": {"score_id": "LSTMAE_REC_T10_MEAN_CHMAX", "easy_f1": 0.3583477468832362, "source_tags": ("09_05D",)},
    "InterFusion": {"score_id": "IF_REC_LAST_MAX", "easy_f1": 0.4890073180397391, "source_tags": ("09_05C",)},
    "AnomalyTransformer": {"score_id": "AT_ENERGY_T20_MEAN", "easy_f1": 0.4123941791565963, "source_tags": ("09_05C",)},
    "GANF": {"score_id": "GANF_REF_NLL_LAST_SENSOR_MEAN", "easy_f1": 0.31333483859405664, "source_tags": ("09_06",)},
    "MEMTO": {"score_id": "MEMTO_REC_LAST_MAX", "easy_f1": 0.3222822544333852, "source_tags": ("09_05C",)},
    "SARAD": {"score_id": "SARAD_PRED_MAX", "easy_f1": 0.3566656901071096, "source_tags": ("09_05C",)},
    "MSHTrans": {"score_id": "MSHTRANS_PRED_MAX", "easy_f1": 0.36048044709481103, "source_tags": ("09_05C",)},
    "TranAD": {"score_id": "TAD_STAGE2_NORM_LAST_MAX", "easy_f1": 0.5715547169695601, "source_tags": ("09_08B",), "variant_id": "TAD_W30_D32_L2"},
    "TimesNet": {"score_id": "TNOFFICIAL_NORM_LAST_MAX", "easy_f1": 0.14462524747529518, "source_tags": ("09_08G",), "variant_id": "TNOFFICIAL_AD_L90_D64_F64_E2_K3_NK6"},
}

LOCK_F1_3TIER = {
    "AE": (0.48401243899181523, 0.20086548098036722, 0.06708811884549734),
    "LSTM-AE": (0.3583477468832362, 0.06666768129502407, 0.004311774461028193),
    "InterFusion": (0.4890073180397391, 0.20822178831458116, 0.06232736911342949),
    "AnomalyTransformer": (0.4123941791565963, 0.107159512450267, 0.0),
    "GANF": (0.31333483859405664, 0.1179683744510358, 0.026426599705444385),
    "MEMTO": (0.3222822544333852, 0.10950900284182621, 0.03443244068979672),
    "SARAD": (0.3566656901071096, 0.1336513329349076, 0.009461836930524709),
    "MSHTrans": (0.36048044709481103, 0.12465274601279504, 0.004059780119102153),
    "TranAD": (0.5715547169695601, 0.20842125690191465, 0.08500420343606489),
    "TimesNet": (0.14462524747529518, 0.014238344560981664, 0.0),
}


def dump_json(x: Any, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(str(q), str(p))


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def finite_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def project_root_from_script(sp: Path, explicit: Optional[str]) -> Path:
    root = Path(explicit).expanduser().resolve() if explicit else sp.parent.parent.resolve()
    if not (root / "02_baselines_V1_0").exists():
        raise FileNotFoundError("找不到 02_baselines_V1_0: %s" % root)
    if not (root / "09_baseline_score_diagnostics_V1_0").exists():
        raise FileNotFoundError("找不到 09_baseline_score_diagnostics_V1_0: %s" % root)
    return root


def all_json_objects(obj: Any, path: Tuple[str, ...] = ()):
    if isinstance(obj, dict):
        yield path, obj
        for k, v in obj.items():
            yield from all_json_objects(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from all_json_objects(v, path + (str(i),))


def contains_method_context(path: Tuple[str, ...], d: Dict[str, Any], method: str) -> bool:
    texts = [str(x) for x in path]
    for k in ("method", "Method", "name", "baseline"):
        if k in d:
            texts.append(str(d[k]))
    return norm(method) in norm(" | ".join(texts))


def contains_score(d: Dict[str, Any], score_id: str) -> bool:
    for k in ("candidate", "score_id", "ScoreID", "id", "selected_score", "score", "candidate_id"):
        if k in d and norm(score_id) in norm(d[k]):
            return True
    return score_id in json.dumps(d, ensure_ascii=False)


def extract_prefixed_metrics(d: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    aliases = {
        "WindowF1": ("windowf1",),
        "WindowPrecision": ("windowprecision",),
        "WindowRecall": ("windowrecall",),
        "WindowFAR": ("windowfar",),
        "WindowMDR": ("windowmdr",),
        "PRAUC": ("prauc",),
        "ROCAUC": ("rocauc",),
        "EventF1": ("eventf1",),
        "EventPrecision": ("eventprecision",),
        "EventRecall": ("eventrecall",),
        "MeanDetectionDelay_min": ("meandetectiondelaymin",),
        "MedianDetectionDelay_min": ("mediandetectiondelaymin",),
        "FalseAlarmEvents": ("falsealarmevents",),
        "FalseAlarmEventsPerDay": ("falsealarmeventsperday",),
    }
    for k, v in d.items():
        fv = finite_float(v)
        if fv is None:
            continue
        nk = norm(k)
        for tier in TIERS:
            if norm(tier) not in nk:
                continue
            for metric, aa in aliases.items():
                if any(a in nk for a in aa):
                    out["%s_%s" % (tier, metric)] = fv
    return out


def json_candidate_hits(root09: Path, method: str, score_id: str, source_tags: Tuple[str, ...]):
    hits = []
    for p in sorted(root09.rglob("*.json")):
        if not any(tag.lower() in str(p).lower() for tag in source_tags):
            continue
        try:
            obj = load_json(p)
        except Exception:
            continue
        for jpath, d in all_json_objects(obj):
            if not contains_method_context(jpath, d, method):
                continue
            if not contains_score(d, score_id):
                continue
            metrics = extract_prefixed_metrics(d)
            if not metrics and isinstance(d.get("development_metrics"), dict):
                metrics = extract_prefixed_metrics(d["development_metrics"])
            if "Easy_WindowF1" in metrics:
                hits.append((p, jpath, d, metrics))
    return hits


def choose_json_hit(root09: Path, method: str, spec: Dict[str, Any]):
    """
    Select the exact frozen 09 result block.

    Most 09 manifests store both method + score_id in the same JSON object.
    GANF is the exception: 09_06_REPORT.json stores only the selected reference-
    structure method metrics, while the final score id is recorded in the V4
    freeze manifest. Therefore GANF needs a method-only fallback, but only when
    the row is PASS_REFERENCE_STRUCTURE_DEV and the Easy F1 exactly matches the
    frozen value.
    """
    hits = json_candidate_hits(root09, method, spec["score_id"], tuple(spec["source_tags"]))

    # 09_06 GANF special case: the report does not repeat the score_id string.
    # We do NOT relax the frozen score contract: main() already verifies that
    # the V4 freeze manifest contains GANF_REF_NLL_LAST_SENSOR_MEAN. Here we
    # only recover the metrics block from 09_06_REPORT.json.
    if not hits and method == "GANF":
        for p in sorted(root09.rglob("*.json")):
            if not any(tag.lower() in str(p).lower() for tag in spec["source_tags"]):
                continue
            try:
                obj = load_json(p)
            except Exception:
                continue
            for jpath, d in all_json_objects(obj):
                if not isinstance(d, dict):
                    continue
                if str(d.get("method", "")) != "GANF":
                    continue
                if d.get("selection_status") != "PASS_REFERENCE_STRUCTURE_DEV":
                    continue
                met = extract_prefixed_metrics(d)
                if "Easy_WindowF1" in met:
                    hits.append((p, jpath, d, met))

    if not hits:
        raise RuntimeError("%s: 没找到 score=%s 对应的最终 09 JSON" % (method, spec["score_id"]))

    exp = float(spec["easy_f1"])
    ranked = []
    for p, jpath, d, met in hits:
        got = met.get("Easy_WindowF1")
        if got is None:
            continue
        ranked.append((abs(float(got) - exp), len(str(p)), p, jpath, d, met))
    if not ranked:
        raise RuntimeError("%s: 找到候选 09 JSON，但没有可用的 Easy WindowF1" % method)
    ranked.sort(key=lambda x: (x[0], x[1]))
    diff, _, p, jpath, d, met = ranked[0]
    if diff > 1e-12:
        raise RuntimeError(
            "%s: 09 Easy F1 与冻结值不一致: expected=%.15g got=%.15g diff=%.3g"
            % (method, exp, met["Easy_WindowF1"], diff)
        )
    return p, jpath, d, met


def csv_rows_for_method(root09: Path, method: str, spec: Dict[str, Any]) -> pd.DataFrame:
    """Read only rows belonging to the exact frozen candidate/variant.

    V1.1 had one dangerous fallback: if a CSV contained a candidate column but
    the frozen candidate was not found, the code kept all rows for that method.
    In 09_08B this mixed multiple TranAD variants/candidates and produced the
    spurious 0.512130... mean. V1.2 makes candidate/variant matching strict.
    """
    frames = []
    for p in sorted(root09.rglob("*.csv")):
        if not any(tag.lower() in str(p).lower() for tag in spec["source_tags"]):
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if df.empty:
            continue

        cols = {norm(c): c for c in df.columns}
        method_col = next((cols[k] for k in ("method", "baseline", "model") if k in cols), None)
        if method_col is None:
            continue
        sub = df.loc[df[method_col].astype(str).map(norm) == norm(method)].copy()
        if sub.empty:
            continue

        candidate_cols = [c for c in df.columns if norm(c) in (
            "candidate", "scoreid", "score", "candidateid", "selectedscore"
        )]
        if candidate_cols:
            cmask = np.zeros(len(sub), dtype=bool)
            for c in candidate_cols:
                cmask |= (sub[c].astype(str).map(norm) == norm(spec["score_id"])).to_numpy()
            if not cmask.any():
                continue
            sub = sub.loc[cmask].copy()

        variant_id = spec.get("variant_id")
        if variant_id:
            variant_cols = [c for c in df.columns if norm(c) in (
                "variant", "variantid", "architecture", "architectureid", "config", "configid"
            )]
            if variant_cols:
                vmask = np.zeros(len(sub), dtype=bool)
                for c in variant_cols:
                    vmask |= (sub[c].astype(str).map(norm) == norm(variant_id)).to_numpy()
                if not vmask.any():
                    continue
                sub = sub.loc[vmask].copy()
            else:
                if norm(variant_id) not in norm(str(p)):
                    continue

        if len(sub):
            sub["__source_csv__"] = str(p)
            frames.append(sub)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()

def find_col(df: pd.DataFrame, names: Tuple[str, ...]) -> Optional[str]:
    mp = {norm(c): c for c in df.columns}
    for name in names:
        if norm(name) in mp:
            return mp[norm(name)]
    return None


def canonicalize_per_seed(df: pd.DataFrame, method: str, score_id: str) -> pd.DataFrame:
    if df.empty:
        return df
    seed_col = find_col(df, ("seed", "random_seed"))
    tier_col = find_col(df, ("tier", "difficulty", "level"))
    if seed_col is None or tier_col is None:
        return pd.DataFrame()
    metric_aliases = {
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
    rows = []
    for _, r in df.iterrows():
        try:
            seed = int(r[seed_col])
        except Exception:
            continue
        tier = next((t for t in TIERS if norm(r[tier_col]) == norm(t)), None)
        if tier is None or seed not in SEEDS:
            continue
        rec = {"Method": method, "ScoreID": score_id, "seed": seed, "tier": tier, "__source_csv__": r.get("__source_csv__", None)}
        any_metric = False
        for out_name, aliases in metric_aliases.items():
            c = find_col(df, aliases)
            if c is None:
                continue
            fv = finite_float(r[c])
            if fv is not None:
                rec[out_name] = fv
                any_metric = True
        if any_metric:
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["__nmetrics__"] = out.notna().sum(axis=1)
    out = (out.sort_values("__nmetrics__", ascending=False)
              .drop_duplicates(["Method", "seed", "tier"], keep="first")
              .drop(columns="__nmetrics__")
              .sort_values(["seed", "tier"])
              .reset_index(drop=True))
    return out


def summarize_per_seed(per: pd.DataFrame) -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    out: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {t: {} for t in TIERS}
    for tier in TIERS:
        g = per[per["tier"] == tier]
        for metric in (
            "WindowPrecision", "WindowRecall", "WindowF1", "WindowFAR", "WindowMDR",
            "PRAUC", "ROCAUC", "EventPrecision", "EventRecall", "EventF1",
            "MeanDetectionDelay_min", "MedianDetectionDelay_min",
            "FalseAlarmEvents", "FalseAlarmEventsPerDay",
        ):
            if metric not in g.columns:
                continue
            vals = pd.to_numeric(g[metric], errors="coerce").to_numpy(float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                out[tier][metric] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "n": int(len(vals)),
                }
    return out


def verify_f1_locks(method: str, tier_summary: Dict[str, Dict[str, Dict[str, Optional[float]]]], json_metrics: Dict[str, float]) -> None:
    for tier, exp in zip(TIERS, LOCK_F1_3TIER[method]):
        got = None
        if "WindowF1" in tier_summary.get(tier, {}):
            got = tier_summary[tier]["WindowF1"]["mean"]
        elif "%s_WindowF1" % tier in json_metrics:
            got = json_metrics["%s_WindowF1" % tier]
        if got is None:
            raise RuntimeError("%s: 无法读取 %s WindowF1" % (method, tier))
        if abs(float(got) - float(exp)) > 1e-10:
            raise RuntimeError("%s %s F1 不等于冻结值: expected=%.15g got=%.15g" % (method, tier, exp, got))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    sp = Path(__file__).resolve()
    root = project_root_from_script(sp, args.project_root)
    root09 = root / "09_baseline_score_diagnostics_V1_0"
    root02 = root / "02_baselines_V1_0"
    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else root02 / "outputs_09_frozen_final"
    outdir.mkdir(parents=True, exist_ok=True)

    freeze_candidates = [
        root02 / "outputs_V4_final" / "02_V4_FINAL_SCORE_FREEZE_MANIFEST.json",
        root02 / "02_V4_FINAL_SCORE_FREEZE_MANIFEST.json",
    ]
    freeze_path = next((p for p in freeze_candidates if p.exists()), None)
    if freeze_path is None:
        raise FileNotFoundError("找不到 02_V4_FINAL_SCORE_FREEZE_MANIFEST.json")

    freeze = load_json(freeze_path)
    if freeze.get("status") != "FROZEN_BEFORE_V4_V8":
        raise RuntimeError("freeze manifest 状态错误")
    if tuple(freeze.get("methods", [])) != METHODS:
        raise RuntimeError("10 个方法与冻结清单不一致")
    if tuple(int(x) for x in freeze.get("seeds", [])) != SEEDS:
        raise RuntimeError("10 seeds 与冻结清单不一致")
    if freeze.get("benchmark_fingerprint") != BENCHMARK_FP:
        raise RuntimeError("benchmark fingerprint 不一致")
    if freeze.get("protocol_fingerprint") != PROTOCOL_FP:
        raise RuntimeError("protocol fingerprint 不一致")
    for m in METHODS:
        fs = freeze["scores"][m]
        if fs["score_id"] != LOCK[m]["score_id"]:
            raise RuntimeError("%s score_id 漂移" % m)
        if abs(float(fs["dev_easy_f1"]) - LOCK[m]["easy_f1"]) > 1e-15:
            raise RuntimeError("%s frozen Easy F1 漂移" % m)

    audit = {
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "source": "09_baseline_score_diagnostics_V1_0 frozen outputs",
        "benchmark_fingerprint": BENCHMARK_FP,
        "protocol_fingerprint": PROTOCOL_FP,
        "development_benchmark_sha256": DEV_SHA,
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "training_performed": False,
        "V8R_evaluation_performed": False,
        "threshold_modified": False,
        "score_modified": False,
        "benchmark_modified": False,
        "sources": {},
    }

    paper_rows = []
    final_per_seed = []
    summary = {
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "report_type": "02 FINAL baseline package reproduced from frozen 09 results",
        "benchmark_fingerprint": BENCHMARK_FP,
        "protocol_fingerprint": PROTOCOL_FP,
        "development_benchmark_sha256": DEV_SHA,
        "formal_10_method_10_seed_complete": True,
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "result_origin": "Exact frozen 09 baseline-selection outputs; no V8-R inference in this script.",
        "tier_method_summary": {t: {} for t in TIERS},
        "score_freeze": {},
    }

    for method in METHODS:
        spec = LOCK[method]
        print("\n[09-FROZEN] %s | %s" % (method, spec["score_id"]))
        jp, jpath, _, jmetrics = choose_json_hit(root09, method, spec)
        raw_csv = csv_rows_for_method(root09, method, spec)
        per = canonicalize_per_seed(raw_csv, method, spec["score_id"])

        # GANF 09_06 is a reference-structure recovery branch. Its summary JSON
        # is the authoritative frozen source. Some 09_06 CSVs do not carry the
        # final score_id field, so an automatic CSV candidate filter can be
        # ambiguous. Do not let such CSV rows override the verified 09_06 report.
        if method == "GANF":
            per = pd.DataFrame()

        per_summary = summarize_per_seed(per) if not per.empty else {t: {} for t in TIERS}

        # Selected 09 JSON is the authoritative frozen aggregate. Keep per-seed
        # CSV only when its 3-tier F1 reconstructs the same frozen result.
        per_seed_consistent = True
        if not per.empty:
            for tier, exp in zip(TIERS, LOCK_F1_3TIER[method]):
                dd = per_summary.get(tier, {}).get("WindowF1")
                if dd is None or abs(float(dd["mean"]) - float(exp)) > 1e-10:
                    per_seed_consistent = False
                    break
            if not per_seed_consistent:
                print("  NOTE | ambiguous per-seed CSV discarded; authoritative selected 09 JSON used")
                per = pd.DataFrame()
                per_summary = {t: {} for t in TIERS}

        # Always verify the authoritative selected 09 JSON itself.
        verify_f1_locks(method, {t: {} for t in TIERS}, jmetrics)

        for tier in TIERS:
            for metric in (
                "WindowF1", "WindowPrecision", "WindowRecall", "WindowFAR",
                "PRAUC", "ROCAUC", "EventF1", "EventPrecision", "EventRecall",
                "MeanDetectionDelay_min", "MedianDetectionDelay_min",
                "FalseAlarmEvents", "FalseAlarmEventsPerDay",
            ):
                key = "%s_%s" % (tier, metric)
                if key in jmetrics:
                    old_dd = per_summary[tier].get(metric, {})
                    per_summary[tier][metric] = {
                        "mean": float(jmetrics[key]),
                        "std": old_dd.get("std"),
                        "n": old_dd.get("n"),
                    }
            if "WindowF1" not in per_summary[tier]:
                per_summary[tier]["WindowF1"] = {"mean": float(jmetrics["%s_WindowF1" % tier]), "std": None, "n": None}

        summary["score_freeze"][method] = {
            "score_id": spec["score_id"],
            "frozen_09_easy_f1": spec["easy_f1"],
            "source_json": str(jp),
            "source_json_object_path": list(jpath),
        }
        for tier in TIERS:
            summary["tier_method_summary"][tier][method] = per_summary[tier]
            rec = {"Method": method, "ScoreID": spec["score_id"], "Tier": tier}
            for metric, dd in per_summary[tier].items():
                rec[metric + "_mean"] = dd.get("mean")
                rec[metric + "_std"] = dd.get("std")
            paper_rows.append(rec)
        if not per.empty:
            final_per_seed.append(per)

        audit["sources"][method] = {
            "score_id": spec["score_id"],
            "expected_easy_f1": spec["easy_f1"],
            "selected_json": str(jp),
            "selected_json_sha256": sha256_file(jp),
            "selected_json_object_path": list(jpath),
            "candidate_csv_rows_found": int(len(raw_csv)),
            "canonical_per_seed_rows_found": int(len(per)),
            "per_seed_rows_accepted": bool(not per.empty),
            "csv_sources": sorted(set(str(x) for x in per.get("__source_csv__", pd.Series(dtype=object)).dropna().tolist())) if not per.empty else [],
            "verified_3tier_f1": {t: float(LOCK_F1_3TIER[method][i]) for i, t in enumerate(TIERS)},
        }
        print("  PASS | Easy=%.6f Moderate=%.6f Hard=%.6f" % LOCK_F1_3TIER[method])

    audit_path = outdir / "02_09_FROZEN_BASELINES_SOURCE_AUDIT.json"
    dump_json(audit, audit_path)
    if args.audit_only:
        print("\nAUDIT PASS. 未生成正式 summary/table。")
        return

    table_path = outdir / "02_09_FROZEN_BASELINES_TABLE.csv"
    pd.DataFrame(paper_rows).to_csv(table_path, index=False, encoding="utf-8-sig")

    ps_path = None
    if final_per_seed:
        ps_path = outdir / "02_09_FROZEN_BASELINES_PER_SEED_TIER.csv"
        pd.concat(final_per_seed, ignore_index=True, sort=False).to_csv(ps_path, index=False, encoding="utf-8-sig")

    summary["outputs"] = {
        "source_audit": str(audit_path),
        "table": str(table_path),
        "per_seed_tier": str(ps_path) if ps_path else None,
    }
    summary_path = outdir / "02_09_FROZEN_BASELINES_SUMMARY.json"
    dump_json(summary, summary_path)
    dump_json({
        "status": "COMPLETE",
        "script_version": SCRIPT_VERSION,
        "formal_10_method_complete": True,
        "all_frozen_09_F1_locks_verified": True,
        "training_performed": False,
        "V8R_evaluation_performed": False,
        "benchmark_modified": False,
        "score_modified": False,
        "summary": str(summary_path),
        "table": str(table_path),
    }, outdir / "COMPLETE.json")

    print("\n" + "=" * 96)
    print("02 FINAL FROM 09 FROZEN RESULTS: COMPLETE")
    print("=" * 96)
    print("输出目录 :", outdir)
    print("SUMMARY  :", summary_path)
    print("TABLE    :", table_path)
    if ps_path:
        print("PER-SEED :", ps_path)
    print("\n冻结 Easy F1：")
    for m in METHODS:
        print("  %-20s %.6f" % (m, LOCK[m]["easy_f1"]))
    print("=" * 96)


if __name__ == "__main__":
    main()
