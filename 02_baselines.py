#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_baselines.py — strict 730 baseline benchmark for DRC-Net paper
================================================================

Purpose
-------
Run the frozen external-baseline comparison under exactly the same experimental
benchmark used by 01_full_drc_V1_3 wherever the comparison must be identical:

- same raw 730T.csv / 730V.csv and their SHA256 fingerprints;
- same chronological outer split: 55% Train / 15% Validation / 30% Test;
- same Train-fit / Train-select split for neural epoch selection;
- same strict 90-min raw dependency guard and H=10 evaluation windows;
- same frozen CONTROLLED_EVENT_MANIFEST and all 12 controlled scenarios;
- same 19 event locations per anomaly family and same severity values;
- same exact-zero rule: raw zeros are retained, never deleted/interpolated;
- same Validation-A normal reference / Validation-B Q0.99 threshold protocol;
- no validation anomaly labels and no Test labels in model/threshold selection;
- same Window-F1 / Event-F1 / PR-AUC / ROC-AUC / Window-FAR / Delay metrics;
- same strict one-to-one event matching and >=50% H-window overlap labels;
- same 10 formal seeds: 42, 2024, ..., 2032;
- same per-seed JSON + compressed NPZ result cache and resumable COMPLETE marker.

What is method-specific
-----------------------
Each external method keeps its own representation/modeling mechanism. Common
preprocessing is fitted ONLY on the allowed Train region. Deep baselines use a
Train-only MinMax scaler because several original reconstruction architectures
use bounded output heads; this is method preprocessing, not a split change.

Important fidelity statement
----------------------------
The package is a self-contained standardized benchmark implementation. It is
NOT claimed to be byte-for-byte identical to every authors' repository. In
BASELINE_V2_FIDELITY_2026_09_30, seven methods with identifiable fidelity gaps
(OmniAnomaly, TranAD, DCdetector, TimesNet, CATCH, GDN, WRADMts) are revised
against their published/official mechanisms while preserving the frozen DRC730
data, split, training-selection, threshold and metric protocol. The remaining
seven methods are intentionally unchanged so their completed folders can be
resumed/skipped. METHOD_REGISTRY records the implementation status.

Formal external baseline list
-----------------------------
Traditional:
  PCA, IsolationForest
Reconstruction / probabilistic:
  USAD, OmniAnomaly
Transformer / temporal:
  TranAD, DCdetector, TimesNet, CATCH
Graph-based relational:
  MTAD-GAT, GDN
Delay-aware / asynchronous:
  TS-Trans, WRADMts, LSDK, EMS-uDTWAD

DRC-Net is NOT retrained here. Its frozen 01 ten-seed summary is loaded only for
final paper-table assembly after protocol fingerprints are verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

if torch.cuda.is_available():
    try:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

PROTOCOL_VERSION = "DRC730_PROTOCOL_V1_0"
SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
METHODS = (
    "PCA", "IsolationForest",
    "USAD", "OmniAnomaly",
    "TranAD", "DCdetector", "TimesNet", "CATCH",
    "MTAD-GAT", "GDN",
    "TS-Trans", "WRADMts", "LSDK", "EMS-uDTWAD",
)
METHOD_ORDER = list(METHODS) + ["DRC-Net"]

BASELINE_IMPLEMENTATION_VERSION = "BASELINE_V2_FIDELITY_2026_09_30"
FIDELITY_V2_METHODS = (
    "OmniAnomaly", "TranAD", "DCdetector", "TimesNet",
    "CATCH", "GDN", "WRADMts",
)
METHOD_IMPL_VERSION = {m: (BASELINE_IMPLEMENTATION_VERSION if m in FIDELITY_V2_METHODS else "LEGACY_V1_FROZEN") for m in METHODS}
ANOMALIES = (
    "response_attenuation",
    "lag_drift",
    "driver_without_thermal_response",
    "unexplained_thermal_response",
)
FEATURES = ("T", "dT", "U_A", "U_B", "U_C", "I_A", "I_B", "I_C")
RAW_DRIVER_COLS = ["U_A", "U_B", "U_C", "I_A", "I_B", "I_C"]
RENAME_MAP = {
    "AI01240112.PV": "T",
    "AI01240151.PV": "U_A",
    "AI01240152.PV": "U_B",
    "AI01240153.PV": "U_C",
    "AI01240154.PV": "I_A",
    "AI01240155.PV": "I_B",
    "AI01240156.PV": "I_C",
}

@dataclass
class Config:
    history: int = 90
    response_horizon: int = 10
    anomaly_threshold_quantile: float = 0.99
    controlled_event_len: int = 30
    controlled_min_overlap_fraction: float = 0.50
    driver_context: int = 30
    reference_lag: int = 22
    deep_epochs: int = 80
    patience: int = 15
    batch_size: int = 256

@dataclass
class ControlledEvent:
    start: int
    end: int
    anomaly_type: str
    severity_level: int
    severity_value: float
    perturb_start: Optional[int] = None
    perturb_end: Optional[int] = None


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


def json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(safe_json(obj), f, ensure_ascii=False, indent=2)


def load_month(t_csv: str, v_csv: str) -> pd.DataFrame:
    t = pd.read_csv(t_csv, encoding="gbk")
    v = pd.read_csv(v_csv, encoding="gbk")
    if "时间" not in t.columns or "时间" not in v.columns:
        raise ValueError("Both CSVs must contain column '时间'.")
    req_t = {"AI01240112.PV"}
    req_v = {
        "AI01240151.PV", "AI01240152.PV", "AI01240153.PV",
        "AI01240154.PV", "AI01240155.PV", "AI01240156.PV",
    }
    if not req_t.issubset(t.columns):
        raise ValueError("Temperature CSV lacks required channel.")
    if not req_v.issubset(v.columns):
        raise ValueError("Electrical CSV lacks required channels.")
    t = t[["时间", "AI01240112.PV"]].copy()
    v = v[["时间"] + sorted(req_v)].copy()
    t["时间"] = pd.to_datetime(t["时间"])
    v["时间"] = pd.to_datetime(v["时间"])
    df = pd.merge(t, v, on="时间", how="inner")
    df = df.sort_values("时间").drop_duplicates("时间").reset_index(drop=True)
    return df.rename(columns=RENAME_MAP)


def gross_valid_mask(df: pd.DataFrame) -> np.ndarray:
    return (
        np.isfinite(df["T"].to_numpy(float))
        & np.all(np.isfinite(df[RAW_DRIVER_COLS].to_numpy(float)), axis=1)
    )


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    T = df["T"].to_numpy(float)
    dT = np.zeros_like(T)
    dT[1:] = np.diff(T)
    return np.column_stack([
        T, dT,
        df["U_A"].to_numpy(float), df["U_B"].to_numpy(float), df["U_C"].to_numpy(float),
        df["I_A"].to_numpy(float), df["I_B"].to_numpy(float), df["I_C"].to_numpy(float),
    ])


@dataclass
class StrictPreproc:
    scaler: MinMaxScaler
    fit_end: int

    @classmethod
    def fit(cls, df: pd.DataFrame, fit_end: int, gross: np.ndarray) -> "StrictPreproc":
        X = feature_matrix(df)
        m = np.asarray(gross[:fit_end], dtype=bool)
        if int(m.sum()) < 100:
            raise ValueError("Too few valid scaler-fit points.")
        scaler = MinMaxScaler().fit(X[:fit_end][m])
        return cls(scaler=scaler, fit_end=int(fit_end))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(feature_matrix(df)).astype(np.float32)


def strict_model_points(
    gross: np.ndarray,
    region_start: int,
    region_end: int,
    history: int,
    response_horizon: int,
) -> np.ndarray:
    """One model point per DRC response-start location, with identical raw guard."""
    lo = int(region_start + history)
    hi = int(region_end - response_horizon + 1)
    if hi <= lo:
        return np.empty(0, dtype=np.int64)
    pts = np.arange(lo, hi, dtype=np.int64)
    keep = []
    for t in pts:
        keep.append(bool(np.all(gross[t-history:t+response_horizon])))
    return pts[np.asarray(keep, dtype=bool)]


def score_points_for_starts(starts: np.ndarray, H: int) -> np.ndarray:
    if len(starts) == 0:
        return np.empty(0, dtype=np.int64)
    lo = int(starts[0])
    hi = int(starts[-1] + H)
    return np.arange(lo, hi, dtype=np.int64)


def arrays(X: np.ndarray, points: np.ndarray, L: int):
    p = np.asarray(points, np.int64)
    rec_idx = p[:, None] - np.arange(L - 1, -1, -1)[None, :]
    hist_idx = p[:, None] - np.arange(L, 0, -1)[None, :]
    return (
        X[rec_idx].astype(np.float32),
        X[hist_idx].astype(np.float32),
        X[p].astype(np.float32),
    )


def aggregate(points: np.ndarray, scores: np.ndarray, starts: np.ndarray, H: int, n: int) -> np.ndarray:
    full = np.full(n, np.nan, dtype=float)
    full[np.asarray(points, dtype=np.int64)] = np.asarray(scores, dtype=float)
    out = []
    for s in starts:
        v = full[int(s):int(s)+H]
        if len(v) != H or not np.all(np.isfinite(v)):
            raise RuntimeError("Missing point score for evaluation start %d" % int(s))
        out.append(float(np.mean(v)))
    return np.asarray(out, dtype=float)


@dataclass
class EmpiricalTailCalibrator:
    sorted_values: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "EmpiricalTailCalibrator":
        return cls(np.sort(np.asarray(x, dtype=np.float64)))

    def tail_p(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        n = len(self.sorted_values)
        left = np.searchsorted(self.sorted_values, x, side="left")
        ge = n - left
        return (ge + 1.0) / (n + 1.0)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return -np.log10(np.maximum(self.tail_p(x), 1e-12))


def smooth_event_envelope(length: int) -> np.ndarray:
    x = (np.arange(length, dtype=float) + 1.0) / (length + 1.0)
    return np.sin(np.pi * x) ** 2


def manifest_family_events(manifest: Dict[str, Any], anomaly_type: str, level: int) -> List[ControlledEvent]:
    fam = manifest["anomaly_families"][anomaly_type]
    sev = float(fam["severity_values"][level - 1])
    out = []
    for e in fam["events"]:
        out.append(ControlledEvent(
            start=int(e["response_start_index"]),
            end=int(e["response_end_index_exclusive"]),
            anomaly_type=anomaly_type,
            severity_level=int(level),
            severity_value=sev,
        ))
    return out


def inject_from_manifest(
    clean_df: pd.DataFrame,
    manifest: Dict[str, Any],
    anomaly_type: str,
    severity_level: int,
    reference_lag: int,
    driver_context: int,
) -> Tuple[pd.DataFrame, List[ControlledEvent]]:
    out = clean_df.copy()
    T = out["T"].to_numpy(float).copy()
    original_T = T.copy()
    raw_driver = out[RAW_DRIVER_COLS].to_numpy(float).copy()
    original_driver = raw_driver.copy()

    events = manifest_family_events(manifest, anomaly_type, severity_level)
    sev = float(events[0].severity_value) if events else float("nan")

    for ev in events:
        s, e = int(ev.start), int(ev.end)
        L = e - s
        env = smooth_event_envelope(L)
        perturb_start, perturb_end = s, e

        if anomaly_type == "response_attenuation":
            retain = sev
            original_path = np.concatenate([[original_T[s - 1]], original_T[s:e]])
            original_dt = np.diff(original_path)
            factor = 1.0 - (1.0 - retain) * env
            modified_dt = original_dt * factor
            modified_path = original_T[s - 1] + np.cumsum(modified_dt)
            endpoint_offset = modified_path[-1] - original_T[e - 1]
            correction = endpoint_offset * np.linspace(1.0 / L, 1.0, L)
            T[s:e] = modified_path - correction

        elif anomaly_type == "lag_drift":
            shift = int(round(sev))
            source = original_T[s-shift:e-shift].copy()
            source = source + (original_T[s] - source[0])
            T[s:e] = (1.0 - env) * original_T[s:e] + env * source

        elif anomaly_type == "driver_without_thermal_response":
            gain = sev
            perturb_start = s - int(reference_lag) - int(driver_context)
            perturb_end = e - int(reference_lag)
            if perturb_start < 0:
                raise ValueError("Historical electrical perturbation begins before data.")
            plen = perturb_end - perturb_start
            edge = max(2, min(driver_context // 3, plen // 4))
            w = np.ones(plen, dtype=float)
            if edge > 1:
                ramp = np.linspace(0.0, 1.0, edge, endpoint=False)
                w[:edge] = ramp
                w[-edge:] = ramp[::-1]
            gain_curve = (1.0 + gain * w)[:, None]
            raw_driver[perturb_start:perturb_end, 3:6] = (
                original_driver[perturb_start:perturb_end, 3:6] * gain_curve
            )

        elif anomaly_type == "unexplained_thermal_response":
            T[s:e] = original_T[s:e] + sev * env
        else:
            raise ValueError("Unknown anomaly type: %s" % anomaly_type)

        ev.perturb_start = int(perturb_start)
        ev.perturb_end = int(perturb_end)

    out["T"] = T.astype(np.float32)
    out.loc[:, RAW_DRIVER_COLS] = raw_driver.astype(np.float32)
    return out, events


def window_labels_from_events(
    starts: np.ndarray,
    events: Sequence[ControlledEvent],
    H: int,
    min_overlap_fraction: float = 0.5,
) -> np.ndarray:
    required = max(1, int(math.ceil(H * min_overlap_fraction)))
    y = np.zeros(len(starts), dtype=np.int64)
    for i, s in enumerate(starts):
        a, b = int(s), int(s) + H
        for ev in events:
            overlap = max(0, min(b, int(ev.end)) - max(a, int(ev.start)))
            if overlap >= required:
                y[i] = 1
                break
    return y


def binary_episodes(starts: np.ndarray, pred: np.ndarray) -> List[Tuple[int, int]]:
    starts = np.asarray(starts, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    pos = starts[pred == 1]
    if len(pos) == 0:
        return []
    eps = []
    a = b = int(pos[0])
    for x in pos[1:]:
        x = int(x)
        if x == b + 1:
            b = x
        else:
            eps.append((a, b))
            a = b = x
    eps.append((a, b))
    return eps


def event_positive_range(starts: np.ndarray, ev: ControlledEvent, cfg: Config) -> Tuple[int, int]:
    required = max(1, int(math.ceil(cfg.response_horizon * cfg.controlled_min_overlap_fraction)))
    pos = []
    for s in starts:
        a, b = int(s), int(s) + cfg.response_horizon
        overlap = max(0, min(b, int(ev.end)) - max(a, int(ev.start)))
        if overlap >= required:
            pos.append(int(s))
    if not pos:
        raise AssertionError("Controlled event has no positive response window.")
    return min(pos), max(pos)


def controlled_metrics(
    y_true: np.ndarray,
    calibrated_score: np.ndarray,
    raw_score: np.ndarray,
    threshold: float,
    starts: np.ndarray,
    events: Sequence[ControlledEvent],
    cfg: Config,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    calibrated_score = np.asarray(calibrated_score, dtype=float)
    raw_score = np.asarray(raw_score, dtype=float)
    starts = np.asarray(starts, dtype=np.int64)
    pred = (calibrated_score > float(threshold)).astype(np.int64)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    neg = y_true == 0
    pos = y_true == 1
    far = float(np.mean(pred[neg])) if np.any(neg) else float("nan")
    mdr = float(1.0 - np.mean(pred[pos])) if np.any(pos) else float("nan")
    roc = float(roc_auc_score(y_true, raw_score)) if len(np.unique(y_true)) == 2 else float("nan")
    pr = float(average_precision_score(y_true, raw_score)) if len(np.unique(y_true)) == 2 else float("nan")

    pred_eps = binary_episodes(starts, pred)
    gt_ranges = [event_positive_range(starts, ev, cfg) for ev in events]
    matched_gt = set()
    matches = []
    for pi, (pa, pb) in enumerate(pred_eps):
        cand = []
        for gi, (ga, gb) in enumerate(gt_ranges):
            if gi in matched_gt:
                continue
            if not (pb < ga or pa > gb):
                ov = min(pb, gb) - max(pa, ga) + 1
                cand.append((gi, ov))
        if cand:
            cand.sort(key=lambda x: (-x[1], x[0]))
            gi = int(cand[0][0])
            matched_gt.add(gi)
            matches.append((pi, gi))

    etp = len(matches)
    efp = len(pred_eps) - etp
    efn = len(events) - etp
    ep = etp / (etp + efp) if etp + efp else 0.0
    er = etp / (etp + efn) if etp + efn else 0.0
    ef1 = 2 * ep * er / (ep + er) if ep + er else 0.0

    delays = []
    for pi, gi in matches:
        pa, pb = pred_eps[pi]
        ga, gb = gt_ranges[gi]
        first = max(pa, ga)
        if first <= min(pb, gb):
            score_time = first + cfg.response_horizon - 1
            delays.append(float(score_time - int(events[gi].start)))

    eval_minutes = float((int(starts[-1]) + cfg.response_horizon) - int(starts[0]))
    eval_days = max(eval_minutes / 1440.0, 1e-12)
    return {
        "WindowPrecision": float(p),
        "WindowRecall": float(r),
        "WindowF1": float(f1),
        "WindowFAR": far,
        "WindowMDR": mdr,
        "PRAUC": pr,
        "ROCAUC": roc,
        "EventPrecision": float(ep),
        "EventRecall": float(er),
        "EventF1": float(ef1),
        "DetectedEvents": int(etp),
        "MissedEvents": int(efn),
        "FalseAlarmEvents": int(efp),
        "FalseAlarmEventsPerDay": float(efp / eval_days),
        "MeanDetectionDelay_min": float(np.mean(delays)) if delays else float("nan"),
        "MedianDetectionDelay_min": float(np.median(delays)) if delays else float("nan"),
        "NumEvents": int(len(events)),
        "PositiveWindows": int(pos.sum()),
        "NegativeWindows": int(neg.sum()),
        "AnomalyPrevalence": float(np.mean(y_true)),
        "Threshold": float(threshold),
    }


def semantic_protocol_fingerprint(lock: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    fams = {}
    for typ in sorted(manifest["anomaly_families"].keys()):
        f = manifest["anomaly_families"][typ]
        fams[typ] = {
            "severity_values": [float(x) for x in f["severity_values"]],
            "selected_event_count": int(f["selected_event_count"]),
            "events": [
                (
                    int(e["response_start_index"]),
                    int(e["response_end_index_exclusive"]),
                    int(e["dependency_start_index"]),
                    int(e["dependency_end_index_exclusive"]),
                ) for e in f["events"]
            ],
        }
    return {
        "protocol_version": str(lock["protocol_version"]),
        "temperature_csv_sha256": str(lock["temperature_csv_sha256"]),
        "electrical_csv_sha256": str(lock["electrical_csv_sha256"]),
        "merged_rows": int(lock["merged_rows"]),
        "train_end_exclusive": int(lock["train_end_exclusive"]),
        "validation_end_exclusive": int(lock["validation_end_exclusive"]),
        "history_guard_samples": int(lock["history_guard_samples"]),
        "response_horizon_samples": int(lock["response_horizon_samples"]),
        "families": fams,
    }


def sem_hash(x: Dict[str, Any]) -> str:
    b = json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def find_protocol_files(project_root: Path) -> Tuple[Path, Path, Path, str]:
    candidates = []
    for lock_path in project_root.rglob("PROTOCOL_LOCK.json"):
        try:
            rel = lock_path.relative_to(project_root)
        except ValueError:
            continue
        if not rel.parts or not rel.parts[0].startswith("00"):
            continue
        d = lock_path.parent
        mp = d / "CONTROLLED_EVENT_MANIFEST.json"
        ap = d / "PROTOCOL_AUDIT_REPORT.json"
        if mp.exists() and ap.exists():
            lock = json_load(lock_path)
            manifest = json_load(mp)
            audit = json_load(ap)
            if str(lock.get("protocol_version")) != PROTOCOL_VERSION or not bool(lock.get("locked")):
                continue
            actual = sha256_file(mp)
            if actual != str(lock.get("controlled_event_manifest_sha256")):
                raise RuntimeError("Protocol manifest hash mismatch in %s" % d)
            if actual != str(audit.get("controlled_benchmark", {}).get("manifest_sha256")):
                raise RuntimeError("Protocol audit manifest hash mismatch in %s" % d)
            sf = sem_hash(semantic_protocol_fingerprint(lock, manifest))
            candidates.append((lock_path.resolve(), mp.resolve(), ap.resolve(), sf))
    if not candidates:
        raise FileNotFoundError("No complete locked 00 protocol set found.")
    groups = {}
    for x in candidates:
        groups.setdefault(x[3], []).append(x)
    if len(groups) != 1:
        raise RuntimeError("Scientifically different 00 protocol sets found; refusing to guess.")
    eq = list(groups.values())[0]
    eq.sort(key=lambda x: (0 if x[0].parent.name.lower() == "drc_730_protocol_audit_outputs" else 1,
                           len(x[0].parent.relative_to(project_root).parts), str(x[0].parent).lower()))
    chosen = eq[0]
    if len(eq) > 1:
        print("[PROTOCOL] Found %d semantically equivalent copies; using:" % len(eq))
        print("           %s" % chosen[0].parent)
    return chosen


def find_drc_summary(project_root: Path) -> Path:
    preferred = project_root / "01_full_drc_V1_3" / "outputs" / "01_FULL_DRC_10SEED_SUMMARY.json"
    if preferred.exists():
        return preferred.resolve()
    hits = list(project_root.glob("01*/outputs/01_FULL_DRC_10SEED_SUMMARY.json"))
    if len(hits) == 1:
        return hits[0].resolve()
    if not hits:
        raise FileNotFoundError("Frozen 01 FULL ten-seed summary not found.")
    raise RuntimeError("Multiple 01 FULL summaries found; pass a clean project layout.")


# =============================================================================
# Standardized conventional baseline cores
# =============================================================================

def seed_all(seed:int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    try: torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass


def safe_json(x):
    if isinstance(x,dict): return {str(k):safe_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [safe_json(v) for v in x]
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.integer): return int(x)
    if isinstance(x,np.floating):
        v=float(x); return None if not np.isfinite(v) else v
    if isinstance(x,float): return None if not np.isfinite(x) else x
    return x


def mean_std(vals):
    a=np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))],float)
    if len(a)==0: return {"mean":float("nan"),"std":float("nan"),"n":0}
    return {"mean":float(a.mean()),"std":float(a.std(ddof=1)) if len(a)>1 else 0.0,"n":int(len(a))}


def state_copy(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def nparams(model): return int(sum(p.numel() for p in model.parameters()))


@dataclass
class Preproc:
    scaler: MinMaxScaler
    @staticmethod
    def raw(df):
        T=df["T"].to_numpy(float)
        dT=np.zeros_like(T); dT[1:]=T[1:]-T[:-1]
        return np.column_stack([
            T,dT,
            df["U_A"].to_numpy(float),df["U_B"].to_numpy(float),df["U_C"].to_numpy(float),
            df["I_A"].to_numpy(float),df["I_B"].to_numpy(float),df["I_C"].to_numpy(float),
        ])
    @classmethod
    def fit(cls,df,train_end,gross):
        X=cls.raw(df); m=np.asarray(gross[:train_end],bool)
        s=MinMaxScaler().fit(X[:train_end][m])
        return cls(s)
    def transform(self,df): return self.scaler.transform(self.raw(df)).astype(np.float32)


def valid_points(gross,start,end,L):
    g=np.asarray(gross,np.int8); cs=np.r_[0,np.cumsum(g,dtype=np.int64)]
    out=[]
    for t in range(max(start,L),end):
        if cs[t+1]-cs[t-L]==L+1: out.append(t)
    return np.asarray(out,np.int64)


def arrays(X,points,L):
    p=np.asarray(points,np.int64)
    rec_idx=p[:,None]-np.arange(L-1,-1,-1)[None,:]
    hist_idx=p[:,None]-np.arange(L,0,-1)[None,:]
    return X[rec_idx].astype(np.float32),X[hist_idx].astype(np.float32),X[p].astype(np.float32)


def aggregate(points,scores,starts,H,n):
    full=np.full(n,np.nan,float); full[points]=np.asarray(scores,float)
    out=[]
    for s in starts:
        v=full[int(s):int(s)+H]
        if len(v)!=H or not np.all(np.isfinite(v)): raise RuntimeError(f"missing point score @ {s}")
        out.append(float(np.mean(v)))
    return np.asarray(out,float)


def loader(arrs,batch,shuffle,seed):
    ds=TensorDataset(*[torch.from_numpy(np.asarray(a,np.float32)) for a in arrs])
    g=torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,drop_last=False,
                      generator=g if shuffle else None)


@dataclass
class RobustAffineCalibrator:
    center: float
    scale: float

    @classmethod
    def fit(cls, x):
        x=np.asarray(x,float)
        center=float(np.median(x))
        q25=float(np.quantile(x,0.25))
        q75=float(np.quantile(x,0.75))
        scale=q75-q25
        if (not np.isfinite(scale)) or scale < 1e-12:
            mad=float(np.median(np.abs(x-center)))
            scale=1.4826*mad
        if (not np.isfinite(scale)) or scale < 1e-12:
            scale=float(np.std(x))
        if (not np.isfinite(scale)) or scale < 1e-12:
            scale=1.0
        return cls(center=center,scale=float(scale))

    def transform(self,x):
        x=np.asarray(x,float)
        return (x-self.center)/self.scale


@dataclass
class ScoreBundle:
    cal: Any
    threshold: float
    n_cal: int
    n_thr: int


def calibrate(val_raw,q=.99):
    """
    Two-stage chronological validation calibration without ECDF saturation.

    First validation half:
        fit a robust affine score normalizer (median + IQR/MAD fallback).

    Second validation half:
        select the q-th quantile operating threshold.

    Because this transform is strictly affine/monotonic, ROC-AUC and PR-AUC
    preserve the raw-score ranking and no finite empirical-tail ceiling occurs.
    """
    val_raw=np.asarray(val_raw,float)
    cut=len(val_raw)//2
    cal=RobustAffineCalibrator.fit(val_raw[:cut])
    z=cal.transform(val_raw[cut:])
    return ScoreBundle(cal,float(np.quantile(z,q)),cut,len(val_raw)-cut)


class PosEnc(nn.Module):
    def __init__(self,d,maxlen=512):
        super().__init__()
        pe=torch.zeros(maxlen,d); pos=torch.arange(maxlen).float()[:,None]
        div=torch.exp(torch.arange(0,d,2).float()*(-math.log(10000.0)/d))
        pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        self.register_buffer("pe",pe[None],persistent=False)
    def forward(self,x): return x+self.pe[:,:x.size(1)]


class Base:
    name="Base"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y): raise NotImplementedError
    def score(self,rec,hist,y): raise NotImplementedError


class PCA_BASE(Base):
    name="PCA"
    def __init__(self): self.m=PCA(n_components=.95,svd_solver="full")
    def fit(self,tr_rec,*args):
        X=tr_rec.reshape(len(tr_rec),-1); t=time.perf_counter(); self.m.fit(X)
        return {"training_seconds":time.perf_counter()-t,"n_components":int(self.m.n_components_)}
    def score(self,rec,hist,y):
        X=rec.reshape(len(rec),-1); xr=self.m.inverse_transform(self.m.transform(X)).reshape(rec.shape)
        return np.mean((rec[:,-1]-xr[:,-1])**2,axis=1)


class IF_BASE(Base):
    name="IsolationForest"
    def __init__(self,seed):
        self.m=IsolationForest(n_estimators=300,max_samples=2048,contamination="auto",
                               random_state=seed,n_jobs=-1)
    def fit(self,tr_rec,*args):
        X=tr_rec.reshape(len(tr_rec),-1); t=time.perf_counter(); self.m.fit(X)
        return {"training_seconds":time.perf_counter()-t,"n_estimators":300}
    def score(self,rec,hist,y): return -self.m.score_samples(rec.reshape(len(rec),-1))


class TorchBase(Base):
    def __init__(self,seed,device,epochs,patience,batch):
        self.seed=seed; self.device=device; self.epochs=epochs; self.patience=patience; self.batch=batch
    def early(self,train_step,val_step):
        best=float("inf"); state=None; be=-1; bad=0; t=time.perf_counter()
        last_ep=0; stop_reason="epoch_cap"
        for ep in range(1,self.epochs+1):
            last_ep=ep
            train_step(ep); v=float(val_step())
            if v<best-1e-8:
                best=v; state=state_copy(self.model); be=ep; bad=0
            else:
                bad+=1
            if bad>=self.patience:
                stop_reason="early_stopping"
                break
        if state is None: raise RuntimeError(f"{self.name}: no checkpoint")
        self.model.load_state_dict(state); self.model.eval()
        return {
            "training_seconds":time.perf_counter()-t,
            "best_epoch":be,
            "best_validation_loss":best,
            "total_parameters":nparams(self.model),
            "epochs_ran":int(last_ep),
            "max_epochs":int(self.epochs),
            "patience":int(self.patience),
            "stop_reason":stop_reason,
            "hit_epoch_cap":bool(stop_reason=="epoch_cap"),
        }


# ---------------- USAD ----------------
class USADNet(nn.Module):
    def __init__(self,n):
        super().__init__(); h1=max(32,n//2); h2=max(16,n//4); z=min(100,max(16,n//8))
        self.e=nn.Sequential(nn.Linear(n,h1),nn.ReLU(),nn.Linear(h1,h2),nn.ReLU(),nn.Linear(h2,z),nn.ReLU())
        def dec(): return nn.Sequential(nn.Linear(z,h2),nn.ReLU(),nn.Linear(h2,h1),nn.ReLU(),nn.Linear(h1,n),nn.Sigmoid())
        self.d1=dec(); self.d2=dec()
    def forward(self,x):
        z=self.e(x); w1=self.d1(z); w2=self.d2(z); w3=self.d2(self.e(w1)); return w1,w2,w3


class USAD(TorchBase):
    name="USAD"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.L,self.C=tr_rec.shape[1:]; N=self.L*self.C
        self.model=USADNet(N).to(self.device)
        o1=torch.optim.Adam(list(self.model.e.parameters())+list(self.model.d1.parameters()),lr=1e-3)
        o2=torch.optim.Adam(list(self.model.e.parameters())+list(self.model.d2.parameters()),lr=1e-3)
        tr=loader([tr_rec.reshape(len(tr_rec),-1)],self.batch,True,self.seed)
        va=loader([va_rec.reshape(len(va_rec),-1)],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for (x,) in tr:
                x=x.to(self.device)
                o1.zero_grad(); w1,_,w3=self.model(x)
                l=(1/ep)*F.mse_loss(w1,x)+(1-1/ep)*F.mse_loss(w3,x); l.backward(); o1.step()
                o2.zero_grad(); _,w2,w3=self.model(x)
                l=(1/ep)*F.mse_loss(w2,x)-(1-1/ep)*F.mse_loss(w3,x); l.backward(); o2.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in va:
                    x=x.to(self.device); w1,_,w3=self.model(x)
                    z.append(float((.5*F.mse_loss(w1,x)+.5*F.mse_loss(w3,x)).item()))
            return np.mean(z)
        info=self.early(train,val); info["implementation"]="USAD dual-decoder standardized reimplementation"; return info
    def score(self,rec,hist,y):
        X=rec.reshape(len(rec),-1); dl=loader([X],self.batch,False,self.seed); out=[]
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); w1,_,w3=self.model(x)
                e=.5*(x-w1)**2+.5*(x-w3)**2
                out.append(e.view(len(x),self.L,self.C)[:,-1].mean(1).cpu().numpy())
        return np.concatenate(out)


# ---------------- OmniAnomaly (V2 fidelity) ----------------
class PlanarFlow(nn.Module):
    """Planar normalizing-flow transform used in the OmniAnomaly latent path."""
    def __init__(self, zdim: int):
        super().__init__()
        self.u = nn.Parameter(torch.randn(zdim) * 0.02)
        self.w = nn.Parameter(torch.randn(zdim) * 0.02)
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Invertibility-stabilized u-hat (Rezende & Mohamed planar flow).
        wu = torch.dot(self.w, self.u)
        m = -1.0 + F.softplus(wu)
        uhat = self.u + ((m - wu) * self.w / (self.w.pow(2).sum() + 1e-8))
        lin = torch.einsum('...d,d->...', z, self.w) + self.b
        h = torch.tanh(lin)
        z2 = z + h[..., None] * uhat
        psi = (1.0 - h.pow(2))[..., None] * self.w
        det = 1.0 + torch.einsum('...d,d->...', psi, uhat)
        logabsdet = torch.log(torch.abs(det) + 1e-8)
        return z2, logabsdet


class OmniNet(nn.Module):
    """Stochastic recurrent VAE with autoregressive latent prior + planar flows."""
    def __init__(self, C: int, h: int = 64, z: int = 16, nflow: int = 4):
        super().__init__()
        self.zdim = z
        self.gru = nn.GRU(C, h, batch_first=True)
        self.q_mu = nn.Linear(h, z)
        self.q_lv = nn.Linear(h, z)
        self.p_mu = nn.Linear(h, z)
        self.p_lv = nn.Linear(h, z)
        self.flows = nn.ModuleList([PlanarFlow(z) for _ in range(nflow)])
        self.x_mu = nn.Linear(h + z, C)
        self.x_lv = nn.Linear(h + z, C)

    def forward(self, x: torch.Tensor, stochastic: bool = True):
        h, _ = self.gru(x)
        qm = self.q_mu(h)
        qv = torch.clamp(self.q_lv(h), -8.0, 5.0)
        hp = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        pm = self.p_mu(hp)
        pv = torch.clamp(self.p_lv(hp), -8.0, 5.0)
        eps = torch.randn_like(qm) if stochastic else torch.zeros_like(qm)
        z0 = qm + eps * torch.exp(0.5 * qv)
        zk = z0
        logdet = torch.zeros_like(z0[..., 0])
        for flow in self.flows:
            zk, ld = flow(zk)
            logdet = logdet + ld
        d = torch.cat([h, zk], dim=-1)
        xm = self.x_mu(d)
        xv = torch.clamp(self.x_lv(d), -8.0, 5.0)
        return xm, xv, qm, qv, pm, pv, z0, zk, logdet


class Omni(TorchBase):
    name = "OmniAnomaly"

    @staticmethod
    def gaussian_nll(x, m, lv):
        return 0.5 * (math.log(2.0 * math.pi) + lv + (x - m).pow(2) / torch.exp(lv))

    @staticmethod
    def gaussian_logprob(z, m, lv):
        return -0.5 * (math.log(2.0 * math.pi) + lv + (z - m).pow(2) / torch.exp(lv)).sum(-1)

    def fit(self, tr_rec, tr_hist, tr_y, va_rec, va_hist, va_y):
        seed_all(self.seed)
        self.model = OmniNet(tr_rec.shape[2], h=64, z=16, nflow=4).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        tr = loader([tr_rec], self.batch, True, self.seed)
        va = loader([va_rec], self.batch, False, self.seed)
        beta = 0.01

        def loss(x, stochastic):
            xm, xv, qm, qv, pm, pv, z0, zk, logdet = self.model(x, stochastic)
            nll = self.gaussian_nll(x, xm, xv).mean()
            logq0 = self.gaussian_logprob(z0, qm, qv)
            logpk = self.gaussian_logprob(zk, pm, pv)
            kl_flow = (logq0 - logdet - logpk).mean()
            return nll + beta * kl_flow

        def train(ep):
            self.model.train()
            for (x,) in tr:
                x = x.to(self.device)
                opt.zero_grad()
                l = loss(x, True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()

        def val():
            self.model.eval(); vals = []
            with torch.no_grad():
                for (x,) in va:
                    vals.append(float(loss(x.to(self.device), False).item()))
            return float(np.mean(vals))

        info = self.early(train, val)
        info["implementation"] = "GRU stochastic VAE + autoregressive latent prior + 4 planar normalizing flows + Gaussian reconstruction probability"
        info["implementation_fidelity"] = "V2 fidelity correction; mechanism-aligned to OmniAnomaly official/paper design"
        return info

    def score(self, rec, hist, y):
        dl = loader([rec], self.batch, False, self.seed); out = []
        self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x = x.to(self.device)
                xm, xv, *_ = self.model(x, False)
                nll = self.gaussian_nll(x, xm, xv)
                out.append(nll[:, -1].mean(1).cpu().numpy())
        return np.concatenate(out)


# ---------------- MTAD-GAT ----------------
class MTADNet(nn.Module):
    def __init__(self,C,L,d=32,h=64):
        super().__init__(); self.conv=nn.Conv1d(C,C,7,padding=3)
        self.fi=nn.Linear(L,d); self.fa=nn.MultiheadAttention(d,4,batch_first=True); self.fo=nn.Linear(d,L)
        self.ti=nn.Linear(C,d); self.ta=nn.MultiheadAttention(d,4,batch_first=True); self.time_out=nn.Linear(d,C)
        self.g=nn.GRU(3*C,h,batch_first=True); self.pred=nn.Linear(h,C); self.rec=nn.Linear(h,C)
    def forward(self,x):
        c=self.conv(x.transpose(1,2)).transpose(1,2)
        f=self.fi(c.transpose(1,2)); f,_=self.fa(f,f,f,need_weights=False); f=self.fo(f).transpose(1,2)
        t=self.ti(c); t,_=self.ta(t,t,t,need_weights=False); t=self.time_out(t)
        h,_=self.g(torch.cat([c,f,t],-1)); return self.pred(h[:,-1]),self.rec(h)


class MTAD(TorchBase):
    name="MTAD-GAT"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=MTADNet(tr_hist.shape[2],tr_hist.shape[1]).to(self.device)
        opt=torch.optim.Adam(self.model.parameters(),lr=1e-3,weight_decay=1e-5)
        tr=loader([tr_hist,tr_y],self.batch,True,self.seed); va=loader([va_hist,va_y],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for h,y in tr:
                h,y=h.to(self.device),y.to(self.device); opt.zero_grad(); p,r=self.model(h)
                l=F.mse_loss(p,y)+.5*F.mse_loss(r,h); l.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),1); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for h,y in va:
                    h,y=h.to(self.device),y.to(self.device); p,r=self.model(h)
                    z.append(float((F.mse_loss(p,y)+.5*F.mse_loss(r,h)).item()))
            return np.mean(z)
        info=self.early(train,val); info["implementation"]="Conv1D + feature/time attention + GRU + forecasting/reconstruction"; return info
    def score(self,rec,hist,y):
        dl=loader([hist,y],self.batch,False,self.seed); out=[]
        with torch.no_grad():
            for h,yy in dl:
                p,_=self.model(h.to(self.device)); yy=yy.to(self.device)
                out.append(((p-yy)**2).mean(1).cpu().numpy())
        return np.concatenate(out)


# ---------------- InterFusion ----------------
class IFusionNet(nn.Module):
    def __init__(self,C,zi=16,zt=16,h=64):
        super().__init__(); self.a=nn.Sequential(nn.Linear(C,32),nn.ReLU())
        self.im=nn.Linear(32,zi); self.iv=nn.Linear(32,zi); self.g=nn.GRU(zi,h,batch_first=True)
        self.tm=nn.Linear(h,zt); self.tv=nn.Linear(h,zt)
        self.dec=nn.Sequential(nn.Linear(zi+zt,64),nn.ReLU(),nn.Linear(64,C),nn.Sigmoid())
    def smp(self,m,v,st): return m+(torch.randn_like(m)*torch.exp(.5*v) if st else 0)
    def forward(self,x,st=True):
        a=self.a(x); im=self.im(a); iv=torch.clamp(self.iv(a),-8,5); zi=self.smp(im,iv,st)
        h,_=self.g(zi); tm=self.tm(h); tv=torch.clamp(self.tv(h),-8,5); zt=self.smp(tm,tv,st)
        return self.dec(torch.cat([zi,zt],-1)),im,iv,tm,tv


class InterFusion(TorchBase):
    name="InterFusion"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=IFusionNet(tr_rec.shape[2]).to(self.device)
        opt=torch.optim.Adam(self.model.parameters(),lr=1e-3)
        tr=loader([tr_rec],self.batch,True,self.seed); va=loader([va_rec],self.batch,False,self.seed)
        def loss(x,st):
            r,im,iv,tm,tv=self.model(x,st); rec=F.mse_loss(r,x)
            ki=-.5*torch.mean(1+iv-im.pow(2)-iv.exp()); kt=-.5*torch.mean(1+tv-tm.pow(2)-tv.exp())
            return rec+.005*(ki+kt)
        def train(ep):
            self.model.train()
            for (x,) in tr:
                x=x.to(self.device); opt.zero_grad(); l=loss(x,True); l.backward(); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in va: z.append(float(loss(x.to(self.device),False).item()))
            return np.mean(z)
        info=self.early(train,val); info["implementation"]="hierarchical inter-metric/temporal VAE standardized InterFusion core"; return info
    def score(self,rec,hist,y):
        dl=loader([rec],self.batch,False,self.seed); out=[]
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); r,*_=self.model(x,False)
                out.append(((r[:,-1]-x[:,-1])**2).mean(1).cpu().numpy())
        return np.concatenate(out)


# ---------------- GDN (V2 fidelity) ----------------
class GDNNet(nn.Module):
    def __init__(self, C, L, d=32, k=4):
        super().__init__(); self.C=C; self.k=min(k,C-1); self.hp=nn.Linear(L,d)
        self.emb=nn.Parameter(torch.randn(C,d)*.1); self.q=nn.Linear(d,d,bias=False)
        self.kp=nn.Linear(d,d,bias=False); self.v=nn.Linear(d,d,bias=False)
        self.head=nn.Sequential(nn.Linear(2*d,d),nn.ReLU(),nn.Linear(d,1))
        # Included in state_dict so model_final.pt is sufficient for score reproduction.
        self.register_buffer("score_center", torch.zeros(C))
        self.register_buffer("score_scale", torch.ones(C))

    def forward(self,hist):
        node=self.hp(hist.transpose(1,2))+self.emb[None]
        e=F.normalize(self.emb,dim=-1); sim=e@e.T-torch.eye(self.C,device=e.device)*1e9
        ids=torch.topk(sim,self.k,dim=-1).indices; mask=torch.zeros_like(sim,dtype=torch.bool); mask.scatter_(1,ids,True)
        q,k,v=self.q(node),self.kp(node),self.v(node)
        a=(q@k.transpose(-1,-2))/math.sqrt(q.size(-1)); a=a.masked_fill(~mask[None],-1e9)
        agg=torch.softmax(a,-1)@v
        return self.head(torch.cat([node,agg],-1)).squeeze(-1)


class GDN(TorchBase):
    name="GDN"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=GDNNet(tr_hist.shape[2],tr_hist.shape[1]).to(self.device)
        opt=torch.optim.Adam(self.model.parameters(),lr=1e-3)
        tr=loader([tr_hist,tr_y],self.batch,True,self.seed); va=loader([va_hist,va_y],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for h,y in tr:
                h,y=h.to(self.device),y.to(self.device); opt.zero_grad()
                l=F.mse_loss(self.model(h),y); l.backward(); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for h,y in va: z.append(float(F.mse_loss(self.model(h.to(self.device)),y.to(self.device)).item()))
            return np.mean(z)
        info=self.early(train,val)
        pred=self._pred(tr_hist); resid=np.abs(tr_y-pred)
        c=np.median(resid,0); q1=np.quantile(resid,.25,0); q3=np.quantile(resid,.75,0)
        sc=np.where(q3-q1<1e-6,1.0,q3-q1)
        with torch.no_grad():
            self.model.score_center.copy_(torch.from_numpy(c.astype(np.float32)).to(self.device))
            self.model.score_scale.copy_(torch.from_numpy(sc.astype(np.float32)).to(self.device))
        info["implementation"]="learned sensor embeddings + top-k graph attention forecasting + robust per-sensor error normalization + top-1 aggregation + causal 4-point smoothing"
        info["implementation_fidelity"]="V2 score correction aligned to official GDN evaluation logic"
        return info
    def _pred(self,h):
        dl=loader([h],self.batch,False,self.seed); o=[]
        self.model.eval()
        with torch.no_grad():
            for (x,) in dl: o.append(self.model(x.to(self.device)).cpu().numpy())
        return np.concatenate(o)
    @staticmethod
    def _causal_smooth(x, width=4):
        x=np.asarray(x,float); out=np.empty_like(x)
        cs=np.r_[0.0,np.cumsum(x)]
        for i in range(len(x)):
            a=max(0,i-width+1); out[i]=(cs[i+1]-cs[a])/(i-a+1)
        return out
    def score(self,rec,hist,y):
        p=self._pred(hist)
        c=self.model.score_center.detach().cpu().numpy(); sc=self.model.score_scale.detach().cpu().numpy()
        d=np.abs(y-p); z=np.maximum((d-c[None])/(np.abs(sc[None])+1e-2),0.0)
        # Official GDN evaluation uses top-k sensor error aggregation (topk=1) and 4-point smoothing.
        raw=np.max(z,axis=1)
        return self._causal_smooth(raw,4)


# ---------------- TranAD (V2 fidelity) ----------------
class TranNet(nn.Module):
    """TranAD-style two-phase encoder/decoder with self conditioning."""
    def __init__(self,C,window=10):
        super().__init__(); self.C=C; self.window=window; dm=2*C
        self.pos=PosEnc(dm,maxlen=max(32,window+4))
        nhead=C if dm % C == 0 else 1
        enc=nn.TransformerEncoderLayer(dm,nhead,16,0.1,batch_first=True,activation="relu")
        self.encoder=nn.TransformerEncoder(enc,1)
        d1=nn.TransformerDecoderLayer(dm,nhead,16,0.1,batch_first=True,activation="relu")
        d2=nn.TransformerDecoderLayer(dm,nhead,16,0.1,batch_first=True,activation="relu")
        self.dec1=nn.TransformerDecoder(d1,1); self.dec2=nn.TransformerDecoder(d2,1)
        self.fcn=nn.Sequential(nn.Linear(dm,C),nn.Sigmoid())

    def encode(self,src,c,tgt):
        z=torch.cat([src,c],dim=-1)*math.sqrt(float(self.C))
        mem=self.encoder(self.pos(z))
        return torch.cat([tgt,tgt],dim=-1),mem

    def forward(self,x):
        src=x[:,-self.window:]
        tgt=src[:,-1:]
        c=torch.zeros_like(src)
        t,mem=self.encode(src,c,tgt); x1=self.fcn(self.dec1(t,mem))
        c=(x1-src).pow(2)
        t,mem=self.encode(src,c,tgt); x2=self.fcn(self.dec2(t,mem))
        return x1,x2,tgt


class TranAD(TorchBase):
    name="TranAD"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=TranNet(tr_rec.shape[2],window=min(10,tr_rec.shape[1])).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=1e-4,weight_decay=1e-5)
        tr=loader([tr_rec],self.batch,True,self.seed); va=loader([va_rec],self.batch,False,self.seed)
        def train(ep):
            self.model.train(); n=float(ep)
            for (x,) in tr:
                x=x.to(self.device); opt.zero_grad(); x1,x2,tgt=self.model(x)
                l=(1.0/n)*F.mse_loss(x1,tgt)+(1.0-1.0/n)*F.mse_loss(x2,tgt)
                l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in va:
                    x=x.to(self.device); _,x2,tgt=self.model(x); z.append(float(F.mse_loss(x2,tgt).item()))
            return np.mean(z)
        info=self.early(train,val)
        info["implementation"]="official-style TranAD 10-step Transformer encoder + two decoders + phase-2 self conditioning + epoch-weighted two-phase objective"
        info["implementation_fidelity"]="V2 fidelity correction aligned to official TranAD src/models.py and training rule"
        return info
    def score(self,rec,hist,y):
        dl=loader([rec],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); _,x2,tgt=self.model(x); o.append(((x2-tgt).pow(2).mean(-1)[:,0]).cpu().numpy())
        return np.concatenate(o)


# ---------------- DCdetector (V2 fidelity) ----------------
def _dc_kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    p=torch.clamp(p,1e-6,1.0); q=torch.clamp(q,1e-6,1.0)
    return (p*(torch.log(p)-torch.log(q))).sum(-1).mean(1)  # [B,L]


class DCDualScale(nn.Module):
    """Channel-independent patch branch + point branch, returned as point-level associations."""
    def __init__(self,C,L,patch,d=32,heads=4):
        super().__init__(); self.C=C; self.L=L; self.patch=patch; self.d=d; self.heads=heads
        self.patch_proj=nn.Linear(patch,d)
        self.patch_attn=nn.MultiheadAttention(d,heads,batch_first=True)
        self.point_proj=nn.Linear(C,d)
        self.point_attn=nn.MultiheadAttention(d,heads,batch_first=True)

    def forward(self,x):
        B,L,C=x.shape; p=self.patch
        pad=(p-L%p)%p
        xp=F.pad(x.transpose(1,2),(0,pad),mode='replicate') if pad else x.transpose(1,2)
        Lp=xp.size(-1); N=Lp//p
        tok=xp.reshape(B*C,N,p)
        tok=self.patch_proj(tok)
        _,aw=self.patch_attn(tok,tok,tok,need_weights=True,average_attn_weights=False) # BC,H,N,N
        aw=aw.reshape(B,C,self.heads,N,N).mean(1)
        series=aw.repeat_interleave(p,2).repeat_interleave(p,3)[:,:,:L,:L]
        series=series/(series.sum(-1,keepdim=True)+1e-8)
        pt=self.point_proj(x)
        _,prior=self.point_attn(pt,pt,pt,need_weights=True,average_attn_weights=False)
        prior=prior/(prior.sum(-1,keepdim=True)+1e-8)
        return series,prior


class DCNet(nn.Module):
    def __init__(self,C,L,patch_sizes=(5,10,15),d=32,heads=4):
        super().__init__(); self.scales=nn.ModuleList([DCDualScale(C,L,p,d,heads) for p in patch_sizes if p<=L])
    def forward(self,x):
        series=[]; prior=[]
        for m in self.scales:
            s,p=m(x); series.append(s); prior.append(p)
        return series,prior


class DCdetector(TorchBase):
    name="DCdetector"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=DCNet(tr_rec.shape[2],tr_rec.shape[1]).to(self.device)
        opt=torch.optim.Adam(self.model.parameters(),lr=1e-4)
        tr=loader([tr_rec],self.batch,True,self.seed); va=loader([va_rec],self.batch,False,self.seed)
        def discrepancy(x):
            series,prior=self.model(x); sl=0.0; pl=0.0
            for s,p in zip(series,prior):
                sl=sl+_dc_kl(s,p.detach())+_dc_kl(p.detach(),s)
                pl=pl+_dc_kl(p,s.detach())+_dc_kl(s.detach(),p)
            return sl/len(series),pl/len(series)
        def train(ep):
            self.model.train()
            for (x,) in tr:
                x=x.to(self.device); opt.zero_grad(); sl,pl=discrepancy(x)
                # Official DCdetector optimizes the opposing dual-attention discrepancy without reconstruction.
                loss=(pl-sl).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in va:
                    sl,pl=discrepancy(x.to(self.device)); z.append(float((pl-sl).mean().item()))
            return np.mean(z)
        info=self.early(train,val)
        info["implementation"]="multi-scale channel-independent patch attention + asymmetric point attention + pure contrastive KL discrepancy"
        info["implementation_fidelity"]="V2 fidelity correction aligned to DCdetector official dual-attention/pure-contrastive mechanism"
        return info
    def score(self,rec,hist,y):
        dl=loader([rec],self.batch,False,self.seed); out=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); series,prior=self.model(x); sl=0.0; pl=0.0
                for s,p in zip(series,prior):
                    sl=sl+_dc_kl(s,p.detach()); pl=pl+_dc_kl(p,s.detach())
                energy=torch.softmax(-50.0*(sl+pl)/len(series),dim=-1)
                out.append(energy[:,-1].cpu().numpy())
        return np.concatenate(out)


# ---------------- TimesNet (V2 fidelity) ----------------
class Inception2D(nn.Module):
    def __init__(self,din,dout):
        super().__init__(); self.convs=nn.ModuleList([
            nn.Conv2d(din,dout,kernel_size=k,padding=k//2) for k in (1,3,5)
        ])
    def forward(self,x):
        return torch.stack([c(x) for c in self.convs],dim=-1).mean(-1)


def _fft_period(x: torch.Tensor, k: int):
    xf=torch.fft.rfft(x,dim=1); freq=torch.abs(xf).mean(0).mean(-1).clone(); freq[0]=0
    kk=min(k,max(1,len(freq)-1)); idx=torch.topk(freq,kk).indices
    periods=torch.clamp(x.size(1)//idx,min=1)
    weight=torch.abs(xf).mean(-1)[:,idx]
    return periods,weight


class TimesBlock(nn.Module):
    def __init__(self,d,top_k=3):
        super().__init__(); self.top_k=top_k
        self.conv=nn.Sequential(Inception2D(d,2*d),nn.GELU(),Inception2D(2*d,d))
    def forward(self,x):
        B,T,D=x.shape; periods,w=_fft_period(x,self.top_k); vals=[]
        for p in periods.tolist():
            length=int(math.ceil(T/p)*p); z=x
            if length>T: z=torch.cat([x,torch.zeros(B,length-T,D,device=x.device,dtype=x.dtype)],1)
            z=z.reshape(B,length//p,p,D).permute(0,3,1,2)
            z=self.conv(z).permute(0,2,3,1).reshape(B,length,D)[:,:T]
            vals.append(z)
        stack=torch.stack(vals,dim=-1); ww=torch.softmax(w,dim=1)[:,None,None,:]
        return x+(stack*ww).sum(-1)


class TimesNetM(nn.Module):
    def __init__(self,C,d=32,layers=2,top_k=3):
        super().__init__(); self.inp=nn.Linear(C,d); self.blocks=nn.ModuleList([TimesBlock(d,top_k) for _ in range(layers)])
        self.norm=nn.LayerNorm(d); self.out=nn.Linear(d,C)
    def forward(self,x):
        mean=x.mean(1,keepdim=True).detach(); std=torch.sqrt(torch.var(x,dim=1,keepdim=True,unbiased=False)+1e-5)
        z=(x-mean)/std; z=self.inp(z)
        for b in self.blocks: z=self.norm(b(z))
        y=self.out(z); return y*std+mean


class TimesNet(TorchBase):
    name="TimesNet"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=TimesNetM(tr_rec.shape[2],d=32,layers=2,top_k=3).to(self.device)
        info=train_recon(self,tr_rec,va_rec,1e-3,"TimesNet FFT period discovery + 1D-to-2D reshape + Inception 2D temporal-variation modeling")
        info["implementation_fidelity"]="V2 fidelity correction aligned to official TimesBlock anomaly-detection architecture"
        return info
    def score(self,rec,hist,y): return recon_score(self,rec)


# ---------------- MEMTO ----------------
class MEMNet(nn.Module):
    def __init__(self,C,d=64,M=20):
        super().__init__(); self.inp=nn.Linear(C,d); self.pos=PosEnc(d)
        l=nn.TransformerEncoderLayer(d,4,128,.1,batch_first=True,activation="gelu")
        self.enc=nn.TransformerEncoder(l,2); self.mem=nn.Parameter(torch.randn(M,d)*.05)
        self.dec=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,C),nn.Sigmoid())
    def encode(self,x): return self.enc(self.pos(self.inp(x)))
    def forward(self,x):
        h=self.encode(x); hn=F.normalize(h,-1); mn=F.normalize(self.mem,-1)
        a=torch.softmax((hn@mn.T)*5,-1); r=a@self.mem; xr=self.dec(torch.cat([h,r],-1))
        dist=torch.cdist(h,self.mem[None].expand(h.size(0),-1,-1)).min(-1).values
        return xr,dist


class MEMTO(TorchBase):
    name="MEMTO"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=MEMNet(tr_rec.shape[2]).to(self.device)
        # initialize memory from random untrained encoder latent train points; then jointly optimize.
        with torch.no_grad():
            sample=torch.from_numpy(tr_rec[:min(5000,len(tr_rec))]).to(self.device)
            h=self.model.encode(sample)[:,-1].cpu().numpy()
        km=KMeans(n_clusters=self.model.mem.shape[0],random_state=self.seed,n_init=10).fit(h)
        with torch.no_grad(): self.model.mem.copy_(torch.from_numpy(km.cluster_centers_.astype(np.float32)).to(self.device))
        opt=torch.optim.AdamW(self.model.parameters(),lr=2e-4)
        tr=loader([tr_rec],self.batch,True,self.seed); va=loader([va_rec],self.batch,False,self.seed)
        def loss(x):
            r,d=self.model(x); return F.mse_loss(r,x)+.01*d.mean()
        def train(ep):
            self.model.train()
            for (x,) in tr:
                x=x.to(self.device); opt.zero_grad(); l=loss(x); l.backward(); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in va: z.append(float(loss(x.to(self.device)).item()))
            return np.mean(z)
        info=self.early(train,val); info["implementation"]="memory-guided Transformer + KMeans memory standardized MEMTO core"; return info
    def score(self,rec,hist,y):
        dl=loader([rec],self.batch,False,self.seed); o=[]
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); r,d=self.model(x)
                s=.7*((r[:,-1]-x[:,-1])**2).mean(1)+.3*d[:,-1]; o.append(s.cpu().numpy())
        return np.concatenate(o)


# ---------------- CATCH (V2 fidelity) ----------------
class CATCHM(nn.Module):
    """Frequency patching + patch-wise channel mask generator + masked channel fusion."""
    def __init__(self,C,L,p=4,d=64,heads=4):
        super().__init__(); self.C=C; self.L=L; self.p=p; self.d=d; self.nf=L//2+1; self.np=math.ceil(self.nf/p); self.pad=self.np*p
        self.embed=nn.Linear(2*p,d)
        self.mask_q=nn.Linear(d,d,bias=False); self.mask_k=nn.Linear(d,d,bias=False)
        self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False); self.v=nn.Linear(d,d,bias=False)
        self.out=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,2*p))
        self.heads=heads

    def mask_parameters(self):
        return list(self.mask_q.parameters())+list(self.mask_k.parameters())

    def main_parameters(self):
        mask_ids={id(p) for p in self.mask_parameters()}; return [p for p in self.parameters() if id(p) not in mask_ids]

    def _tokens(self,x):
        B,L,C=x.shape; s=torch.fft.rfft(x,dim=1); ri=torch.stack([s.real,s.imag],-1)
        if self.pad>self.nf: ri=torch.cat([ri,torch.zeros(B,self.pad-self.nf,C,2,device=x.device,dtype=x.dtype)],1)
        q=ri.reshape(B,self.np,self.p,C,2).permute(0,1,3,2,4).reshape(B,self.np,C,2*self.p)
        return self.embed(q)

    def forward(self,x,detach_mask=False,return_aux=False):
        B,L,C=x.shape; t=self._tokens(x) # B,P,C,D
        mq=F.normalize(self.mask_q(t),dim=-1); mk=F.normalize(self.mask_k(t),dim=-1)
        mlog=(mq@mk.transpose(-1,-2))/math.sqrt(self.d)
        mask=torch.sigmoid(4.0*mlog)
        eye=torch.eye(C,device=x.device)[None,None]
        mask=torch.maximum(mask,eye)
        use_mask=mask.detach() if detach_mask else mask
        q,k,v=self.q(t),self.k(t),self.v(t)
        logits=(q@k.transpose(-1,-2))/math.sqrt(self.d)+torch.log(use_mask+1e-6)
        att=torch.softmax(logits,dim=-1); fused=att@v+t
        z=self.out(fused).reshape(B,self.np,C,self.p,2).permute(0,1,3,2,4).reshape(B,self.pad,C,2)[:,:self.nf]
        sh=torch.complex(z[...,0],z[...,1]); rec=torch.fft.irfft(sh,n=L,dim=1)
        if not return_aux: return rec
        sim=(F.normalize(t,dim=-1)@F.normalize(t,dim=-1).transpose(-1,-2))
        # Auxiliary objective makes the learned patch-wise mask agree with latent channel similarity,
        # while avoiding the trivial all-one mask.
        target=((sim.detach()+1.0)/2.0).clamp(0,1)
        aux=F.binary_cross_entropy(mask.clamp(1e-5,1-1e-5),target)+0.01*mask.mean()
        return rec,aux,mask


class CATCH(TorchBase):
    name="CATCH"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=CATCHM(tr_rec.shape[2],tr_rec.shape[1],p=4,d=64,heads=4).to(self.device)
        opt_main=torch.optim.AdamW(self.model.main_parameters(),lr=1e-3,weight_decay=1e-5)
        opt_mask=torch.optim.Adam(self.model.mask_parameters(),lr=1e-4)
        tr=loader([tr_rec],self.batch,True,self.seed); va=loader([va_rec],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for (x,) in tr:
                x=x.to(self.device)
                # inner/main reconstruction step: mask frozen
                opt_main.zero_grad(); rec=self.model(x,detach_mask=True); l=F.mse_loss(rec,x); l.backward(); opt_main.step()
                # outer/mask step: patch-wise mask generator optimized with reconstruction + auxiliary channel structure
                opt_mask.zero_grad(); rec,aux,_=self.model(x,detach_mask=False,return_aux=True); ml=F.mse_loss(rec,x)+0.01*aux; ml.backward(); opt_mask.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in va:
                    x=x.to(self.device); rec=self.model(x); z.append(float(F.mse_loss(rec,x).item()))
            return np.mean(z)
        info=self.early(train,val)
        info["implementation"]="frequency patching + patch-wise channel mask generator + masked channel attention + alternating main/mask optimization"
        info["implementation_fidelity"]="V2 fidelity correction aligned to CATCH CFM and bi-level optimization concepts"
        return info
    def score(self,rec,hist,y): return recon_score(self,rec)


def train_recon(obj,tr_rec,va_rec,lr,note):
    opt=torch.optim.Adam(obj.model.parameters(),lr=lr,weight_decay=1e-5)
    tr=loader([tr_rec],obj.batch,True,obj.seed); va=loader([va_rec],obj.batch,False,obj.seed)
    def train(ep):
        obj.model.train()
        for (x,) in tr:
            x=x.to(obj.device); opt.zero_grad(); r=obj.model(x); l=F.mse_loss(r,x); l.backward(); opt.step()
    def val():
        obj.model.eval(); z=[]
        with torch.no_grad():
            for (x,) in va:
                x=x.to(obj.device); z.append(float(F.mse_loss(obj.model(x),x).item()))
        return np.mean(z)
    info=obj.early(train,val); info["implementation"]=note; return info


def recon_score(obj,rec):
    dl=loader([rec],obj.batch,False,obj.seed); o=[]
    obj.model.eval()
    with torch.no_grad():
        for (x,) in dl:
            x=x.to(obj.device); r=obj.model(x); o.append(((r[:,-1]-x[:,-1])**2).mean(1).cpu().numpy())
    return np.concatenate(o)


def factory(name,seed,device,args):
    common=(seed,device,args.deep_epochs,args.patience,args.batch_size)
    if name=="PCA": return PCA_BASE()
    if name=="IsolationForest": return IF_BASE(seed)
    if name=="USAD": return USAD(*common)
    if name=="OmniAnomaly": return Omni(*common)
    if name=="MTAD-GAT": return MTAD(*common)
    if name=="InterFusion": return InterFusion(*common)
    if name=="GDN": return GDN(*common)
    if name=="TranAD": return TranAD(*common)
    if name=="DCdetector": return DCdetector(*common)
    if name=="TimesNet": return TimesNet(*common)
    if name=="MEMTO": return MEMTO(*common)
    if name=="CATCH": return CATCH(*common)
    raise ValueError(name)



# =============================================================================
# Additional delay-aware / asynchronous baselines
# =============================================================================

class TSTransNet(nn.Module):
    """Paper-aligned temporal-spatial Transformer with channel-independent patches."""
    def __init__(self, C: int, L: int, d: int = 48, patch_sizes: Tuple[int, ...] = (5, 15)):
        super().__init__()
        self.C, self.L = C, L
        self.patch_sizes = patch_sizes
        self.emb = nn.ModuleList([nn.Linear(p, d) for p in patch_sizes])
        self.temporal = nn.ModuleList()
        self.spatial = nn.ModuleList()
        self.dec = nn.ModuleList([nn.Linear(d, p) for p in patch_sizes])
        for _ in patch_sizes:
            tl = nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, activation="gelu")
            sl = nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, activation="gelu")
            self.temporal.append(nn.TransformerEncoder(tl, 1))
            self.spatial.append(nn.TransformerEncoder(sl, 1))

    def _one_scale(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        B, L, C = x.shape
        p = self.patch_sizes[idx]
        npatch = int(math.ceil(L / p))
        pad = npatch * p - L
        if pad:
            xp = F.pad(x.transpose(1, 2), (pad, 0)).transpose(1, 2)
        else:
            xp = x
        # [B,C,P,p]
        z = xp.transpose(1, 2).reshape(B, C, npatch, p)
        z = self.emb[idx](z)
        # temporal attention separately for each channel
        zt = z.reshape(B * C, npatch, -1)
        zt = self.temporal[idx](zt).reshape(B, C, npatch, -1)
        # spatial attention separately at each patch time
        zs = zt.permute(0, 2, 1, 3).reshape(B * npatch, C, -1)
        zs = self.spatial[idx](zs).reshape(B, npatch, C, -1).permute(0, 2, 1, 3)
        y = self.dec[idx](zs).reshape(B, C, npatch * p).transpose(1, 2)
        if pad:
            y = y[:, pad:]
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ys = [self._one_scale(x, i) for i in range(len(self.patch_sizes))]
        return torch.stack(ys, dim=0).mean(0)


class TSTrans(TorchBase):
    name = "TS-Trans"
    def fit(self, tr_rec, tr_hist, tr_y, va_rec, va_hist, va_y):
        seed_all(self.seed)
        self.model = TSTransNet(tr_rec.shape[2], tr_rec.shape[1]).to(self.device)
        info = train_recon(self, tr_rec, va_rec, 5e-4,
            "channel-independent patch embedding + temporal-then-spatial Transformer + multi-scale reconstruction")
        info["implementation_fidelity"] = "paper-aligned clean-room reimplementation; no public author code located"
        return info
    def score(self, rec, hist, y):
        return recon_score(self, rec)


class MonotoneWarp(nn.Module):
    """Learned monotone time reparameterization (diffeomorphic-style WAT surrogate)."""
    def __init__(self,C):
        super().__init__(); self.vel=nn.Sequential(nn.Conv1d(C,32,5,padding=2),nn.GELU(),nn.Conv1d(32,1,3,padding=1))
    def forward(self,x):
        B,L,C=x.shape
        inc=F.softplus(self.vel(x.transpose(1,2)).squeeze(1))+1e-3
        phi=torch.cumsum(inc,dim=1); phi=(phi-phi[:,:1])/(phi[:,-1:]-phi[:,:1]+1e-6)
        gx=2.0*phi-1.0; gy=torch.zeros_like(gx)
        grid=torch.stack([gx,gy],dim=-1)[:,None,:,:]
        src=x.transpose(1,2)[:,:,None,:]
        warped=F.grid_sample(src,grid,mode='bilinear',padding_mode='border',align_corners=True).squeeze(2).transpose(1,2)
        dphi=phi[:,1:]-phi[:,:-1]
        reg=((dphi-dphi.mean(1,keepdim=True))**2).mean()
        return warped,reg


class WarpGraphNet(nn.Module):
    """WAT front-end + learned inter-variable graph + joint prediction/reconstruction."""
    def __init__(self,C,L,d=48):
        super().__init__(); self.C=C; self.L=L; self.warp=MonotoneWarp(C)
        self.node=nn.Linear(L,d); self.emb=nn.Parameter(torch.randn(C,d)*0.05)
        self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False); self.v=nn.Linear(d,d,bias=False)
        self.pred=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1))
        self.recon=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,L))
    def forward(self,hist):
        aligned,wreg=self.warp(hist)
        n=self.node(aligned.transpose(1,2))+self.emb[None]
        a=torch.softmax((self.q(n)@self.k(n).transpose(-1,-2))/math.sqrt(n.size(-1)),dim=-1)
        g=a@self.v(n); h=torch.cat([n,g],dim=-1)
        pred=self.pred(h).squeeze(-1); rec=self.recon(h).transpose(1,2)
        return pred,rec,wreg,a


class WRADMts(TorchBase):
    name="WRADMts"
    def fit(self,tr_rec,tr_hist,tr_y,va_rec,va_hist,va_y):
        seed_all(self.seed); self.model=WarpGraphNet(tr_hist.shape[2],tr_hist.shape[1]).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=5e-4,weight_decay=1e-5)
        tr=loader([tr_hist,tr_y],self.batch,True,self.seed); va=loader([va_hist,va_y],self.batch,False,self.seed)
        def loss(h,y):
            pred,rec,wreg,a=self.model(h)
            sparse=a.abs().mean()
            return F.mse_loss(pred,y)+0.5*F.mse_loss(rec,h)+0.02*wreg+1e-3*sparse
        def train(ep):
            self.model.train()
            for h,y in tr:
                h,y=h.to(self.device),y.to(self.device); opt.zero_grad(); l=loss(h,y); l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for h,y in va: z.append(float(loss(h.to(self.device),y.to(self.device)).item()))
            return np.mean(z)
        info=self.early(train,val)
        info["implementation"]="learned monotone Warp Aligning Temporal Transformation + graph dependency module + joint forecasting/reconstruction"
        info["implementation_fidelity"]="V2 fidelity correction aligned to official WRADMts WAT + graph-learning modules"
        return info
    def score(self,rec,hist,y):
        dl=loader([hist,y],self.batch,False,self.seed); out=[]; self.model.eval()
        with torch.no_grad():
            for h,yy in dl:
                h=h.to(self.device); yy=yy.to(self.device); pred,rr,_,_=self.model(h)
                pe=(pred-yy).pow(2).mean(1); re=(rr[:,-1]-h[:,-1]).pow(2).mean(1)
                out.append((0.8*pe+0.2*re).cpu().numpy())
        return np.concatenate(out)


class LSDKNet(nn.Module):
    """Lag-aware frequency variable attention + slow/fast decomposition + dual Koopman prediction."""
    def __init__(self, C: int, h: int = 48, z: int = 32, slow_kernel: int = 15):
        super().__init__()
        self.C = C
        self.slow_kernel = slow_kernel
        self.freq_q = nn.Linear(2, 24, bias=False)
        self.freq_k = nn.Linear(2, 24, bias=False)
        self.slow_gru = nn.GRU(C, h, batch_first=True)
        self.fast_gru = nn.GRU(C, h, batch_first=True)
        self.slow_z = nn.Linear(h, z)
        self.fast_z = nn.Linear(h, z)
        self.Ks = nn.Linear(z, z, bias=False)
        self.Kf = nn.Linear(z, z, bias=False)
        self.dec = nn.Linear(2 * z, C)

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        xf = torch.fft.rfft(hist, dim=1)
        # variable descriptor [B,C,2]: mean amplitude + mean phase proxy
        desc = torch.stack([torch.abs(xf).mean(1), xf.real.mean(1)], dim=-1)
        q, k = self.freq_q(desc), self.freq_k(desc)
        a = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1)), dim=-1)
        x = hist @ a.transpose(-1, -2)
        slow = F.avg_pool1d(
            x.transpose(1, 2), kernel_size=self.slow_kernel,
            stride=1, padding=self.slow_kernel // 2
        ).transpose(1, 2)
        slow = slow[:, :x.size(1)]
        fast = x - slow
        hs, _ = self.slow_gru(slow)
        hf, _ = self.fast_gru(fast)
        zs = self.Ks(self.slow_z(hs[:, -1]))
        zf = self.Kf(self.fast_z(hf[:, -1]))
        return self.dec(torch.cat([zs, zf], dim=-1))


class LSDK(TorchBase):
    name = "LSDK"
    def fit(self, tr_rec, tr_hist, tr_y, va_rec, va_hist, va_y):
        seed_all(self.seed)
        self.model = LSDKNet(tr_hist.shape[2]).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
        tr = loader([tr_hist, tr_y], self.batch, True, self.seed)
        va = loader([va_hist, va_y], self.batch, False, self.seed)
        def train(ep):
            self.model.train()
            for h, y in tr:
                h, y = h.to(self.device), y.to(self.device)
                opt.zero_grad(); p = self.model(h); loss = F.mse_loss(p, y)
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); opt.step()
        def val():
            self.model.eval(); zz = []
            with torch.no_grad():
                for h, y in va:
                    zz.append(float(F.mse_loss(self.model(h.to(self.device)), y.to(self.device)).item()))
            return float(np.mean(zz))
        info = self.early(train, val)
        info["implementation"] = "frequency-domain cross-variable attention + slow/fast decomposition + dual Koopman latent predictor"
        info["implementation_fidelity"] = "paper-aligned clean-room reimplementation; no public author code located"
        return info
    def score(self, rec, hist, y):
        dl = loader([hist, y], self.batch, False, self.seed); out = []
        self.model.eval()
        with torch.no_grad():
            for h, yy in dl:
                p = self.model(h.to(self.device)); yy = yy.to(self.device)
                out.append(((p - yy) ** 2).mean(1).cpu().numpy())
        return np.concatenate(out)


class EMSLagGraphNet(nn.Module):
    """Compact paper-aligned EMS-uDTWAD feature learner for 2 endogenous + 6 exogenous channels."""
    def __init__(self, L: int = 90, fine: int = 30, d: int = 24):
        super().__init__()
        self.L, self.fine = L, fine
        self.lags = list(range(0, 61, 2))
        self.scorer = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Linear(24, 1))
        self.coarse_conv = nn.Conv1d(10, d, kernel_size=7, stride=12, padding=3)
        self.sigma = nn.Sequential(nn.Linear(d, d), nn.Softplus())
        self.lag_pred = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 2))
        self.node_emb = nn.Linear(fine, d)
        self.gq = nn.Linear(d, 16, bias=False)
        self.gk = nn.Linear(d, 16, bias=False)
        self.graph_ae = nn.Sequential(nn.Linear(8 * 8, 64), nn.GELU(), nn.Linear(64, 8 * 8))

    def lag_enhance(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x [B,L,8], endogenous=[T,dT], exogenous=6 electrical channels.
        endo = x[:, :, :2]
        exo = x[:, :, 2:]
        B, L, _ = x.shape
        scores = []
        shifted_bank = []
        for lag in self.lags:
            if lag == 0:
                sh = exo
                e = endo
            else:
                sh = torch.cat([exo[:, :1].expand(-1, lag, -1), exo[:, :-lag]], dim=1)
                e = endo
            shifted_bank.append(sh)
            # [B,2,6,4]
            ee = e[:, :, :, None].expand(-1, -1, 2, 6)
            xx = sh[:, :, None, :].expand(-1, -1, 2, -1)
            feat = torch.stack([
                ee.mean(1), xx.mean(1), torch.abs(ee - xx).mean(1), (ee * xx).mean(1)
            ], dim=-1)
            scores.append(self.scorer(feat).squeeze(-1))
        score = torch.stack(scores, dim=-1)  # [B,2,6,K]
        w = torch.softmax(score.reshape(B, 2, -1), dim=-1).reshape(B, 2, 6, len(self.lags))
        rlag = torch.zeros(B, L, 2, device=x.device, dtype=x.dtype)
        for ki, sh in enumerate(shifted_bank):
            # sum over exogenous channels for each endogenous response
            wk = w[:, :, :, ki]  # B,2,6
            rlag = rlag + torch.einsum('btd,bnd->btn', sh, wk)
        joint = torch.cat([endo, exo, rlag], dim=-1)  # 10 vars
        z = self.coarse_conv(joint.transpose(1, 2)).transpose(1, 2)
        u = self.sigma(z) + 1e-4
        return z, u

    def graph_repr(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fine = x[:, -self.fine:, :].transpose(1, 2)  # B,8,fine
        h = self.node_emb(fine)
        raw = F.gelu(self.gq(h) @ self.gk(h).transpose(-1, -2))
        A = 0.5 * (raw + raw.transpose(-1, -2))
        rec = self.graph_ae(A.reshape(A.size(0), -1)).reshape_as(A)
        return A, rec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z, u = self.lag_enhance(x)
        A, Ar = self.graph_repr(x)
        pred = self.lag_pred(z.mean(1))
        return pred, z, u, A, Ar


def _udtw_pair_batch(z: torch.Tensor, u: torch.Tensor, rz: torch.Tensor, ru: torch.Tensor, gamma: float = 0.10) -> torch.Tensor:
    """Uncertainty-weighted soft-DTW style distance to all reference sequences."""
    # z [B,P,D], rz [R,P,D] => DP [B,R,P+1,P+1]
    B, P, D = z.shape
    R = rz.shape[0]
    diff = z[:, None, :, None, :] - rz[None, :, None, :, :]
    sig = 0.5 * (u[:, None, :, None, :] + ru[None, :, None, :, :])
    cost = ((diff * diff) / sig + torch.log(sig)).mean(-1)
    inf = torch.tensor(1e6, device=z.device, dtype=z.dtype)
    dp = [[None] * (P + 1) for _ in range(P + 1)]
    dp[0][0] = torch.zeros(B, R, device=z.device, dtype=z.dtype)
    for i in range(1, P + 1):
        dp[i][0] = inf.expand(B, R)
    for j in range(1, P + 1):
        dp[0][j] = inf.expand(B, R)
    for i in range(1, P + 1):
        for j in range(1, P + 1):
            vals = torch.stack([dp[i-1][j], dp[i][j-1], dp[i-1][j-1]], dim=-1)
            softmin = -gamma * torch.logsumexp(-vals / gamma, dim=-1)
            dp[i][j] = cost[:, :, i-1, j-1] + softmin
    return dp[P][P] / float(P)


class EMSuDTWAD(TorchBase):
    name = "EMS-uDTWAD"
    def __init__(self, *args):
        super().__init__(*args)
        self.ref_z = self.ref_u = self.ref_g = None
        self.branch_center = np.zeros(2, dtype=float)
        self.branch_scale = np.ones(2, dtype=float)
        self.alpha = 0.60  # paper reports 0.6 for Linear/SWaT; fixed before this benchmark.

    def _build_refs(self, train_rec: np.ndarray, max_refs: int = 32):
        idx = np.linspace(0, len(train_rec)-1, min(max_refs, len(train_rec)), dtype=int)
        x = torch.from_numpy(train_rec[idx]).to(self.device)
        self.model.eval()
        with torch.no_grad():
            _, z, u, _, Ar = self.model(x)
        self.ref_z, self.ref_u, self.ref_g = z.detach(), u.detach(), Ar.detach()

        # TRAIN-only branch scale from a deterministic subset.
        sid = np.linspace(0, len(train_rec)-1, min(256, len(train_rec)), dtype=int)
        raw = self._raw_branch_scores(train_rec[sid], batch=32)
        self.branch_center = np.median(raw, axis=0)
        q1, q3 = np.quantile(raw, [0.25, 0.75], axis=0)
        self.branch_scale = np.where((q3-q1) < 1e-8, 1.0, q3-q1)

    def _raw_branch_scores(self, rec: np.ndarray, batch: int = 32) -> np.ndarray:
        outs = []
        self.model.eval()
        with torch.no_grad():
            for a in range(0, len(rec), batch):
                x = torch.from_numpy(rec[a:a+batch]).to(self.device)
                _, z, u, _, Ar = self.model(x)
                d = _udtw_pair_batch(z, u, self.ref_z, self.ref_u)
                glob = d.min(dim=1).values
                gd = torch.cdist(Ar.reshape(len(x), -1), self.ref_g.reshape(len(self.ref_g), -1), p=2)
                loc = gd.min(dim=1).values / math.sqrt(64.0)
                outs.append(torch.stack([glob, loc], dim=1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def fit(self, tr_rec, tr_hist, tr_y, va_rec, va_hist, va_y):
        seed_all(self.seed)
        self.model = EMSLagGraphNet(L=tr_rec.shape[1]).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-5)
        tr = loader([tr_rec, tr_y], self.batch, True, self.seed)
        va = loader([va_rec, va_y], self.batch, False, self.seed)
        def loss(x, y):
            pred, z, u, A, Ar = self.model(x)
            # next/endogenous consistency + graph reconstruction + uncertainty regularization
            return F.mse_loss(pred, y[:, :2]) + F.l1_loss(Ar, A.detach()) + 0.1 * torch.mean(torch.log1p(u))
        def train(ep):
            self.model.train()
            for x, y in tr:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad(); l = loss(x, y); l.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); opt.step()
        def val():
            self.model.eval(); vals = []
            with torch.no_grad():
                for x, y in va:
                    vals.append(float(loss(x.to(self.device), y.to(self.device)).item()))
            return float(np.mean(vals))
        info = self.early(train, val)
        self._build_refs(tr_rec)
        info["implementation"] = "multi-scale fine graph branch + explicit exogenous-to-endogenous soft lag alignment + uncertainty-weighted DTW reference matching"
        info["implementation_fidelity"] = "paper-aligned clean-room reimplementation; public article used as specification"
        info["fixed_fusion_alpha"] = self.alpha
        info["reference_library_size"] = int(len(self.ref_z))
        return info

    def score(self, rec, hist, y):
        raw = self._raw_branch_scores(rec, batch=min(32, self.batch))
        z = (raw - self.branch_center[None]) / self.branch_scale[None]
        return self.alpha * z[:, 0] + (1.0 - self.alpha) * z[:, 1]


# Monkey-patch fixed-epoch final refitting while preserving original early stopping for Train-fit/select.
_ORIGINAL_EARLY = TorchBase.early

def _strict_early(self, train_step, val_step):
    if not getattr(self, "fixed_epochs_mode", False):
        return _ORIGINAL_EARLY(self, train_step, val_step)
    t0 = time.perf_counter()
    last_val = float("nan")
    for ep in range(1, self.epochs + 1):
        train_step(ep)
        try:
            last_val = float(val_step())
        except Exception:
            last_val = float("nan")
    self.model.eval()
    return {
        "training_seconds": time.perf_counter() - t0,
        "best_epoch": int(self.epochs),
        "selected_epoch_fixed_refit": int(self.epochs),
        "best_validation_loss": last_val,
        "total_parameters": nparams(self.model),
        "epochs_ran": int(self.epochs),
        "max_epochs": int(self.epochs),
        "patience": int(self.patience),
        "stop_reason": "fixed_selected_epoch_refit",
        "hit_epoch_cap": True,
    }

TorchBase.early = _strict_early


def strict_factory(name: str, seed: int, device: torch.device, epochs: int, patience: int, batch: int):
    common = (seed, device, epochs, patience, batch)
    if name == "PCA": return PCA_BASE()
    if name == "IsolationForest": return IF_BASE(seed)
    if name == "USAD": return USAD(*common)
    if name == "OmniAnomaly": return Omni(*common)
    if name == "TranAD": return TranAD(*common)
    if name == "DCdetector": return DCdetector(*common)
    if name == "TimesNet": return TimesNet(*common)
    if name == "CATCH": return CATCH(*common)
    if name == "MTAD-GAT": return MTAD(*common)
    if name == "GDN": return GDN(*common)
    if name == "TS-Trans": return TSTrans(*common)
    if name == "WRADMts": return WRADMts(*common)
    if name == "LSDK": return LSDK(*common)
    if name == "EMS-uDTWAD": return EMSuDTWAD(*common)
    raise ValueError(name)


METHOD_REGISTRY = {
    "PCA": {"category": "Traditional", "year": 1979, "fidelity": "sklearn PCA; 95% explained variance"},
    "IsolationForest": {"category": "Traditional", "year": 2008, "fidelity": "sklearn IsolationForest; fixed 300 trees"},
    "USAD": {"category": "Reconstruction / probabilistic", "year": 2020, "fidelity": "standardized dual-decoder USAD mechanism"},
    "OmniAnomaly": {"category": "Reconstruction / probabilistic", "year": 2019, "fidelity": "V2: stochastic recurrent VAE + autoregressive latent prior + planar normalizing flows; mechanism-aligned adaptation of official OmniAnomaly"},
    "TranAD": {"category": "Transformer / temporal", "year": 2022, "fidelity": "V2: official-style 10-step two-decoder TranAD with phase-2 self-conditioning and epoch-weighted objective"},
    "DCdetector": {"category": "Transformer / temporal", "year": 2023, "fidelity": "V2: multi-scale channel-independent patch / point dual attention with pure contrastive KL discrepancy"},
    "TimesNet": {"category": "Transformer / temporal", "year": 2023, "fidelity": "V2: official TimesBlock pattern: FFT periods, 1D-to-2D reshape, Inception 2D modeling, adaptive aggregation"},
    "CATCH": {"category": "Transformer / temporal", "year": 2025, "fidelity": "V2: frequency patching + patch-wise mask generator + masked channel fusion + alternating bilevel-style optimization"},
    "MTAD-GAT": {"category": "Graph-based relational", "year": 2020, "fidelity": "standardized Conv + feature/time attention + forecasting/reconstruction mechanism"},
    "GDN": {"category": "Graph-based relational", "year": 2021, "fidelity": "V2: sensor-embedding top-k graph forecasting + official-style robust sensor score, top-1 aggregation and causal smoothing"},
    "TS-Trans": {"category": "Delay-aware / asynchronous", "year": 2024, "fidelity": "paper-aligned clean-room temporal-spatial Transformer"},
    "WRADMts": {"category": "Delay-aware / asynchronous", "year": 2025, "fidelity": "V2: learned monotone/diffeomorphic-style WAT + graph dependency learning + joint forecasting/reconstruction"},
    "LSDK": {"category": "Delay-aware / asynchronous", "year": 2026, "fidelity": "paper-aligned clean-room lag-aware slow-fast Koopman model"},
    "EMS-uDTWAD": {"category": "Delay-aware / asynchronous", "year": 2026, "fidelity": "paper-aligned clean-room multi-scale lag alignment + uncertainty-weighted DTW + graph model"},
}


def model_is_torch(obj: Any) -> bool:
    return hasattr(obj, "model") and isinstance(getattr(obj, "model", None), nn.Module)


def save_model_artifacts(obj: Any, seed_dir: Path, method: str, meta: Dict[str, Any]) -> Dict[str, str]:
    out = {}
    if model_is_torch(obj):
        pt = seed_dir / "model_final.pt"
        torch.save({"method": method, "model_state": obj.model.state_dict(), "meta": safe_json(meta)}, pt)
        out["model_final_pt"] = sha256_file(pt)
        arrays_np = {}
        for k, v in obj.model.state_dict().items():
            arrays_np[k.replace(".", "__")] = v.detach().cpu().numpy()
        npz = seed_dir / "model_state_backup.npz"
        np.savez_compressed(npz, **arrays_np)
        out["model_state_backup_npz"] = sha256_file(npz)
    else:
        pk = seed_dir / "model_final.pkl"
        with pk.open("wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        out["model_final_pkl"] = sha256_file(pk)
    return out


def mean_std(values: Sequence[float]) -> Dict[str, Any]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return {
        "mean": float(np.mean(a)) if len(a) else float("nan"),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0 if len(a) == 1 else float("nan"),
        "n": int(len(a)),
    }


def fmt_stat(s: Dict[str, Any]) -> str:
    if not np.isfinite(float(s.get("mean", np.nan))):
        return "NA"
    return "%.4f ± %.4f" % (float(s["mean"]), float(s["std"]))


def drc_rows_from_summary(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for x in summary.get("controlled_mean_std", []):
        if x.get("method") != "DRC_full":
            continue
        row = {
            "method": "DRC-Net",
            "anomaly_type": x["anomaly_type"],
            "severity_level": int(x["severity_level"]),
            "severity_value": float(x["severity_value"]),
            "n_seeds": int(x.get("n_seeds", 10)),
        }
        for m in ["WindowF1", "EventF1", "PRAUC", "ROCAUC", "WindowFAR", "MeanDetectionDelay_min", "EventRecall"]:
            if m in x:
                row[m] = x[m]
        rows.append(row)
    return rows


def aggregate_method_reports(reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = {}
    metrics = [
        "WindowPrecision", "WindowRecall", "WindowF1", "WindowFAR", "WindowMDR",
        "PRAUC", "ROCAUC", "EventPrecision", "EventRecall", "EventF1",
        "FalseAlarmEventsPerDay", "MeanDetectionDelay_min", "MedianDetectionDelay_min",
    ]
    for rep in reports:
        for r in rep["controlled_rows"]:
            k = (r["method"], r["anomaly_type"], int(r["severity_level"]))
            groups.setdefault(k, []).append(r)
    out = []
    for (m, typ, lvl), rs in sorted(groups.items()):
        z = {
            "method": m,
            "anomaly_type": typ,
            "severity_level": lvl,
            "severity_value": float(rs[0]["severity_value"]),
            "n_seeds": len(rs),
        }
        for metric in metrics:
            vals = []
            for r in rs:
                v = r.get(metric, np.nan)
                vals.append(float(v) if v is not None else float("nan"))
            z[metric] = mean_std(vals)
        out.append(z)
    return out


def export_scenario_tables(rows: List[Dict[str, Any]], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    sev_names = {
        "response_attenuation": ["retain_070", "retain_050", "retain_030"],
        "lag_drift": ["lag_6min", "lag_12min", "lag_20min"],
        "driver_without_thermal_response": ["gain_15pct", "gain_30pct", "gain_50pct"],
        "unexplained_thermal_response": ["utr_5C", "utr_10C", "utr_20C"],
    }
    for typ in ANOMALIES:
        for lvl in (1, 2, 3):
            sub = [r for r in rows if r["anomaly_type"] == typ and int(r["severity_level"]) == lvl]
            if not sub:
                continue
            order = {m: i for i, m in enumerate(METHOD_ORDER)}
            sub.sort(key=lambda x: order.get(x["method"], 999))
            data = []
            for r in sub:
                data.append({
                    "Method": r["method"],
                    "Window-F1": fmt_stat(r.get("WindowF1", {})),
                    "Event-F1": fmt_stat(r.get("EventF1", {})),
                    "PR-AUC": fmt_stat(r.get("PRAUC", {})),
                    "ROC-AUC": fmt_stat(r.get("ROCAUC", {})),
                    "Window-FAR": fmt_stat(r.get("WindowFAR", {})),
                    "Delay (min)": fmt_stat(r.get("MeanDetectionDelay_min", {})),
                    "EventRecall": fmt_stat(r.get("EventRecall", {})),
                })
            pd.DataFrame(data).to_csv(
                outdir / ("S%02d_%s.csv" % ((ANOMALIES.index(typ) * 3 + lvl), sev_names[typ][lvl-1])),
                index=False, encoding="utf-8-sig"
            )



def load_all_complete_reports(out_root: Path) -> List[Dict[str, Any]]:
    all_reports = []
    for method in METHODS:
        md = out_root / method.replace("/", "_")
        if not md.exists():
            continue
        for sd in sorted(md.glob("seed_*")):
            rp = sd / ("%s_report.json" % sd.name)
            if rp.exists() and (sd / "COMPLETE.json").exists():
                all_reports.append(json_load(rp))
    return all_reports

def protocol_counts(lock: Dict[str, Any], cfg: Config) -> Dict[str, int]:
    n = int(lock["merged_rows"])
    train_end = int(lock["train_end_exclusive"])
    val_end = int(lock["validation_end_exclusive"])
    train_fit_end = int(round(train_end * 0.8))
    # The authoritative boundaries are actually stored in the 00 audit contract; caller replaces when available.
    def c(a, b): return max(0, (b - a) - cfg.history - cfg.response_horizon + 1)
    return {
        "train_fit_estimate": c(0, train_fit_end),
        "train_select_estimate": c(train_fit_end, train_end),
        "final_train": c(0, train_end),
        "validation_total_naive": c(train_end, val_end),
        "test": c(val_end, n),
    }


def strict_run_seed(
    method: str,
    seed: int,
    df: pd.DataFrame,
    gross: np.ndarray,
    manifest: Dict[str, Any],
    cfg: Config,
    boundaries: Dict[str, int],
    out_root: Path,
    device: torch.device,
    force_retrain: bool,
    anomaly_types: Sequence[str],
    levels: Sequence[int],
) -> Dict[str, Any]:
    method_dir = out_root / method.replace("/", "_")
    seed_dir = method_dir / ("seed_%d" % seed)
    complete = seed_dir / "COMPLETE.json"
    if complete.exists() and not force_retrain:
        c = json_load(complete)
        report_path = seed_dir / ("seed_%d_report.json" % seed)
        if report_path.exists():
            rep = json_load(report_path)
            if method in FIDELITY_V2_METHODS:
                got = rep.get("implementation_version")
                if got != METHOD_IMPL_VERSION[method]:
                    raise RuntimeError(
                        "%s seed=%d contains a pre-V2 result (%r). Delete the whole method folder "
                        "or rerun with --force-retrain; refusing to silently SKIP an obsolete fidelity result."
                        % (method, seed, got)
                    )
            print("[RESUME] %s seed=%d COMPLETE; skipping training." % (method, seed))
            return rep

    if seed_dir.exists() and force_retrain:
        backup = seed_dir.with_name(seed_dir.name + "_backup_%d" % int(time.time()))
        shutil.move(str(seed_dir), str(backup))
    seed_dir.mkdir(parents=True, exist_ok=True)

    train_fit_end = boundaries["train_fit_end"]
    train_end = boundaries["train_end"]
    val_a_start, val_a_end = boundaries["val_a_start"], boundaries["val_a_end"]
    val_b_start, val_b_end = boundaries["val_b_start"], boundaries["val_b_end"]
    test_start, test_end = boundaries["test_start"], boundaries["test_end"]

    p_fit = strict_model_points(gross, 0, train_fit_end, cfg.history, cfg.response_horizon)
    p_sel = strict_model_points(gross, train_fit_end, train_end, cfg.history, cfg.response_horizon)
    p_full = strict_model_points(gross, 0, train_end, cfg.history, cfg.response_horizon)
    s_a = strict_model_points(gross, val_a_start, val_a_end, cfg.history, cfg.response_horizon)
    s_b = strict_model_points(gross, val_b_start, val_b_end, cfg.history, cfg.response_horizon)
    s_te = strict_model_points(gross, test_start, test_end, cfg.history, cfg.response_horizon)

    # Internal Train-only epoch selection.
    pp_select = StrictPreproc.fit(df, train_fit_end, gross)
    Xs = pp_select.transform(df)
    fit_rec, fit_hist, fit_y = arrays(Xs, p_fit, cfg.history)
    sel_rec, sel_hist, sel_y = arrays(Xs, p_sel, cfg.history)

    seed_all(seed)
    if method in ("PCA", "IsolationForest"):
        selected_epoch = None
        selection_info = {"selection": "not applicable; fixed non-neural estimator"}
    else:
        selector = strict_factory(method, seed, device, cfg.deep_epochs, cfg.patience, cfg.batch_size)
        selection_info = selector.fit(fit_rec, fit_hist, fit_y, sel_rec, sel_hist, sel_y)
        selected_epoch = int(selection_info.get("best_epoch", cfg.deep_epochs))
        del selector
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Final Train-only preprocessing and from-scratch refit.
    pp = StrictPreproc.fit(df, train_end, gross)
    X = pp.transform(df)
    full_rec, full_hist, full_y = arrays(X, p_full, cfg.history)

    seed_all(seed)
    if method in ("PCA", "IsolationForest"):
        model = strict_factory(method, seed, device, cfg.deep_epochs, cfg.patience, cfg.batch_size)
        final_fit = model.fit(full_rec, full_hist, full_y, full_rec[:1], full_hist[:1], full_y[:1])
    else:
        model = strict_factory(method, seed, device, selected_epoch, selected_epoch + 1, cfg.batch_size)
        model.fixed_epochs_mode = True
        # Use a small Train-only validation placeholder only because legacy model wrappers expect it;
        # fixed_epochs_mode never selects a checkpoint from it.
        final_fit = model.fit(full_rec, full_hist, full_y, full_rec[:min(256, len(full_rec))], full_hist[:min(256, len(full_hist))], full_y[:min(256, len(full_y))])

    model_hashes = save_model_artifacts(model, seed_dir, method, {
        "seed": seed, "implementation_version": METHOD_IMPL_VERSION[method],
        "selected_epoch": selected_epoch, "selection_info": selection_info,
        "final_fit": final_fit,
    })

    def score_region(starts: np.ndarray, data_df: pd.DataFrame) -> np.ndarray:
        Xr = pp.transform(data_df)
        pts = score_points_for_starts(starts, cfg.response_horizon)
        rec, hist, y = arrays(Xr, pts, cfg.history)
        ps = model.score(rec, hist, y)
        if len(ps) != len(pts):
            raise RuntimeError("%s returned wrong point-score length." % method)
        return aggregate(pts, ps, starts, cfg.response_horizon, len(df))

    raw_a = score_region(s_a, df)
    calibrator = EmpiricalTailCalibrator.fit(raw_a)
    raw_b = score_region(s_b, df)
    score_b = calibrator.transform(raw_b)
    threshold = float(np.quantile(score_b, cfg.anomaly_threshold_quantile))
    raw_clean = score_region(s_te, df)
    score_clean = calibrator.transform(raw_clean)

    controlled_rows = []
    cache = {
        "validation_reference_starts": s_a,
        "validation_threshold_starts": s_b,
        "test_starts": s_te,
        "validation_reference_raw": raw_a,
        "validation_threshold_raw": raw_b,
        "validation_threshold_score": score_b,
        "clean_test_raw": raw_clean,
        "clean_test_score": score_clean,
        "threshold": np.asarray([threshold], dtype=np.float64),
    }

    for typ in anomaly_types:
        for lvl in levels:
            inj, events = inject_from_manifest(
                df, manifest, typ, int(lvl), cfg.reference_lag, cfg.driver_context
            )
            raw = score_region(s_te, inj)
            score = calibrator.transform(raw)
            ylab = window_labels_from_events(
                s_te, events, cfg.response_horizon, cfg.controlled_min_overlap_fraction
            )
            met = controlled_metrics(ylab, score, raw, threshold, s_te, events, cfg)
            sev = float(events[0].severity_value)
            row = {
                "method": method, "seed": int(seed), "anomaly_type": typ,
                "severity_level": int(lvl), "severity_value": sev, **met,
            }
            controlled_rows.append(row)
            prefix = "%s__L%d" % (typ, int(lvl))
            cache[prefix + "__raw"] = raw
            cache[prefix + "__score"] = score
            cache[prefix + "__labels"] = ylab

    metrics_csv = seed_dir / "controlled_metrics.csv"
    pd.DataFrame(controlled_rows).to_csv(metrics_csv, index=False, encoding="utf-8-sig")
    cache_path = seed_dir / ("seed_%d_cache.npz" % seed)
    np.savez_compressed(cache_path, **cache)

    report = {
        "report_type": "02 strict baseline seed report",
        "method": method,
        "seed": int(seed),
        "implementation_version": METHOD_IMPL_VERSION[method],
        "selected_epoch": selected_epoch,
        "selection_info": selection_info,
        "final_fit_info": final_fit,
        "preprocessing": {
            "selection_scaler_fit_source": "Train-fit only",
            "final_scaler_fit_source": "full 55% Train only",
            "scaler": "MinMaxScaler fitted only on allowed normal Train data",
            "raw_zero_rows_removed": False,
        },
        "score_calibration": {
            "reference_source": "normal Validation-A only",
            "threshold_source": "normal Validation-B only",
            "threshold_quantile": cfg.anomaly_threshold_quantile,
            "threshold": threshold,
            "anomaly_labels_used": False,
            "auc_uses_raw_score": True,
        },
        "raw_unlabeled_test": {
            "flag_rate_descriptive_only": float(np.mean(score_clean > threshold)),
        },
        "controlled_rows": controlled_rows,
        "artifacts": {
            **model_hashes,
            "controlled_metrics_csv": sha256_file(metrics_csv),
            "seed_cache_npz": sha256_file(cache_path),
        },
    }
    report_path = seed_dir / ("seed_%d_report.json" % seed)
    json_dump(report, report_path)
    complete_payload = {
        "status": "COMPLETE", "method": method, "seed": seed,
        "implementation_version": METHOD_IMPL_VERSION[method],
        "report_sha256": sha256_file(report_path),
        "cache_sha256": sha256_file(cache_path),
        "metrics_sha256": sha256_file(metrics_csv),
    }
    json_dump(complete_payload, complete)
    return report


def build_boundaries(lock: Dict[str, Any], audit: Dict[str, Any]) -> Dict[str, int]:
    # Use authoritative future-training contract created by 00.
    contract = audit.get("future_training_code_contract", {})
    ims = contract.get("internal_model_selection", {})
    val = contract.get("validation_score_calibration", {})
    if ims:
        fit_start, fit_end = [int(x) for x in ims["gradient_fit_raw_region"]]
        sel_start, sel_end = [int(x) for x in ims["selection_raw_region"]]
    else:
        fit_start, fit_end = 0, 13938
        sel_start, sel_end = 13938, int(lock["train_end_exclusive"])
    if val:
        a_start, a_end = [int(x) for x in val["reference_region"]]
        b_start, b_end = [int(x) for x in val["threshold_region"]]
    else:
        train_end = int(lock["train_end_exclusive"])
        val_end = int(lock["validation_end_exclusive"])
        mid = train_end + (val_end - train_end) // 2
        a_start, a_end = train_end, mid
        b_start, b_end = mid, val_end
    return {
        "train_fit_start": fit_start, "train_fit_end": fit_end,
        "train_select_start": sel_start, "train_end": sel_end,
        "val_a_start": a_start, "val_a_end": a_end,
        "val_b_start": b_start, "val_b_end": b_end,
        "test_start": int(lock["validation_end_exclusive"]),
        "test_end": int(lock["merged_rows"]),
    }


def startup_audit(project_root: Path, out_root: Path, methods: Sequence[str], cfg: Config) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, int], Path]:
    lock_path, manifest_path, audit_path, semantic = find_protocol_files(project_root)
    lock, manifest, audit = json_load(lock_path), json_load(manifest_path), json_load(audit_path)
    t_csv, v_csv = project_root / "730T.csv", project_root / "730V.csv"
    if sha256_file(t_csv) != str(lock["temperature_csv_sha256"]):
        raise RuntimeError("730T.csv SHA256 mismatch.")
    if sha256_file(v_csv) != str(lock["electrical_csv_sha256"]):
        raise RuntimeError("730V.csv SHA256 mismatch.")
    df = load_month(str(t_csv), str(v_csv))
    if len(df) != int(lock["merged_rows"]):
        raise RuntimeError("Merged row count mismatch.")
    gross = gross_valid_mask(df)
    boundaries = build_boundaries(lock, audit)

    # Exact frozen scenario checks.
    expected = {
        "response_attenuation": [0.7, 0.5, 0.3],
        "lag_drift": [6.0, 12.0, 20.0],
        "driver_without_thermal_response": [0.15, 0.30, 0.50],
        "unexplained_thermal_response": [5.0, 10.0, 20.0],
    }
    for typ, vals in expected.items():
        f = manifest["anomaly_families"][typ]
        got = [float(x) for x in f["severity_values"]]
        if not np.allclose(got, vals, atol=0, rtol=0):
            raise RuntimeError("Severity mismatch for %s: %r" % (typ, got))
        if int(f["selected_event_count"]) != 19 or len(f["events"]) != 19:
            raise RuntimeError("Expected exactly 19 events for %s." % typ)

    cfg.history = int(lock["history_guard_samples"])
    cfg.response_horizon = int(lock["response_horizon_samples"])
    cfg.reference_lag = int(audit["fixed_lag_train_only"]["selected_lag_min"])

    counts = {}
    for name, a, b in [
        ("train_fit", boundaries["train_fit_start"], boundaries["train_fit_end"]),
        ("train_select", boundaries["train_select_start"], boundaries["train_end"]),
        ("final_train", 0, boundaries["train_end"]),
        ("validation_reference", boundaries["val_a_start"], boundaries["val_a_end"]),
        ("validation_threshold", boundaries["val_b_start"], boundaries["val_b_end"]),
        ("test", boundaries["test_start"], boundaries["test_end"]),
    ]:
        counts[name] = int(len(strict_model_points(gross, a, b, cfg.history, cfg.response_horizon)))
    expected_counts = {
        "train_fit": 13839, "train_select": 3386, "final_train": 17324,
        "validation_reference": 2277, "validation_threshold": 2277, "test": 9405,
    }
    if counts != expected_counts:
        raise RuntimeError("Strict window-count mismatch: %r != %r" % (counts, expected_counts))

    drc_path = find_drc_summary(project_root)
    drc = json_load(drc_path)
    if not bool(drc.get("formal_10_seed_complete")) or int(drc.get("n_completed_seeds", 0)) != 10:
        raise RuntimeError("01 FULL summary is not a complete 10-seed result.")
    pf = drc.get("protocol_fingerprint", {})
    if str(pf.get("temperature_sha256")) != str(lock["temperature_csv_sha256"]):
        raise RuntimeError("01 FULL T fingerprint mismatch.")
    if str(pf.get("electrical_sha256")) != str(lock["electrical_csv_sha256"]):
        raise RuntimeError("01 FULL V fingerprint mismatch.")

    audit_report = {
        "status": "PASS",
        "report_type": "02 baseline startup protocol audit",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_folder": str(lock_path.parent),
        "semantic_protocol_fingerprint": semantic,
        "temperature_sha256": sha256_file(t_csv),
        "electrical_sha256": sha256_file(v_csv),
        "manifest_sha256": sha256_file(manifest_path),
        "window_counts": counts,
        "frozen_reference_lag_min": cfg.reference_lag,
        "methods": list(methods),
        "baseline_implementation_version": BASELINE_IMPLEMENTATION_VERSION,
        "fidelity_v2_methods": list(FIDELITY_V2_METHODS),
        "method_registry": {m: METHOD_REGISTRY[m] for m in methods},
        "frozen_scenarios": expected,
        "leakage_contract": {
            "internal_scaler_source": "Train-fit only",
            "internal_epoch_selection_source": "Train-fit / Train-select only",
            "final_scaler_source": "full 55% Train only",
            "final_model_fit_source": "full 55% Train only",
            "validation_A_role": "normal score-reference distribution only",
            "validation_B_role": "normal Q0.99 threshold only",
            "validation_anomaly_labels_used": False,
            "test_used_for_model_or_threshold_selection": False,
            "test_anomaly_labels_used_only_for_final_metrics": True,
            "controlled_positions_source": "frozen 00 manifest only",
            "raw_zero_rows_removed": False,
        },
        "drc_reference_summary": str(drc_path),
        "drc_reference_10seed_complete": True,
    }
    json_dump(audit_report, out_root / "02_STARTUP_PROTOCOL_AUDIT.json")
    return df, gross, lock, manifest, audit, boundaries, drc_path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=None)
    p.add_argument("--outdir", default=None)
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--deep-epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    script_path = Path(__file__).resolve()
    project_root = Path(args.project_root).expanduser().resolve() if args.project_root else script_path.parent.parent.resolve()
    out_root = Path(args.outdir).expanduser().resolve() if args.outdir else script_path.parent / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = Config(deep_epochs=args.deep_epochs, patience=args.patience, batch_size=args.batch_size)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    df, gross, lock, manifest, audit, boundaries, drc_path = startup_audit(
        project_root, out_root, args.methods, cfg
    )
    print("=" * 92)
    print("02 BASELINES STARTUP AUDIT: PASS")
    print("=" * 92)
    print("Project root:", project_root)
    print("Output root:", out_root)
    print("Device:", device)
    print("Implementation version:", BASELINE_IMPLEMENTATION_VERSION)
    print("Fidelity-V2 methods:", ", ".join(FIDELITY_V2_METHODS))
    print("Methods:", ", ".join(args.methods))
    print("Frozen 12-scenario protocol and 19 events/family: verified")
    print("Validation-A reference / Validation-B Q0.99 threshold: verified")
    print("Test labels are final-metrics only.")
    if args.audit_only:
        print("Audit-only requested. No baseline training started.")
        return

    reports = []
    for method in args.methods:
        for seed in args.seeds:
            print("\n" + "#" * 92)
            print("02 BASELINE | method=%s | seed=%d" % (method, seed))
            print("#" * 92)
            rep = strict_run_seed(
                method, int(seed), df, gross, manifest, cfg, boundaries, out_root,
                device, bool(args.force_retrain), ANOMALIES, (1, 2, 3)
            )
            reports.append(rep)

            # Write partial aggregate across ALL already-completed methods/seeds.
            existing_reports = load_all_complete_reports(out_root)
            ext = aggregate_method_reports(existing_reports)
            drc = json_load(drc_path)
            all_rows = ext + drc_rows_from_summary(drc)
            json_dump({
                "status": "PARTIAL",
                "completed_method_seed_pairs": sorted([[r["method"], r["seed"]] for r in existing_reports]),
                "external_controlled_mean_std": ext,
                "with_frozen_DRC_controlled_mean_std": all_rows,
            }, out_root / "02_BASELINES_PARTIAL_SUMMARY.json")
            export_scenario_tables(all_rows, out_root / "tables")

    # Load all COMPLETE reports across the entire 02 experiment, allowing incremental method runs.
    all_reports = load_all_complete_reports(out_root)

    ext = aggregate_method_reports(all_reports)
    drc = json_load(drc_path)
    drc_rows = drc_rows_from_summary(drc)
    all_rows = ext + drc_rows
    completed = {}
    for m in METHODS:
        completed[m] = sorted(set(int(r["seed"]) for r in all_reports if r["method"] == m))
    formal_complete = all(completed.get(m) == list(SEEDS) for m in METHODS)
    final = {
        "report_type": "02 strict baseline aggregate",
        "protocol_version": PROTOCOL_VERSION,
        "baseline_implementation_version": BASELINE_IMPLEMENTATION_VERSION,
        "fidelity_v2_methods": list(FIDELITY_V2_METHODS),
        "requested_methods": list(args.methods),
        "completed_seeds_by_method": completed,
        "external_controlled_mean_std": ext,
        "frozen_DRC_controlled_mean_std": drc_rows,
        "paper_scenario_rows": all_rows,
        "formal_all14_10seed_complete": bool(formal_complete),
        "paper_main_metrics": ["WindowF1", "EventF1", "PRAUC", "ROCAUC", "WindowFAR", "MeanDetectionDelay_min"],
        "threshold_rule": "normal Validation-A empirical upper-tail calibration + normal Validation-B Q0.99 threshold; no anomaly labels",
    }
    json_dump(final, out_root / "02_BASELINES_10SEED_SUMMARY.json")
    export_scenario_tables(all_rows, out_root / "tables")
    print("\nAggregate:", out_root / "02_BASELINES_10SEED_SUMMARY.json")
    print("Scenario tables:", out_root / "tables")


if __name__ == "__main__":
    main()
