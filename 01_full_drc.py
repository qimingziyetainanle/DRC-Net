#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DRC-Net 730 FINAL CONVERGED — dynamic electro-thermal response consistency
============================================================================

Purpose
-------
This is the converged 730-only paper pipeline. It deliberately removes the
V2/V3/V4/V5 independent relation-score branches that did not show stable added
value beyond the final response residual.

The paper contribution is therefore aligned exactly with the executable model:

C1. Thermal baseline + incremental electrical response correction
    The thermal-only branch models thermal inertia from [T, dT]. A separate
    electrical branch learns only the extra response information contributed by
    historical three-phase U/I. The copied thermal baseline is frozen.

C2. State-conditioned soft distributed lag alignment
    A joint multivariate electrical driver segment is evaluated over candidate
    lags tau in {0,2,...,60} min. The same driver encoder is shared across all
    lags. A state-conditioned matcher assigns p_t(tau), and lag-conditioned
    electrical corrections are softly aggregated.

C3. Dynamic-aligned response-consistency anomaly detection
    After the H-step response is observed, the anomaly score is only the
    validation-calibrated RMSE between the observed and dynamically aligned
    predicted dT response. No extra q-vs-p, Wasserstein, residual-decomposition,
    or counterfactual relation score is used.

Important architectural scope
-----------------------------
- Main-network electrical input is RAW three-phase U/I only.
- UI=U*I is used only as a loading proxy in TRAIN-only fixed-lag / controlled
  benchmark utilities, not as a claimed exact active power and not as a default
  learned input feature.
- The learned lag kernel is ONE joint distributed lag kernel for the multivariate
  electrical driver segment. Do NOT draw six separate phase-specific lag heads.
- The TRAIN-only Ridge evidence bank is an AUXILIARY kernel-regularization signal
  only. It is not used at test time to form the anomaly score.
- Prediction never depends on the future target. The target is used only after
  the response is observed for loss/diagnostics/anomaly scoring.

Default repetition
------------------
10 seeds:
42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032

Recommended paper run
---------------------
python drc_net_730_final_converged_v2.py

Seed-42 paper figures
---------------------
The code deterministically creates SVG-only manuscript figures from seed 42:
- FigA_Response_Modeling_seed42.svg
- FigB_Dynamic_Lag_Kernel_seed42.svg
- FigC_Primary_Controlled_Cases_seed42.svg
- FigS1_Primary_PR_Curves_seed42.svg
- FigS2_Secondary_Stress_Cases_seed42.svg

All figure-selection rules are fixed before seeing the final 10-seed results.
SVG text is kept as text (svg.fonttype='none') for later editing in PowerPoint.

Single report to send back
--------------------------
drc_730_final_converged_v2_outputs/PAPER_730_FINAL_CONVERGED_V2_REPORT.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import hashlib
import platform
import traceback
import gc
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.linear_model import Ridge

# Keep SVG labels as editable text instead of converting glyphs to paths.
plt.rcParams["svg.fonttype"] = "none"

# Seed 42 is fixed a priori for mechanism/case-study visualization only.
PAPER_FIGURE_SEED = 42


# =============================================================================
# 1. Reproducibility
# =============================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# 2. Configuration
# =============================================================================

@dataclass
class Config:
    t_csv: str = "730T.csv"
    v_csv: str = "730V.csv"
    outdir: str = "drc_730_final_check_outputs"

    # Chronological split
    train_ratio: float = 0.55
    val_ratio: float = 0.15

    # Segment definitions
    thermal_context: int = 60
    driver_context: int = 30
    response_horizon: int = 10
    lag_max: int = 60
    lag_step: int = 2

    # Electrical driver construction.
    # "engineered": raw U/I + UI phase proxies + UI total + cumulative UI energy
    # "raw":        raw U/I only (for later ablation)
    driver_mode: str = "raw"
    energy_window: int = 30

    # Lag-matching mechanism.
    # "explicit": proposed cross-state matching
    # "concat":   previous simple concatenation scorer (for later ablation)
    matcher_mode: str = "explicit"
    match_dim: int = 48

    # Dynamic-kernel mode.
    # "soft"    : proposed learned soft kernel
    # "uniform" : retrained uniform-kernel ablation
    # "fixed"   : retrained fixed-lag ablation selected from TRAIN only
    kernel_mode: str = "soft"
    fixed_lag_value: int = 0

    # DRC-Net
    driver_hidden: int = 48
    thermal_hidden: int = 48
    latent_dim: int = 64
    dropout: float = 0.10

    # Training
    epochs: int = 80
    patience: int = 15
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-5
    num_workers: int = 0
    seed: int = 42

    # Response-kernel objective
    beta: float = 0.35
    evidence_temperature: float = 1.00
    shape_weight: float = 0.20
    # Baseline-correction training objective
    lambda_mix: float = 1.00
    lambda_energy: float = 0.25
    lambda_kernel_match: float = 0.50
    lambda_residual: float = 0.01
    lambda_curvature: float = 0.02

    # By default preserve the pretrained thermal-inertia baseline exactly.
    freeze_thermal_baseline: bool = True

    # No arbitrary temperature-range filtering by default.
    # Set these only if site-approved engineering limits are available.
    temp_gross_min: Optional[float] = None
    temp_gross_max: Optional[float] = None

    # V2 summary-evidence settings retained ONLY for expected-kernel p training.
    evidence_ridge_alpha: float = 10.0
    direct_evidence_temperature: float = 0.75
    evidence_shape_weight: float = 0.10

    # Final anomaly detector: validation-calibrated response RMSE only.
    # No independent relation-score branch is retained.

    # Validation-only anomaly operating point.
    anomaly_threshold_quantile: float = 0.99

    # Moving-block bootstrap for overlapping time windows.
    bootstrap_reps: int = 500
    bootstrap_block_windows: int = 240

    # Controlled driver-response mismatch benchmark.
    # These values are fixed before looking at anomaly-detection results.
    controlled_event_len: int = 30
    controlled_events_per_scenario: int = 12
    controlled_candidate_step: int = 5
    # Keep separate controlled events far enough apart that one event's
    # perturbed history does not contaminate another event's response window.
    controlled_min_gap: int = 150

    # Fixed three-level severity protocol.
    attenuation_levels: Tuple[float, float, float] = (0.70, 0.50, 0.30)
    lag_drift_levels: Tuple[int, int, int] = (6, 12, 20)
    driver_gain_levels: Tuple[float, float, float] = (0.15, 0.30, 0.50)
    thermal_pulse_levels: Tuple[float, float, float] = (5.0, 10.0, 20.0)
    controlled_min_overlap_fraction: float = 0.50

    cpu: bool = False


# =============================================================================
# 3. Data loading
# =============================================================================

RENAME_MAP = {
    "AI01240112.PV": "T",
    "AI01240151.PV": "U_A",
    "AI01240152.PV": "U_B",
    "AI01240153.PV": "U_C",
    "AI01240154.PV": "I_A",
    "AI01240155.PV": "I_B",
    "AI01240156.PV": "I_C",
}

RAW_DRIVER_COLS = ["U_A", "U_B", "U_C", "I_A", "I_B", "I_C"]


def driver_feature_names(cfg: Config):
    if cfg.driver_mode == "raw":
        return list(RAW_DRIVER_COLS)
    if cfg.driver_mode == "engineered":
        return list(RAW_DRIVER_COLS) + [
            "UI_A",
            "UI_B",
            "UI_C",
            "UI_SUM",
            f"E_UI{cfg.energy_window}",
        ]
    raise ValueError(f"Unknown driver_mode: {cfg.driver_mode}")


def build_driver_feature_frame(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Build strictly causal electro-thermal driver features.

    UI = U*I is used as a loading/power proxy only. Exact active power cannot
    be claimed without phase-angle / power-factor information.
    """
    out = df[RAW_DRIVER_COLS].copy()

    if cfg.driver_mode == "raw":
        return out

    ui_a = df["U_A"] * df["I_A"]
    ui_b = df["U_B"] * df["I_B"]
    ui_c = df["U_C"] * df["I_C"]
    ui_sum = ui_a + ui_b + ui_c

    out["UI_A"] = ui_a
    out["UI_B"] = ui_b
    out["UI_C"] = ui_c
    out["UI_SUM"] = ui_sum

    # Causal cumulative loading proxy. With 1-min sampling this is proportional
    # to accumulated apparent-energy input over the previous energy_window min.
    out[f"E_UI{cfg.energy_window}"] = (
        ui_sum.rolling(
            window=cfg.energy_window,
            min_periods=1,
        ).sum()
    )

    return out


def load_month(t_csv: str, v_csv: str) -> pd.DataFrame:
    t = pd.read_csv(t_csv, encoding="gbk")
    v = pd.read_csv(v_csv, encoding="gbk")

    if "时间" not in t.columns or "时间" not in v.columns:
        raise ValueError("Both CSVs must contain the column '时间'.")

    t["时间"] = pd.to_datetime(t["时间"])
    v["时间"] = pd.to_datetime(v["时间"])

    req_t = {"AI01240112.PV"}
    req_v = {
        "AI01240151.PV", "AI01240152.PV", "AI01240153.PV",
        "AI01240154.PV", "AI01240155.PV", "AI01240156.PV",
    }
    if not req_t.issubset(t.columns):
        raise ValueError(f"Temperature file lacks: {req_t - set(t.columns)}")
    if not req_v.issubset(v.columns):
        raise ValueError(f"Electrical file lacks: {req_v - set(v.columns)}")

    t = t[["时间", "AI01240112.PV"]].copy()
    v = v[["时间"] + [
        "AI01240151.PV", "AI01240154.PV",
        "AI01240152.PV", "AI01240155.PV",
        "AI01240153.PV", "AI01240156.PV",
    ]].copy()

    df = pd.merge(v, t, on="时间", how="inner")
    df = df.sort_values("时间").reset_index(drop=True)
    df = df.rename(columns=RENAME_MAP)
    df = df[["时间", "T", "U_A", "U_B", "U_C", "I_A", "I_B", "I_C"]]

    for c in ["T"] + RAW_DRIVER_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if df[["T"] + RAW_DRIVER_COLS].isna().any().any():
        n_bad = int(df[["T"] + RAW_DRIVER_COLS].isna().sum().sum())
        raise ValueError(f"Merged data contain {n_bad} missing/non-numeric values.")

    if len(df) > 1:
        dt = df["时间"].diff().dropna()
        mode_dt = dt.mode().iloc[0]
        print(f"Modal sampling interval: {mode_dt}")
        if mode_dt != pd.Timedelta(minutes=1):
            print("[Warning] defaults are expressed in samples assuming 1 min/sample.")

    return df


# =============================================================================
# 4. Train-only robust scaling
# =============================================================================

@dataclass
class RobustStats:
    center: np.ndarray
    scale: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.center) / self.scale

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.scale + self.center


def fit_robust_stats(x: np.ndarray) -> RobustStats:
    center = np.nanmedian(x, axis=0)
    q1 = np.nanquantile(x, 0.25, axis=0)
    q3 = np.nanquantile(x, 0.75, axis=0)
    scale = q3 - q1
    scale = np.where(np.abs(scale) < 1e-8, 1.0, scale)
    return RobustStats(center.astype(np.float32), scale.astype(np.float32))


@dataclass
class PreparedData:
    raw: pd.DataFrame
    time: np.ndarray
    T_scaled: np.ndarray
    dT_scaled: np.ndarray
    drivers_scaled: np.ndarray
    gross_valid: np.ndarray
    train_end: int
    val_end: int
    t_stats: RobustStats
    dt_stats: RobustStats
    driver_stats: RobustStats
    driver_feature_names: list


def prepare_data(df: pd.DataFrame, cfg: Config) -> PreparedData:
    n = len(df)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))

    T = df["T"].to_numpy(np.float32)

    driver_df = build_driver_feature_frame(df, cfg)
    feature_names = list(driver_df.columns)
    X = driver_df.to_numpy(np.float32)

    dT = np.zeros_like(T, dtype=np.float32)
    dT[1:] = T[1:] - T[:-1]

    gross_valid = (
        np.isfinite(T)
        & np.all(
            np.isfinite(
                df[RAW_DRIVER_COLS].to_numpy(np.float32)
            ),
            axis=1,
        )
    )

    # Optional engineering-range filter, disabled unless explicitly supplied.
    if cfg.temp_gross_min is not None:
        gross_valid &= (T > cfg.temp_gross_min)
    if cfg.temp_gross_max is not None:
        gross_valid &= (T < cfg.temp_gross_max)

    train_mask = gross_valid[:train_end]
    if train_mask.sum() < 100:
        raise ValueError("Too few valid training points.")

    t_stats = fit_robust_stats(T[:train_end][train_mask, None])
    dt_stats = fit_robust_stats(dT[:train_end][train_mask, None])
    driver_stats = fit_robust_stats(X[:train_end][train_mask])

    T_s = t_stats.transform(T[:, None]).astype(np.float32).squeeze(1)
    dT_s = dt_stats.transform(dT[:, None]).astype(np.float32).squeeze(1)
    X_s = driver_stats.transform(X).astype(np.float32)

    return PreparedData(
        raw=df,
        time=df["时间"].to_numpy(),
        T_scaled=T_s,
        dT_scaled=dT_s,
        drivers_scaled=X_s,
        gross_valid=gross_valid,
        train_end=train_end,
        val_end=val_end,
        t_stats=t_stats,
        dt_stats=dt_stats,
        driver_stats=driver_stats,
        driver_feature_names=feature_names,
    )


# =============================================================================
# 5. Window construction
# =============================================================================

def lag_values(cfg: Config) -> np.ndarray:
    vals = np.arange(0, cfg.lag_max + 1, cfg.lag_step, dtype=np.int64)
    if vals[-1] != cfg.lag_max:
        vals = np.unique(np.append(vals, cfg.lag_max))
    return vals


def build_starts(
    n: int,
    region_start: int,
    region_end: int,
    cfg: Config,
    gross_valid: Optional[np.ndarray],
    require_clean: bool,
) -> np.ndarray:
    history = max(
        cfg.thermal_context,
        cfg.lag_max + cfg.driver_context,
    )
    lo = max(region_start, history)
    hi = min(
        region_end - cfg.response_horizon + 1,
        n - cfg.response_horizon + 1,
    )

    if hi <= lo:
        return np.empty(0, dtype=np.int64)

    starts = np.arange(lo, hi, dtype=np.int64)

    if require_clean and gross_valid is not None:
        keep = []
        for s in starts:
            left = s - history
            right = s + cfg.response_horizon
            keep.append(bool(np.all(gross_valid[left:right])))
        starts = starts[np.asarray(keep, dtype=bool)]

    return starts


class ResponseDataset(Dataset):
    """
    Response target:
        dT[s:s+H]

    Historical thermal state:
        [T,dT][s-L_T:s]

    Strictly historical driver buffer:
        X[s-lag_max-L_D:s]

    DRC-Net gathers candidate driver segments from this buffer.
    """

    def __init__(
        self,
        prepared: PreparedData,
        starts: np.ndarray,
        cfg: Config,
        driver_source_starts: Optional[np.ndarray] = None,
    ):
        self.p = prepared
        self.starts = starts.astype(np.int64)
        self.cfg = cfg

        if driver_source_starts is None:
            self.driver_source_starts = self.starts.copy()
        else:
            if len(driver_source_starts) != len(starts):
                raise ValueError("driver_source_starts must match starts length.")
            self.driver_source_starts = driver_source_starts.astype(np.int64)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = int(self.starts[idx])
        sd = int(self.driver_source_starts[idx])

        Lt = self.cfg.thermal_context
        Ld = self.cfg.driver_context
        Kmax = self.cfg.lag_max
        H = self.cfg.response_horizon

        thermal = np.stack(
            [
                self.p.T_scaled[s-Lt:s],
                self.p.dT_scaled[s-Lt:s],
            ],
            axis=-1,
        ).astype(np.float32)

        # Strictly historical, from s-Kmax-Ld to s-1.
        driver_buffer = self.p.drivers_scaled[
            sd-Kmax-Ld:sd
        ].astype(np.float32)

        target = self.p.dT_scaled[s:s+H].astype(np.float32)

        return (
            torch.from_numpy(thermal),
            torch.from_numpy(driver_buffer),
            torch.from_numpy(target),
            torch.tensor(s, dtype=torch.long),
        )


def make_loader(
    prepared: PreparedData,
    starts: np.ndarray,
    cfg: Config,
    shuffle: bool,
    driver_source_starts: Optional[np.ndarray] = None,
) -> DataLoader:
    ds = ResponseDataset(
        prepared,
        starts,
        cfg,
        driver_source_starts=driver_source_starts,
    )
    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available() and not cfg.cpu,
        drop_last=False,
    )


# =============================================================================
# 6. Models
# =============================================================================

class GRUEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return self.proj(h[-1])


class DRCNet(nn.Module):
    """
    Thermal-inertia baseline + lag-dependent electrical residual correction.

    baseline:
        R_T = F_T(C_t)

    candidate correction:
        Delta_R_{t,tau} = F_E(C_t, D_{t,tau})

    final response:
        R_hat_t = R_T + sum_tau p_t(tau) Delta_R_{t,tau}

    The baseline branch can be initialized from a pretrained TemperatureOnlyNet
    and frozen so the electrical branch learns only incremental information.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.baseline_frozen = False

        self.driver_names = driver_feature_names(cfg)
        self.driver_dim = len(self.driver_names)

        lag_vals = lag_values(cfg)
        self.register_buffer(
            "lag_values",
            torch.tensor(lag_vals, dtype=torch.long),
        )

        # Strictly causal candidate driver segments:
        # [s-tau-Ld, s-tau)
        gather = []
        for lag in lag_vals:
            start = cfg.lag_max - int(lag)
            gather.append(
                np.arange(start, start + cfg.driver_context)
            )
        gather = np.stack(gather, axis=0)

        self.register_buffer(
            "lag_gather_idx",
            torch.tensor(gather, dtype=torch.long),
        )

        # ---------------------------------------------------------------------
        # Thermal-inertia baseline branch
        # ---------------------------------------------------------------------
        self.thermal_encoder = GRUEncoder(
            input_dim=2,
            hidden_dim=cfg.thermal_hidden,
            latent_dim=cfg.latent_dim,
            dropout=cfg.dropout,
        )

        self.baseline_decoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.latent_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.latent_dim, cfg.response_horizon),
        )

        # ---------------------------------------------------------------------
        # Electrical driver branch
        # ---------------------------------------------------------------------
        self.driver_encoder = GRUEncoder(
            input_dim=self.driver_dim,
            hidden_dim=cfg.driver_hidden,
            latent_dim=cfg.latent_dim,
            dropout=cfg.dropout,
        )

        # ---------------------------------------------------------------------
        # Explicit dynamic-lag matcher
        # ---------------------------------------------------------------------
        if cfg.matcher_mode == "concat":
            self.concat_kernel_scorer = nn.Sequential(
                nn.Linear(2 * cfg.latent_dim, cfg.latent_dim),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.latent_dim, 1),
            )

        elif cfg.matcher_mode == "explicit":
            M = cfg.match_dim

            self.thermal_desc_proj = nn.Sequential(
                nn.Linear(6, M),
                nn.LayerNorm(M),
                nn.GELU(),
            )

            driver_desc_dim = 3 * self.driver_dim
            self.driver_desc_proj = nn.Sequential(
                nn.Linear(driver_desc_dim, M),
                nn.LayerNorm(M),
                nn.GELU(),
            )

            self.thermal_match_proj = nn.Sequential(
                nn.Linear(cfg.latent_dim, M),
                nn.LayerNorm(M),
                nn.GELU(),
            )

            self.driver_match_proj = nn.Sequential(
                nn.Linear(cfg.latent_dim, M),
                nn.LayerNorm(M),
                nn.GELU(),
            )

            scorer_in = 4 * M + 3

            self.explicit_kernel_scorer = nn.Sequential(
                nn.Linear(scorer_in, 2 * M),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(2 * M, M),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(M, 1),
            )
        else:
            raise ValueError(
                f"Unknown matcher_mode: {cfg.matcher_mode}"
            )

        # ---------------------------------------------------------------------
        # Electrical correction decoder
        # ---------------------------------------------------------------------
        # It predicts only the correction to the thermal baseline.
        self.correction_decoder = nn.Sequential(
            nn.Linear(2 * cfg.latent_dim, cfg.latent_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.latent_dim, cfg.latent_dim // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.latent_dim // 2, cfg.response_horizon),
        )

        # Start very close to Temperature-only. The residual branch must earn
        # its contribution from real data instead of corrupting the baseline
        # at initialization.
        final_linear = self.correction_decoder[-1]
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)

    def load_temperature_baseline(
        self,
        temp_model: "TemperatureOnlyNet",
        freeze: bool = True,
    ) -> None:
        """
        Copy the pretrained Temperature-only model into the baseline branch.
        """
        self.thermal_encoder.load_state_dict(
            temp_model.encoder.state_dict()
        )
        self.baseline_decoder.load_state_dict(
            temp_model.decoder.state_dict()
        )

        self.baseline_frozen = bool(freeze)

        if self.baseline_frozen:
            for p in self.thermal_encoder.parameters():
                p.requires_grad = False
            for p in self.baseline_decoder.parameters():
                p.requires_grad = False

    def keep_frozen_baseline_eval(self) -> None:
        """
        model.train() would otherwise turn dropout back on.
        Keep the frozen pretrained baseline deterministic during DRC training.
        """
        if self.baseline_frozen:
            self.thermal_encoder.eval()
            self.baseline_decoder.eval()

    def gather_candidate_segments(
        self,
        driver_buffer: torch.Tensor,
    ) -> torch.Tensor:
        B, _, C = driver_buffer.shape
        K, Ld = self.lag_gather_idx.shape

        idx = self.lag_gather_idx.view(
            1, K, Ld, 1
        ).expand(B, K, Ld, C)

        x = driver_buffer[:, None, :, :].expand(
            B, K, -1, C
        )

        return torch.gather(
            x,
            dim=2,
            index=idx,
        )

    def thermal_descriptors(
        self,
        thermal_context: torch.Tensor,
    ) -> torch.Tensor:
        T = thermal_context[:, :, 0]
        dT = thermal_context[:, :, 1]

        r = min(10, thermal_context.shape[1])

        return torch.stack(
            [
                T[:, -1],
                dT.mean(dim=1),
                dT.std(dim=1, unbiased=False),
                dT[:, -1],
                dT[:, -r:].mean(dim=1),
                T[:, -1] - T[:, -r],
            ],
            dim=-1,
        )

    def driver_descriptors(
        self,
        candidate_segments: torch.Tensor,
    ) -> torch.Tensor:
        mean = candidate_segments.mean(dim=2)
        std = candidate_segments.std(
            dim=2,
            unbiased=False,
        )
        delta = (
            candidate_segments[:, :, -1, :]
            - candidate_segments[:, :, 0, :]
        )

        return torch.cat(
            [mean, std, delta],
            dim=-1,
        )

    def explicit_match_logits(
        self,
        hT: torch.Tensor,
        z: torch.Tensor,
        thermal_context: torch.Tensor,
        candidate_segments: torch.Tensor,
    ) -> torch.Tensor:
        B, K, _ = z.shape

        t_desc = self.thermal_desc_proj(
            self.thermal_descriptors(
                thermal_context
            )
        )

        d_desc = self.driver_desc_proj(
            self.driver_descriptors(
                candidate_segments
            )
        )

        t = (
            self.thermal_match_proj(hT)
            + t_desc
        )
        d = (
            self.driver_match_proj(z)
            + d_desc
        )

        tn = F.normalize(t, dim=-1)
        dn = F.normalize(d, dim=-1)

        trep = tn[:, None, :].expand(
            -1,
            K,
            -1,
        )

        product = trep * dn
        absdiff = torch.abs(trep - dn)
        cosine = torch.sum(
            trep * dn,
            dim=-1,
            keepdim=True,
        )

        lag_norm = (
            self.lag_values.float()
            / max(float(self.cfg.lag_max), 1.0)
        ).view(
            1,
            K,
            1,
        ).expand(B, -1, -1)

        lag_sq = lag_norm * lag_norm

        features = torch.cat(
            [
                trep,
                dn,
                product,
                absdiff,
                cosine,
                lag_norm,
                lag_sq,
            ],
            dim=-1,
        )

        return self.explicit_kernel_scorer(
            features
        ).squeeze(-1)

    def forward(
        self,
        thermal_context: torch.Tensor,
        driver_buffer: torch.Tensor,
        target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = thermal_context.shape[0]
        K = len(self.lag_values)

        # Preserve the exact pretrained baseline when frozen.
        if self.baseline_frozen:
            self.keep_frozen_baseline_eval()
            with torch.no_grad():
                hT = self.thermal_encoder(
                    thermal_context
                )
                baseline = self.baseline_decoder(hT)
        else:
            hT = self.thermal_encoder(
                thermal_context
            )
            baseline = self.baseline_decoder(hT)

        # Candidate electrical histories.
        cand = self.gather_candidate_segments(
            driver_buffer
        )
        _, _, Ld, C = cand.shape

        z = self.driver_encoder(
            cand.reshape(
                B * K,
                Ld,
                C,
            )
        ).reshape(
            B,
            K,
            -1,
        )

        hrep = hT[:, None, :].expand(
            -1,
            K,
            -1,
        )

        # Expected dynamic response kernel p(tau).
        if self.cfg.matcher_mode == "concat":
            logits = self.concat_kernel_scorer(
                torch.cat(
                    [hrep, z],
                    dim=-1,
                )
            ).squeeze(-1)
        else:
            logits = self.explicit_match_logits(
                hT,
                z,
                thermal_context,
                cand,
            )

        if self.cfg.kernel_mode == "soft":
            p = torch.softmax(
                logits,
                dim=-1,
            )

        elif self.cfg.kernel_mode == "uniform":
            p = torch.ones_like(
                logits
            ) / logits.shape[-1]

        elif self.cfg.kernel_mode == "fixed":
            lag_distance = torch.abs(
                self.lag_values
                - int(
                    self.cfg.fixed_lag_value
                )
            )
            fixed_idx = int(
                torch.argmin(
                    lag_distance
                ).item()
            )
            p = torch.zeros_like(
                logits
            )
            p[:, fixed_idx] = 1.0

        else:
            raise ValueError(
                f"Unknown kernel_mode: {self.cfg.kernel_mode}"
            )

        # Lag-dependent electrical correction.
        correction_pair = torch.cat(
            [hrep, z],
            dim=-1,
        )

        candidate_correction = self.correction_decoder(
            correction_pair.reshape(
                B * K,
                -1,
            )
        ).reshape(
            B,
            K,
            self.cfg.response_horizon,
        )

        weighted_correction = torch.sum(
            p.unsqueeze(-1)
            * candidate_correction,
            dim=1,
        )

        pred = baseline + weighted_correction

        # Complete response associated with every candidate lag.
        candidate_pred = (
            baseline[:, None, :]
            + candidate_correction
        )

        out = {
            "baseline": baseline,
            "candidate_correction": candidate_correction,
            "weighted_correction": weighted_correction,
            "candidate_pred": candidate_pred,
            "pred": pred,
            "p": p,
            "kernel_logits": logits,
        }

        if target is not None:
            e = candidate_energy(
                candidate_pred,
                target,
                self.cfg.shape_weight,
            )

            # Relative response evidence inside each window.
            e_center = (
                e
                - e.mean(
                    dim=-1,
                    keepdim=True,
                )
            )
            e_scale = e.std(
                dim=-1,
                keepdim=True,
                unbiased=False,
            ).clamp_min(1e-4)

            evidence_logits = (
                -e_center
                / e_scale
                / self.cfg.evidence_temperature
            )

            q = torch.softmax(
                evidence_logits,
                dim=-1,
            )

            out["candidate_energy"] = e
            out["q"] = q
            out["evidence_logits"] = evidence_logits

        return out


class TemperatureOnlyNet(nn.Module):
    """
    Fair thermal-history-only control model.

    It uses the same thermal encoder capacity as DRC-Net but no electrical input.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.encoder = GRUEncoder(
            input_dim=2,
            hidden_dim=cfg.thermal_hidden,
            latent_dim=cfg.latent_dim,
            dropout=cfg.dropout,
        )
        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.latent_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.latent_dim, cfg.response_horizon),
        )

    def forward(self, thermal_context: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(thermal_context))




def architecture_spec(cfg: Config) -> Dict[str, Any]:
    """Machine-readable network map used to draw the paper architecture."""
    lags = lag_values(cfg).tolist()
    K = len(lags)
    driver_dim = len(driver_feature_names(cfg))
    scorer_in = 4 * cfg.match_dim + 3

    return {
        "model_name": "DRC-Net",
        "paper_scope": (
            "Dynamic electro-thermal response alignment and response-consistency "
            "anomaly detection"
        ),
        "main_input": {
            "thermal_context": {
                "shape": [cfg.thermal_context, 2],
                "channels": ["T", "dT"],
                "role": "thermal-inertia state",
            },
            "electrical_driver_buffer": {
                "shape": [cfg.lag_max + cfg.driver_context, driver_dim],
                "channels": driver_feature_names(cfg),
                "role": "strictly historical multivariate electrical driver",
            },
        },
        "candidate_lag_grid_min": lags,
        "number_of_lag_candidates": K,
        "modules": [
            {
                "id": "thermal_encoder",
                "layers": [
                    f"GRU(input=2, hidden={cfg.thermal_hidden})",
                    f"Linear({cfg.thermal_hidden}->{cfg.latent_dim})",
                    f"LayerNorm({cfg.latent_dim})",
                    "GELU",
                    f"Dropout({cfg.dropout})",
                ],
                "output": f"h_T in R^{cfg.latent_dim}",
                "reason": (
                    "Compress the recent thermal trajectory into a state vector "
                    "that represents thermal inertia before electrical correction."
                ),
            },
            {
                "id": "thermal_baseline_decoder",
                "layers": [
                    f"Linear({cfg.latent_dim}->{cfg.latent_dim})",
                    "GELU",
                    f"Dropout({cfg.dropout})",
                    f"Linear({cfg.latent_dim}->{cfg.response_horizon})",
                ],
                "output": "R_T",
                "reason": (
                    "Provide an explicit thermal-only reference response. It is "
                    "pretrained and then frozen, so the electrical branch must "
                    "learn only incremental explanatory information."
                ),
            },
            {
                "id": "candidate_segment_gather",
                "operation": (
                    "For each tau, gather [s-tau-L_D, s-tau) from the historical "
                    "driver buffer."
                ),
                "output_shape": [K, cfg.driver_context, driver_dim],
                "reason": (
                    "Turn dynamic lag estimation into an explicit set of causal "
                    "candidate driver-response alignments."
                ),
            },
            {
                "id": "shared_driver_encoder",
                "layers": [
                    f"GRU(input={driver_dim}, hidden={cfg.driver_hidden})",
                    f"Linear({cfg.driver_hidden}->{cfg.latent_dim})",
                    f"LayerNorm({cfg.latent_dim})",
                    "GELU",
                    f"Dropout({cfg.dropout})",
                ],
                "output": f"z_tau in R^{cfg.latent_dim} for each tau",
                "reason": (
                    "Use one shared encoder for every lag so candidate lags differ "
                    "only by temporal alignment, not by separate model capacity."
                ),
            },
            {
                "id": "explicit_dynamic_lag_matcher",
                "thermal_descriptor": "6 statistics -> Linear(6->match_dim)",
                "driver_descriptor": (
                    f"mean/std/end-start over {driver_dim} channels -> "
                    f"Linear({3*driver_dim}->{cfg.match_dim})"
                ),
                "latent_projection": (
                    f"h_T and z_tau: Linear({cfg.latent_dim}->{cfg.match_dim})"
                ),
                "pair_features": [
                    "normalized thermal state",
                    "normalized driver state",
                    "elementwise product",
                    "absolute difference",
                    "cosine similarity",
                    "normalized lag",
                    "squared normalized lag",
                ],
                "scorer_layers": [
                    f"Linear({scorer_in}->{2*cfg.match_dim})",
                    "GELU",
                    f"Dropout({cfg.dropout})",
                    f"Linear({2*cfg.match_dim}->{cfg.match_dim})",
                    "GELU",
                    f"Dropout({cfg.dropout})",
                    f"Linear({cfg.match_dim}->1)",
                    f"Softmax over {K} lag candidates",
                ],
                "output": "p_t(tau)",
                "reason": (
                    "Estimate a state-conditioned DISTRIBUTED lag instead of a "
                    "single hard delay; explicit pair features make the thermal-"
                    "driver compatibility link visible in the network diagram."
                ),
            },
            {
                "id": "lag_conditioned_electrical_correction",
                "input": "concat(h_T, z_tau)",
                "layers": [
                    f"Linear({2*cfg.latent_dim}->{cfg.latent_dim})",
                    "GELU",
                    f"Dropout({cfg.dropout})",
                    f"Linear({cfg.latent_dim}->{cfg.latent_dim//2})",
                    "GELU",
                    f"Dropout({cfg.dropout})",
                    f"Linear({cfg.latent_dim//2}->{cfg.response_horizon})",
                ],
                "output": "Delta_R_E(tau)",
                "reason": (
                    "Predict how each causally aligned electrical segment modifies "
                    "the same thermal baseline over the future response horizon."
                ),
            },
            {
                "id": "soft_lag_aggregation",
                "equation": "Delta_R_E = sum_tau p_t(tau) * Delta_R_E(tau)",
                "reason": (
                    "Preserve uncertainty/multi-lag influence and avoid unstable "
                    "hard reindexing."
                ),
            },
            {
                "id": "final_response",
                "equation": "R_hat = R_T + Delta_R_E",
                "output": f"future dT response of length {cfg.response_horizon}",
                "reason": (
                    "Keep thermal inertia and electrical incremental response as "
                    "separate, auditable paths with a single additive junction."
                ),
            },
            {
                "id": "anomaly_score",
                "equation": "S_t = RMSE(R_t, R_hat_t)",
                "calibration": (
                    "chronological validation-only empirical upper-tail calibration; "
                    f"operating quantile={cfg.anomaly_threshold_quantile}"
                ),
                "availability": (
                    f"requires the {cfg.response_horizon}-sample response window; "
                    "score timestamp should be placed at response-window end"
                ),
                "reason": (
                    "Use the dynamically aligned response model itself as the "
                    "consistency reference; no unsupported extra relation detector."
                ),
            },
        ],
        "training_only_auxiliary_branch": {
            "name": "purged cross-fitted lag-evidence regularization",
            "role": (
                "Provide q_target(tau) on TRAIN/validation to stabilize p_t(tau). "
                "It never contributes to the test anomaly score."
            ),
            "evidence_model": (
                "TRAIN-only shared Ridge map from lagged raw electrical descriptors "
                "to the response residual left by the frozen thermal baseline"
            ),
            "loss_link": "KL(q_target || p) with confidence weighting",
            "figure_guidance": (
                "Draw this as a dashed training-only supervision arrow into the "
                "soft lag kernel; do not place it on the inference path."
            ),
        },
        "contribution_map": {
            "C1": (
                "Thermal baseline plus incremental electrical response correction; "
                "tested against Temperature-only."
            ),
            "C2": (
                "State-conditioned joint multivariate soft distributed lag kernel; "
                "tested against hard/uniform/fixed lag and matcher/kernel ablations."
            ),
            "C3": (
                "Validation-calibrated dynamic-aligned response residual for anomaly "
                "detection; no independent relation-score claim."
            ),
        },
        "drawing_warning": (
            "The implementation learns one JOINT lag kernel over the six-channel "
            "electrical segment. Do not draw separate tau_A/tau_B/tau_C heads unless "
            "the code is changed accordingly."
        ),
    }


@torch.no_grad()
def architecture_integrity_check(
    drc: DRCNet,
    temp: TemperatureOnlyNet,
    loader: DataLoader,
    device: torch.device,
    cfg: Config,
) -> Dict[str, Any]:
    """Executable checks that the paper diagram matches the actual connections."""
    drc.eval()
    temp.eval()

    thermal, driver_buf, target, _ = next(iter(loader))
    thermal = thermal[: min(8, len(thermal))].to(device)
    driver_buf = driver_buf[: len(thermal)].to(device)
    target = target[: len(thermal)].to(device)

    out_none = drc(
        thermal,
        driver_buf,
        target=None,
    )
    out_target = drc(
        thermal,
        driver_buf,
        target=target,
    )
    temp_pred = temp(thermal)

    p = out_none["p"]
    corr = out_none["candidate_correction"]
    baseline = out_none["baseline"]
    weighted = out_none["weighted_correction"]
    pred = out_none["pred"]
    candidate_pred = out_none["candidate_pred"]

    weighted_rebuilt = torch.sum(
        p.unsqueeze(-1) * corr,
        dim=1,
    )

    checks = {
        "thermal_input_shape": list(thermal.shape),
        "driver_buffer_shape": list(driver_buf.shape),
        "target_shape": list(target.shape),
        "number_of_lag_candidates": int(p.shape[1]),
        "driver_feature_names": list(drc.driver_names),
        "soft_kernel_sum_max_abs_error": float(
            torch.max(
                torch.abs(
                    p.sum(dim=1) - 1.0
                )
            ).cpu()
        ),
        "baseline_matches_pretrained_temperature_max_abs_error": float(
            torch.max(
                torch.abs(
                    baseline - temp_pred
                )
            ).cpu()
        ),
        "weighted_correction_reconstruction_max_abs_error": float(
            torch.max(
                torch.abs(
                    weighted - weighted_rebuilt
                )
            ).cpu()
        ),
        "final_additive_link_max_abs_error": float(
            torch.max(
                torch.abs(
                    pred - (baseline + weighted)
                )
            ).cpu()
        ),
        "candidate_additive_link_max_abs_error": float(
            torch.max(
                torch.abs(
                    candidate_pred - baseline[:, None, :] - corr
                )
            ).cpu()
        ),
        "prediction_target_independence_max_abs_error": float(
            torch.max(
                torch.abs(
                    out_none["pred"] - out_target["pred"]
                )
            ).cpu()
        ),
        "kernel_target_independence_max_abs_error": float(
            torch.max(
                torch.abs(
                    out_none["p"] - out_target["p"]
                )
            ).cpu()
        ),
        "thermal_baseline_frozen": bool(
            all(
                not p_.requires_grad
                for p_ in list(drc.thermal_encoder.parameters())
                + list(drc.baseline_decoder.parameters())
            )
        ),
        "lag_gather_min_index": int(drc.lag_gather_idx.min().item()),
        "lag_gather_max_index": int(drc.lag_gather_idx.max().item()),
        "expected_driver_buffer_length": int(
            cfg.lag_max + cfg.driver_context
        ),
    }

    tol = 1e-5
    checks["all_core_connections_pass"] = bool(
        checks["soft_kernel_sum_max_abs_error"] < tol
        and checks["baseline_matches_pretrained_temperature_max_abs_error"] < tol
        and checks["weighted_correction_reconstruction_max_abs_error"] < tol
        and checks["final_additive_link_max_abs_error"] < tol
        and checks["candidate_additive_link_max_abs_error"] < tol
        and checks["prediction_target_independence_max_abs_error"] < tol
        and checks["kernel_target_independence_max_abs_error"] < tol
        and checks["thermal_baseline_frozen"]
        and checks["lag_gather_min_index"] >= 0
        and checks["lag_gather_max_index"] < checks["expected_driver_buffer_length"]
    )

    return checks


# =============================================================================
# 7. DRC objective
# =============================================================================

def cosine_shape_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    y = target[:, None, :].expand_as(pred)

    dot = torch.sum(pred * y, dim=-1)
    npred = torch.sqrt(
        torch.sum(pred * pred, dim=-1) + eps
    )
    ny = torch.sqrt(
        torch.sum(y * y, dim=-1) + eps
    )

    cos = dot / (npred * ny + eps)
    return 1.0 - torch.clamp(cos, -1.0, 1.0)


def candidate_energy(
    candidate_pred: torch.Tensor,
    target: torch.Tensor,
    shape_weight: float,
) -> torch.Tensor:
    y = target[:, None, :].expand_as(candidate_pred)

    huber = F.smooth_l1_loss(
        candidate_pred,
        y,
        reduction="none",
    ).mean(dim=-1)

    shape = cosine_shape_error(
        candidate_pred,
        target,
    )

    return huber + shape_weight * shape


def kernel_curvature_penalty(p: torch.Tensor) -> torch.Tensor:
    if p.shape[1] < 3:
        return p.new_tensor(0.0)

    d2 = p[:, 2:] - 2*p[:, 1:-1] + p[:, :-2]
    return torch.mean(d2*d2)


def drc_loss(
    out: Dict[str, torch.Tensor],
    target: torch.Tensor,
    cfg: Config,
    q_target: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Baseline-correction objective.

    p is trained against an externally constructed TRAIN-only lag-evidence
    target when available. This removes the previous circular dependence in
    which q was generated by the same candidate decoder being optimized.
    """
    p = out["p"]
    e = out["candidate_energy"]
    pred = out["pred"]
    baseline = out["baseline"]
    correction = out["candidate_correction"]

    loss_mix = F.smooth_l1_loss(
        pred,
        target,
    )

    energy = -cfg.beta * torch.logsumexp(
        torch.log(p + 1e-12)
        - e / cfg.beta,
        dim=-1,
    )
    loss_energy = energy.mean()

    if q_target is None:
        q_det = out["q"].detach()
    else:
        q_det = q_target.detach()

    per_sample_kernel_kl = torch.sum(
        q_det * (
            torch.log(q_det + 1e-12)
            - torch.log(p + 1e-12)
        ),
        dim=-1,
    )

    K = q_det.shape[1]
    q_entropy = -torch.sum(
        q_det * torch.log(q_det + 1e-12),
        dim=-1,
    )

    q_confidence = (
        1.0
        - q_entropy / math.log(K)
    ).detach().clamp_min(0.05)

    loss_kernel = torch.sum(
        q_confidence
        * per_sample_kernel_kl
    ) / torch.sum(q_confidence)

    loss_residual = torch.mean(
        torch.abs(correction)
    )
    loss_curv = kernel_curvature_penalty(p)

    loss_baseline = F.smooth_l1_loss(
        baseline,
        target,
    )

    total = (
        cfg.lambda_mix * loss_mix
        + cfg.lambda_energy * loss_energy
        + cfg.lambda_kernel_match * loss_kernel
        + cfg.lambda_residual * loss_residual
        + cfg.lambda_curvature * loss_curv
    )

    parts = {
        "total": float(total.detach().cpu()),
        "mix": float(loss_mix.detach().cpu()),
        "energy": float(loss_energy.detach().cpu()),
        "kernel_match": float(loss_kernel.detach().cpu()),
        "residual": float(loss_residual.detach().cpu()),
        "baseline": float(loss_baseline.detach().cpu()),
        "q_confidence": float(
            q_confidence.mean().detach().cpu()
        ),
        "curvature": float(loss_curv.detach().cpu()),
    }

    return total, parts


# =============================================================================
# 8. Training
# =============================================================================

@torch.no_grad()
def eval_drc_loss(
    model: DRCNet,
    loader: DataLoader,
    device: torch.device,
    cfg: Config,
    q_target_lookup: Optional[np.ndarray] = None,
) -> float:
    model.eval()
    values = []

    for thermal, driver_buf, target, starts in loader:
        thermal = thermal.to(device)
        driver_buf = driver_buf.to(device)
        target = target.to(device)

        out = model(
            thermal,
            driver_buf,
            target,
        )

        q_target = None
        if q_target_lookup is not None:
            q_target = torch.from_numpy(
                q_target_lookup[
                    starts.numpy()
                ].astype(np.float32)
            ).to(device)

        loss, _ = drc_loss(
            out,
            target,
            cfg,
            q_target=q_target,
        )
        values.append(
            float(loss.cpu())
        )

    return float(np.mean(values))


def train_drc(
    model: DRCNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg: Config,
    outdir: Path,
    train_q_lookup: Optional[np.ndarray] = None,
    val_q_lookup: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    best = float("inf")
    bad = 0
    history = []
    ckpt = outdir / "drc_best_model.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        model.keep_frozen_baseline_eval()

        accum = {
            "total": [],
            "mix": [],
            "energy": [],
            "kernel_match": [],
            "residual": [],
            "baseline": [],
            "q_confidence": [],
            "curvature": [],
        }

        t0 = time.time()

        for thermal, driver_buf, target, starts in train_loader:
            thermal = thermal.to(device)
            driver_buf = driver_buf.to(device)
            target = target.to(device)

            opt.zero_grad(set_to_none=True)

            out = model(
                thermal,
                driver_buf,
                target,
            )
            q_target = None
            if train_q_lookup is not None:
                q_target = torch.from_numpy(
                    train_q_lookup[
                        starts.numpy()
                    ].astype(np.float32)
                ).to(device)

            loss, parts = drc_loss(
                out,
                target,
                cfg,
                q_target=q_target,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )
            opt.step()

            for k, v in parts.items():
                accum[k].append(v)

        val = eval_drc_loss(
            model,
            val_loader,
            device,
            cfg,
            q_target_lookup=val_q_lookup,
        )

        row = {
            "epoch": epoch,
            "train_total": np.mean(accum["total"]),
            "train_mix": np.mean(accum["mix"]),
            "train_energy": np.mean(accum["energy"]),
            "train_kernel_match": np.mean(accum["kernel_match"]),
            "train_residual": np.mean(accum["residual"]),
            "train_baseline": np.mean(accum["baseline"]),
            "train_q_confidence": np.mean(accum["q_confidence"]),
            "train_curvature": np.mean(accum["curvature"]),
            "val_total": val,
            "seconds": time.time() - t0,
        }
        history.append(row)

        print(
            f"[DRC] epoch {epoch:03d} | "
            f"train={row['train_total']:.6f} | "
            f"val={val:.6f}"
        )

        if val < best - 1e-6:
            best = val
            bad = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(cfg),
                    "best_val": best,
                    "epoch": epoch,
                },
                ckpt,
            )
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"[DRC] early stopping at epoch {epoch}")
                break

    hist = pd.DataFrame(history)
    hist.to_csv(
        outdir / "drc_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    saved = torch.load(ckpt, map_location=device)
    model.load_state_dict(saved["model_state"])

    print(
        f"[DRC] loaded best epoch={saved['epoch']}, "
        f"val={saved['best_val']:.6f}"
    )

    return hist


@torch.no_grad()
def eval_temp_loss(
    model: TemperatureOnlyNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    vals = []

    for thermal, _, target, _ in loader:
        thermal = thermal.to(device)
        target = target.to(device)

        pred = model(thermal)
        loss = F.smooth_l1_loss(pred, target)
        vals.append(float(loss.cpu()))

    return float(np.mean(vals))


def train_temp_only(
    model: TemperatureOnlyNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg: Config,
    outdir: Path,
) -> pd.DataFrame:
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    best = float("inf")
    bad = 0
    history = []
    ckpt = outdir / "temp_only_best_model.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        vals = []
        t0 = time.time()

        for thermal, _, target, _ in train_loader:
            thermal = thermal.to(device)
            target = target.to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(thermal)
            loss = F.smooth_l1_loss(pred, target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )
            opt.step()

            vals.append(float(loss.detach().cpu()))

        val = eval_temp_loss(
            model,
            val_loader,
            device,
        )

        row = {
            "epoch": epoch,
            "train_total": float(np.mean(vals)),
            "val_total": val,
            "seconds": time.time() - t0,
        }
        history.append(row)

        print(
            f"[T-only] epoch {epoch:03d} | "
            f"train={row['train_total']:.6f} | "
            f"val={val:.6f}"
        )

        if val < best - 1e-6:
            best = val
            bad = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(cfg),
                    "best_val": best,
                    "epoch": epoch,
                },
                ckpt,
            )
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"[T-only] early stopping at epoch {epoch}")
                break

    hist = pd.DataFrame(history)
    hist.to_csv(
        outdir / "temp_only_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    saved = torch.load(ckpt, map_location=device)
    model.load_state_dict(saved["model_state"])

    print(
        f"[T-only] loaded best epoch={saved['epoch']}, "
        f"val={saved['best_val']:.6f}"
    )

    return hist


# =============================================================================
# 9. Inference
# =============================================================================

@torch.no_grad()
def infer_drc(
    model: DRCNet,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()

    store = {
        "starts": [],
        "target": [],
        "baseline": [],
        "weighted_correction": [],
        "candidate_correction": [],
        "pred": [],
        "p": [],
        "q": [],
        "candidate_pred": [],
        "candidate_energy": [],
    }

    for thermal, driver_buf, target, starts in loader:
        thermal = thermal.to(device)
        driver_buf = driver_buf.to(device)
        target = target.to(device)

        out = model(
            thermal,
            driver_buf,
            target,
        )

        store["starts"].append(
            starts.numpy()
        )
        store["target"].append(
            target.cpu().numpy()
        )
        store["baseline"].append(
            out["baseline"].cpu().numpy()
        )
        store["weighted_correction"].append(
            out["weighted_correction"].cpu().numpy()
        )
        store["candidate_correction"].append(
            out["candidate_correction"].cpu().numpy()
        )
        store["pred"].append(
            out["pred"].cpu().numpy()
        )
        store["p"].append(
            out["p"].cpu().numpy()
        )
        store["q"].append(
            out["q"].cpu().numpy()
        )
        store["candidate_pred"].append(
            out["candidate_pred"].cpu().numpy()
        )
        store["candidate_energy"].append(
            out["candidate_energy"].cpu().numpy()
        )

    return {
        k: np.concatenate(v, axis=0)
        for k, v in store.items()
    }


@torch.no_grad()
def infer_temp_only(
    model: TemperatureOnlyNet,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()

    starts_all = []
    target_all = []
    pred_all = []

    for thermal, _, target, starts in loader:
        thermal = thermal.to(device)

        pred = model(thermal)

        starts_all.append(starts.numpy())
        target_all.append(target.numpy())
        pred_all.append(pred.cpu().numpy())

    return {
        "starts": np.concatenate(starts_all),
        "target": np.concatenate(target_all),
        "pred": np.concatenate(pred_all),
    }


# =============================================================================
# 10. Metrics
# =============================================================================

def inverse_dt(
    x_scaled: np.ndarray,
    stats: RobustStats,
) -> np.ndarray:
    return (
        x_scaled * float(stats.scale[0])
        + float(stats.center[0])
    )


def regression_metrics(
    target_scaled: np.ndarray,
    pred_scaled: np.ndarray,
    dt_stats: RobustStats,
) -> Dict[str, float]:
    y = inverse_dt(target_scaled, dt_stats).reshape(-1)
    p = inverse_dt(pred_scaled, dt_stats).reshape(-1)

    err = p - y

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))

    denom = float(np.sum((y - np.mean(y))**2))
    if denom < 1e-12:
        r2 = float("nan")
    else:
        r2 = float(
            1.0 - np.sum((y-p)**2)/denom
        )

    return {
        "MAE_dT_degC_per_min": mae,
        "RMSE_dT_degC_per_min": rmse,
        "R2": r2,
    }


def select_fixed_lag_on_validation(
    val_result: Dict[str, np.ndarray],
    dt_stats: RobustStats,
) -> Tuple[int, np.ndarray]:
    """
    Select ONE fixed lag using validation data only.
    Test data are never used for this choice.
    """
    y = inverse_dt(
        val_result["target"],
        dt_stats,
    )
    cand = inverse_dt(
        val_result["candidate_pred"],
        dt_stats,
    )

    # [N, K]
    mse = np.mean(
        (cand - y[:, None, :])**2,
        axis=-1,
    )

    mean_mse = mse.mean(axis=0)
    idx = int(np.argmin(mean_mse))
    return idx, mean_mse


def strategy_predictions(
    result: Dict[str, np.ndarray],
    fixed_idx: int,
) -> Dict[str, np.ndarray]:
    """
    Contribution-aligned lag baselines.

    No test-target-selected strategy is reported.
    """
    p = result["p"]
    baseline = result["baseline"]
    corr = result["candidate_correction"]

    soft = result["pred"]

    hard_idx = np.argmax(
        p,
        axis=1,
    )
    hard = (
        baseline
        + corr[
            np.arange(len(corr)),
            hard_idx,
        ]
    )

    uniform = (
        baseline
        + corr.mean(axis=1)
    )

    fixed = (
        baseline
        + corr[:, fixed_idx, :]
    )

    return {
        "DRC_soft_dynamic_kernel": soft,
        "DRC_hard_lag_selection": hard,
        "DRC_uniform_lag_aggregation": uniform,
        "DRC_validation_fixed_lag": fixed,
    }


# =============================================================================
# 11. Kernel diagnostics
# =============================================================================

def entropy(x: np.ndarray) -> np.ndarray:
    return -np.sum(
        x * np.log(x + 1e-12),
        axis=1,
    )


def expected_lag(
    x: np.ndarray,
    lag_vals: np.ndarray,
) -> np.ndarray:
    return np.sum(
        x * lag_vals[None, :],
        axis=1,
    )


def kl_q_p(
    q: np.ndarray,
    p: np.ndarray,
) -> np.ndarray:
    return np.sum(
        q * (
            np.log(q + 1e-12)
            - np.log(p + 1e-12)
        ),
        axis=1,
    )


def candidate_spread_raw(
    candidate_pred_scaled: np.ndarray,
    dt_stats: RobustStats,
) -> np.ndarray:
    """
    Mean response range across lag candidates for each window, in degC/min.
    If this is almost zero everywhere, candidate lags are not distinguishable.
    """
    c = inverse_dt(
        candidate_pred_scaled,
        dt_stats,
    )

    spread = (
        c.max(axis=1)
        - c.min(axis=1)
    ).mean(axis=1)

    return spread


def build_window_diagnostics(
    result: Dict[str, np.ndarray],
    prepared: PreparedData,
    cfg: Config,
) -> pd.DataFrame:
    """
    Diagnostics that can legitimately be interpreted without test-target-selected labels.
    """
    lags = lag_values(cfg)
    p = result["p"]
    q = result["q"]

    ent_p = entropy(p)
    ent_q = entropy(q)
    norm = math.log(len(lags))

    top2 = np.sort(p, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]

    spread = candidate_spread_raw(
        result["candidate_pred"],
        prepared.dt_stats,
    )

    exp_p = expected_lag(p, lags)
    exp_q = expected_lag(q, lags)

    starts = result["starts"]
    end_idx = np.minimum(
        starts + cfg.response_horizon - 1,
        len(prepared.time) - 1,
    )

    return pd.DataFrame({
        "start_index": starts,
        "window_start_time": pd.to_datetime(
            prepared.time[starts]
        ),
        "score_time": pd.to_datetime(
            prepared.time[end_idx]
        ),
        "expected_lag_p_min": exp_p,
        "expected_lag_q_min": exp_q,
        "p_entropy_normalized": ent_p / norm,
        "q_entropy_normalized": ent_q / norm,
        "p_top1_weight": p.max(axis=1),
        "q_top1_weight": q.max(axis=1),
        "p_top1_top2_margin": margin,
        "KL_q_to_p": kl_q_p(q, p),
        "candidate_response_spread_degC_per_min": spread,
    })


def kernel_summary(
    diag: pd.DataFrame,
    result: Dict[str, np.ndarray],
    prepared: PreparedData,
    cfg: Config,
) -> pd.DataFrame:
    y_raw = inverse_dt(
        result["target"],
        prepared.dt_stats,
    )
    target_std = float(np.std(y_raw))

    spread_mean = float(
        diag[
            "candidate_response_spread_degC_per_min"
        ].mean()
    )

    exp_lag = diag[
        "expected_lag_p_min"
    ].to_numpy()

    lag_changes = np.abs(
        np.diff(exp_lag)
    )

    rows = [
        (
            "mean_normalized_p_entropy",
            float(
                diag["p_entropy_normalized"].mean()
            ),
            "1.0 is a perfectly uniform lag kernel."
        ),
        (
            "mean_normalized_q_entropy",
            float(
                diag["q_entropy_normalized"].mean()
            ),
            "Descriptive response-evidence concentration."
        ),
        (
            "mean_p_top1_weight",
            float(
                diag["p_top1_weight"].mean()
            ),
            "Uniform reference = 1 / number_of_lags."
        ),
        (
            "mean_p_top1_top2_margin",
            float(
                diag[
                    "p_top1_top2_margin"
                ].mean()
            ),
            "Expected-lag top-1 separation."
        ),
        (
            "expected_lag_std_min",
            float(np.std(exp_lag)),
            "Temporal variability of expected lag."
        ),
        (
            "mean_abs_expected_lag_change_min",
            float(np.mean(lag_changes))
            if len(lag_changes)
            else float("nan"),
            "Adjacent-window expected-lag variation."
        ),
        (
            "mean_candidate_response_spread_degC_per_min",
            spread_mean,
            "Lag-dependent candidate response diversity."
        ),
        (
            "target_response_std_degC_per_min",
            target_std,
            "Reference response scale."
        ),
        (
            "candidate_spread_to_target_std_ratio",
            spread_mean
            / max(target_std, 1e-12),
            "Near zero suggests the electrical lag branch is being ignored."
        ),
        (
            "mean_KL_q_to_p",
            float(
                diag["KL_q_to_p"].mean()
            ),
            "Normal expected/evidence relation mismatch."
        ),
    ]

    return pd.DataFrame(
        rows,
        columns=[
            "diagnostic",
            "value",
            "meaning",
        ],
    )




def electrical_correction_summary(
    result: Dict[str, np.ndarray],
    prepared: PreparedData,
) -> pd.DataFrame:
    """
    Quantify whether the electrical branch adds incremental information beyond
    the frozen thermal-inertia baseline.
    """
    baseline = inverse_dt(
        result["baseline"],
        prepared.dt_stats,
    )
    final = inverse_dt(
        result["pred"],
        prepared.dt_stats,
    )
    target_raw = inverse_dt(
        result["target"],
        prepared.dt_stats,
    )

    # Difference is scale-only; the inverse-transform center cancels.
    correction_raw = (
        result["weighted_correction"]
        * float(prepared.dt_stats.scale[0])
    )

    candidate_correction_raw = (
        result["candidate_correction"]
        * float(prepared.dt_stats.scale[0])
    )

    baseline_rmse = float(
        np.sqrt(
            np.mean(
                (baseline - target_raw) ** 2
            )
        )
    )
    final_rmse = float(
        np.sqrt(
            np.mean(
                (final - target_raw) ** 2
            )
        )
    )

    mean_abs_corr = float(
        np.mean(
            np.abs(correction_raw)
        )
    )
    target_std = float(
        np.std(target_raw)
    )

    candidate_corr_spread = float(
        np.mean(
            candidate_correction_raw.max(axis=1)
            - candidate_correction_raw.min(axis=1)
        )
    )

    rows = [
        (
            "baseline_RMSE_degC_per_min",
            baseline_rmse,
            "Frozen thermal-inertia baseline performance."
        ),
        (
            "full_RMSE_degC_per_min",
            final_rmse,
            "Thermal baseline plus dynamic electrical correction."
        ),
        (
            "full_vs_baseline_RMSE_relative_improvement",
            (baseline_rmse - final_rmse)
            / max(baseline_rmse, 1e-12),
            "Positive means electrical correction improves the exact copied baseline."
        ),
        (
            "mean_abs_weighted_electrical_correction_degC_per_min",
            mean_abs_corr,
            "Average magnitude of learned electrical correction."
        ),
        (
            "target_response_std_degC_per_min",
            target_std,
            "Reference response scale."
        ),
        (
            "electrical_correction_to_target_std_ratio",
            mean_abs_corr
            / max(target_std, 1e-12),
            "Relative correction magnitude."
        ),
        (
            "mean_candidate_correction_spread_degC_per_min",
            candidate_corr_spread,
            "Lag-dependent correction diversity."
        ),
    ]

    return pd.DataFrame(
        rows,
        columns=[
            "diagnostic",
            "value",
            "meaning",
        ],
    )



# =============================================================================
# 13. Mechanism gate
# =============================================================================

def build_mechanism_gate(
    comparison: pd.DataFrame,
    kernel_sum: pd.DataFrame,
    correction_sum: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """
    Directional contribution checks only.

    These are NOT final-paper statistical conclusions. Cross-month / multi-seed
    experiments are still required before publication claims are made.
    """
    def row_for(method: str) -> pd.Series:
        x = comparison.loc[
            comparison["method"] == method
        ]
        if len(x) != 1:
            raise ValueError(
                f"Missing comparison row: {method}"
            )
        return x.iloc[0]

    full = row_for(
        "DRC_soft_dynamic_kernel"
    )
    temp = row_for(
        "Temperature_only"
    )
    fixed = row_for(
        "DRC_validation_fixed_lag"
    )
    uniform = row_for(
        "DRC_uniform_lag_aggregation"
    )
    hard = row_for(
        "DRC_hard_lag_selection"
    )

    ks = dict(
        zip(
            kernel_sum["diagnostic"],
            kernel_sum["value"],
        )
    )
    cs = dict(
        zip(
            correction_sum["diagnostic"],
            correction_sum["value"],
        )
    )

    def rel_imp(ref, fullv):
        return (
            float(ref) - float(fullv)
        ) / max(float(ref), 1e-12)

    rows = [
        {
            "contribution": "C1_electrical_dynamic_correction",
            "check": "Full_vs_temperature_only_RMSE",
            "relative_improvement": rel_imp(
                temp["RMSE_dT_degC_per_min"],
                full["RMSE_dT_degC_per_min"],
            ),
            "direction_ok": bool(
                full["RMSE_dT_degC_per_min"]
                < temp["RMSE_dT_degC_per_min"]
            ),
        },
        {
            "contribution": "C1_electrical_dynamic_correction",
            "check": "Full_vs_exact_copied_baseline_RMSE",
            "relative_improvement": float(
                cs[
                    "full_vs_baseline_RMSE_relative_improvement"
                ]
            ),
            "direction_ok": bool(
                float(
                    cs[
                        "full_vs_baseline_RMSE_relative_improvement"
                    ]
                ) > 0
            ),
        },
        {
            "contribution": "C2_dynamic_lag_kernel",
            "check": "Soft_vs_validation_fixed",
            "relative_improvement": rel_imp(
                fixed["RMSE_dT_degC_per_min"],
                full["RMSE_dT_degC_per_min"],
            ),
            "direction_ok": bool(
                full["RMSE_dT_degC_per_min"]
                < fixed["RMSE_dT_degC_per_min"]
            ),
        },
        {
            "contribution": "C2_dynamic_lag_kernel",
            "check": "Soft_vs_uniform",
            "relative_improvement": rel_imp(
                uniform["RMSE_dT_degC_per_min"],
                full["RMSE_dT_degC_per_min"],
            ),
            "direction_ok": bool(
                full["RMSE_dT_degC_per_min"]
                < uniform["RMSE_dT_degC_per_min"]
            ),
        },
        {
            "contribution": "C2_dynamic_lag_kernel",
            "check": "Soft_vs_hard",
            "relative_improvement": rel_imp(
                hard["RMSE_dT_degC_per_min"],
                full["RMSE_dT_degC_per_min"],
            ),
            "direction_ok": bool(
                full["RMSE_dT_degC_per_min"]
                < hard["RMSE_dT_degC_per_min"]
            ),
        },
        {
            "contribution": "C2_dynamic_lag_kernel",
            "check": "Kernel_nonuniformity",
            "relative_improvement": float("nan"),
            "direction_ok": bool(
                float(
                    ks["mean_normalized_p_entropy"]
                ) < 0.995
                and float(
                    ks["mean_p_top1_weight"]
                ) > 1.0 / len(lag_values(cfg))
            ),
        },
        {
            "contribution": "C2_dynamic_lag_kernel",
            "check": "Lag_temporal_variation",
            "relative_improvement": float("nan"),
            "direction_ok": bool(
                float(
                    ks["expected_lag_std_min"]
                ) > 0.0
            ),
        },
    ]

    return pd.DataFrame(rows)


# =============================================================================
# Moving-block bootstrap for overlapping response windows
# =============================================================================

def per_window_squared_error_raw(
    target_scaled: np.ndarray,
    pred_scaled: np.ndarray,
    dt_stats: RobustStats,
) -> np.ndarray:
    y = inverse_dt(
        target_scaled,
        dt_stats,
    )
    p = inverse_dt(
        pred_scaled,
        dt_stats,
    )
    return np.mean(
        (y - p) ** 2,
        axis=1,
    )


def moving_block_bootstrap_relative_rmse_improvement(
    target_scaled: np.ndarray,
    pred_full_scaled: np.ndarray,
    pred_ref_scaled: np.ndarray,
    dt_stats: RobustStats,
    reps: int,
    block_len: int,
    seed: int,
) -> Dict[str, float]:
    """
    Paired moving-block bootstrap.

    A negative CI upper bound for (RMSE_full - RMSE_ref) or, equivalently, a
    positive lower bound for relative improvement provides stronger evidence
    than treating heavily overlapping windows as independent.
    """
    ef = per_window_squared_error_raw(
        target_scaled,
        pred_full_scaled,
        dt_stats,
    )
    er = per_window_squared_error_raw(
        target_scaled,
        pred_ref_scaled,
        dt_stats,
    )

    n = len(ef)
    block_len = int(
        max(1, min(block_len, n))
    )

    rng = np.random.default_rng(seed)

    starts = np.arange(
        0,
        max(n - block_len + 1, 1),
        dtype=int,
    )
    if len(starts) == 0:
        starts = np.array([0])

    vals = []
    n_blocks = int(
        math.ceil(n / block_len)
    )

    for _ in range(reps):
        chosen = rng.choice(
            starts,
            size=n_blocks,
            replace=True,
        )

        idx = np.concatenate([
            np.arange(
                s,
                min(s + block_len, n),
            )
            for s in chosen
        ])[:n]

        rmse_f = float(
            np.sqrt(np.mean(ef[idx]))
        )
        rmse_r = float(
            np.sqrt(np.mean(er[idx]))
        )

        vals.append(
            (rmse_r - rmse_f)
            / max(rmse_r, 1e-12)
        )

    vals = np.asarray(vals)

    full_rmse = float(
        np.sqrt(np.mean(ef))
    )
    ref_rmse = float(
        np.sqrt(np.mean(er))
    )
    point = (
        ref_rmse - full_rmse
    ) / max(ref_rmse, 1e-12)

    return {
        "point_relative_improvement": point,
        "bootstrap_mean": float(
            np.mean(vals)
        ),
        "ci95_low": float(
            np.quantile(vals, 0.025)
        ),
        "ci95_high": float(
            np.quantile(vals, 0.975)
        ),
        "block_windows": int(block_len),
        "reps": int(reps),
    }



# =============================================================================
# 14. Paper figures (seed 42 only, SVG only)
# =============================================================================

def _save_svg(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        format="svg",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_history(
    hist: pd.DataFrame,
    path: Path,
    title: str,
) -> None:
    """Optional diagnostic. Kept for development, not called by default."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(hist["epoch"], hist["train_total"], label="Train")
    ax.plot(hist["epoch"], hist["val_total"], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    _save_svg(fig, path)


def _aggregate_window_values_to_points(
    starts: np.ndarray,
    values: np.ndarray,
    n_points: int,
) -> np.ndarray:
    """
    Overlap-average H-step window outputs back onto the raw 1-min timeline.

    This is visualization only. Paper metrics remain window-level H-step RMSE.
    """
    starts = np.asarray(starts, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("values must have shape [N,H].")
    if len(starts) != len(values):
        raise ValueError("starts and values length mismatch.")

    acc = np.zeros(n_points, dtype=np.float64)
    cnt = np.zeros(n_points, dtype=np.float64)
    H = values.shape[1]

    for h in range(H):
        idx = starts + h
        valid = (idx >= 0) & (idx < n_points)
        np.add.at(acc, idx[valid], values[valid, h])
        np.add.at(cnt, idx[valid], 1.0)

    out = np.full(n_points, np.nan, dtype=np.float64)
    mask = cnt > 0
    out[mask] = acc[mask] / cnt[mask]
    return out


def _scaled_dt_delta_to_physical(
    x_scaled: np.ndarray,
    prepared: PreparedData,
) -> np.ndarray:
    """Convert a correction/difference in scaled dT space to degC/min."""
    scale = float(np.asarray(prepared.dt_stats.scale).reshape(-1)[0])
    return np.asarray(x_scaled, dtype=np.float64) * scale


def _fixed_seed42_main_block(
    test_starts: np.ndarray,
    block_windows: int = 360,
) -> Tuple[int, int]:
    """
    Predeclared case-study block: starts at 25% of the chronological test windows.
    No score, error, lag, or anomaly information is used for selection.
    """
    n = len(test_starts)
    if n == 0:
        raise ValueError("No test windows for paper figure.")
    i0 = int(np.floor(0.25 * n))
    i1 = min(i0 + int(block_windows), n)
    return i0, i1


def generate_seed42_main_figures(
    run: Dict[str, Any],
    cfg: Config,
    figure_dir: Path,
) -> List[str]:
    """Generate contribution-aligned main manuscript figures from seed 42."""
    if int(cfg.seed) != PAPER_FIGURE_SEED:
        return []

    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    prepared = run["prepared"]
    test_starts = np.asarray(run["test_starts"], dtype=np.int64)
    test_drc = run["test_drc"]
    test_temp = run["test_temp"]
    fixed_idx = int(run["fixed_idx"])
    n_raw = len(prepared.raw)

    # ------------------------------------------------------------------
    # Fig A. Response modeling + weighted electrical correction.
    # ------------------------------------------------------------------
    actual = inverse_dt(test_drc["target"], prepared.dt_stats)
    soft = inverse_dt(test_drc["pred"], prepared.dt_stats)
    temp_only = inverse_dt(test_temp["pred"], prepared.dt_stats)
    correction = _scaled_dt_delta_to_physical(
        test_drc["weighted_correction"],
        prepared,
    )

    actual_pt = _aggregate_window_values_to_points(test_starts, actual, n_raw)
    soft_pt = _aggregate_window_values_to_points(test_starts, soft, n_raw)
    temp_pt = _aggregate_window_values_to_points(test_starts, temp_only, n_raw)
    corr_pt = _aggregate_window_values_to_points(test_starts, correction, n_raw)

    wi0, wi1 = _fixed_seed42_main_block(test_starts, block_windows=360)
    raw_lo = int(test_starts[wi0])
    raw_hi = min(int(test_starts[wi1 - 1]) + cfg.response_horizon, n_raw)
    idx = np.arange(raw_lo, raw_hi, dtype=int)
    t = pd.to_datetime(prepared.time[idx])

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11.0, 6.3),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    axes[0].plot(t, actual_pt[idx], label="Observed dT")
    axes[0].plot(t, temp_pt[idx], label="Temperature-only")
    axes[0].plot(t, soft_pt[idx], label="DRC soft dynamic lag")
    axes[0].set_ylabel("dT (degC/min)")
    axes[0].legend(ncol=3)
    axes[0].set_title(
        "Seed 42: overlap-averaged H-step thermal response"
    )

    axes[1].plot(t, corr_pt[idx], label="Weighted electrical correction")
    axes[1].axhline(0.0, linestyle="--", linewidth=1.0)
    axes[1].set_ylabel("Correction\n(degC/min)")
    axes[1].set_xlabel("Time")
    axes[1].legend()
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    fig.tight_layout()
    fig_a = figure_dir / "FigA_Response_Modeling_seed42.svg"
    _save_svg(fig, fig_a)

    # ------------------------------------------------------------------
    # Fig B. Dynamic lag heatmap + three deterministic lag distributions.
    # ------------------------------------------------------------------
    n = len(test_starts)
    bi0 = int(np.floor(0.25 * n))
    bi1 = min(bi0 + 720, n)
    p_block = np.asarray(test_drc["p"][bi0:bi1], dtype=np.float64)
    starts_block = test_starts[bi0:bi1]
    times_block = pd.to_datetime(prepared.time[starts_block])
    lags = lag_values(cfg).astype(float)
    expected_lag = np.sum(p_block * lags[None, :], axis=1)

    fig = plt.figure(figsize=(11.5, 7.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1.0])
    ax_h = fig.add_subplot(gs[0, :])
    xnum = mdates.date2num(times_block.to_pydatetime())
    mesh = ax_h.pcolormesh(
        xnum,
        lags,
        p_block.T,
        shading="auto",
    )
    ax_h.plot(xnum, expected_lag, linewidth=1.2, label="Expected lag")
    ax_h.xaxis_date()
    ax_h.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax_h.set_ylabel("Candidate lag (min)")
    ax_h.set_ylim(float(lags[0]), float(lags[-1]))
    ax_h.set_title("Seed 42: state-conditioned soft distributed lag kernel")
    ax_h.legend(loc="upper right")
    fig.colorbar(mesh, ax=ax_h, label="p(tau)")

    local_positions = [
        int(round(0.25 * (len(p_block) - 1))),
        int(round(0.50 * (len(p_block) - 1))),
        int(round(0.75 * (len(p_block) - 1))),
    ]
    fixed_lag = float(lags[fixed_idx])
    uniform = 1.0 / max(len(lags), 1)

    for j, pos in enumerate(local_positions):
        ax = fig.add_subplot(gs[1, j])
        ax.plot(lags, p_block[pos], marker="o", markersize=2.5)
        ax.axhline(uniform, linestyle="--", linewidth=1.0, label="Uniform")
        ax.axvline(fixed_lag, linestyle=":", linewidth=1.0, label="Fixed lag")
        ax.set_xlabel("Lag (min)")
        if j == 0:
            ax.set_ylabel("Kernel weight")
            ax.legend()
        ax.set_title(
            pd.Timestamp(times_block[pos]).strftime("%m-%d %H:%M")
        )

    fig.tight_layout()
    fig_b = figure_dir / "FigB_Dynamic_Lag_Kernel_seed42.svg"
    _save_svg(fig, fig_b)

    return [str(fig_a), str(fig_b)]


def _event_view_bounds(
    ev: ControlledEvent,
    n: int,
    margin: int = 45,
) -> Tuple[int, int]:
    lo = max(1, int(ev.start) - int(margin))
    hi = min(n - 1, int(ev.end) + int(margin))
    return lo, hi


def _clean_injected_dt(
    clean_df: pd.DataFrame,
    injected_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    clean_t = clean_df["T"].to_numpy(dtype=float)
    inj_t = injected_df["T"].to_numpy(dtype=float)
    clean_dt = np.zeros_like(clean_t, dtype=float)
    inj_dt = np.zeros_like(inj_t, dtype=float)
    clean_dt[1:] = np.diff(clean_t)
    inj_dt[1:] = np.diff(inj_t)
    return clean_dt, inj_dt


def _plot_controlled_case_pair(
    cases: Dict[str, Dict[str, Any]],
    order: Sequence[str],
    path: Path,
    title: str,
) -> None:
    """Two controlled scenarios, response/input trace above and score below."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12.0, 6.8),
        sharex="col",
    )

    for col, anomaly_type in enumerate(order):
        case = cases[anomaly_type]
        ev = case["event"]
        clean_df = case["clean_df"]
        injected_df = case["injected_df"]
        times = pd.to_datetime(case["time"])
        lo, hi = _event_view_bounds(ev, len(times), margin=45)
        if (
            anomaly_type == "driver_without_thermal_response"
            and ev.perturb_start is not None
        ):
            lo = max(
                1,
                min(
                    lo,
                    int(ev.perturb_start) - 15,
                ),
            )
        sl = slice(lo, hi + 1)

        top = axes[0, col]
        bottom = axes[1, col]

        if anomaly_type == "driver_without_thermal_response":
            clean_proxy = ui_sum_proxy(clean_df)
            inj_proxy = ui_sum_proxy(injected_df)
            top.plot(times[sl], clean_proxy[sl], label="Clean loading proxy")
            top.plot(times[sl], inj_proxy[sl], label="Injected loading proxy")
            top.set_ylabel("Electrical loading proxy")
        else:
            clean_dt, inj_dt = _clean_injected_dt(clean_df, injected_df)
            top.plot(times[sl], clean_dt[sl], label="Clean dT")
            top.plot(times[sl], inj_dt[sl], label="Injected dT")
            top.set_ylabel("dT (degC/min)")

        # Event response interval is always the evaluation interval.
        ev_start_time = pd.Timestamp(times[int(ev.start)])
        ev_end_time = pd.Timestamp(times[min(int(ev.end - 1), len(times) - 1)])
        top.axvline(ev_start_time, linestyle="--", linewidth=1.0)
        top.axvline(ev_end_time, linestyle="--", linewidth=1.0)

        # For driver-without-response, also show the historical electrical
        # perturbation interval explicitly.
        if (
            anomaly_type == "driver_without_thermal_response"
            and ev.perturb_start is not None
            and ev.perturb_end is not None
        ):
            ps = pd.Timestamp(times[int(ev.perturb_start)])
            pe = pd.Timestamp(times[min(int(ev.perturb_end - 1), len(times) - 1)])
            top.axvline(ps, linestyle=":", linewidth=1.0)
            top.axvline(pe, linestyle=":", linewidth=1.0)

        top.legend()
        top.set_title(case["title"])

        score_times = pd.to_datetime(
            times[
                np.clip(
                    case["test_starts"] + case["response_horizon"] - 1,
                    0,
                    len(times) - 1,
                )
            ]
        )
        score_mask = (
            (score_times >= times[lo])
            & (score_times <= times[hi])
        )
        bottom.plot(
            score_times[score_mask],
            case["clean_score"][score_mask],
            label="Clean score",
        )
        bottom.plot(
            score_times[score_mask],
            case["injected_score"][score_mask],
            label="Injected score",
        )
        bottom.axhline(
            float(case["threshold"]),
            linestyle="--",
            linewidth=1.0,
            label="Validation threshold",
        )
        bottom.axvline(ev_start_time, linestyle="--", linewidth=1.0)
        bottom.axvline(ev_end_time, linestyle="--", linewidth=1.0)
        bottom.set_ylabel("Anomaly score")
        bottom.set_xlabel("Time")
        bottom.legend()
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))

    fig.suptitle(title)
    fig.tight_layout()
    _save_svg(fig, path)


def _plot_primary_pr_curves(
    pr_cases: Dict[str, Dict[str, Any]],
    path: Path,
) -> None:
    order = ["lag_drift", "unexplained_thermal_response"]
    method_labels = {
        "DRC_soft_dynamic_response": "DRC soft",
        "Temperature_only_response": "Temperature-only",
        "DRC_hard_lag_response_diagnostic": "Hard lag",
        "DRC_uniform_lag_response_diagnostic": "Uniform lag",
        "DRC_validation_fixed_lag_response_diagnostic": "Fixed lag",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for ax, anomaly_type in zip(axes, order):
        case = pr_cases[anomaly_type]
        y = np.asarray(case["y"], dtype=int)
        for method, (score, _threshold) in case["method_scores"].items():
            precision, recall, _ = precision_recall_curve(y, score)
            ax.plot(recall, precision, label=method_labels.get(method, method))
        prevalence = float(np.mean(y))
        ax.axhline(prevalence, linestyle="--", linewidth=1.0, label="Prevalence")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(case["title"])
        ax.legend()
    fig.tight_layout()
    _save_svg(fig, path)


def finalize_seed42_controlled_figures(
    controlled_case_cache: Dict[str, Dict[str, Any]],
    pr_case_cache: Dict[str, Dict[str, Any]],
    figure_dir: Path,
) -> List[str]:
    figure_dir = Path(figure_dir)
    outputs: List[str] = []

    primary = ["lag_drift", "unexplained_thermal_response"]
    if all(k in controlled_case_cache for k in primary):
        p = figure_dir / "FigC_Primary_Controlled_Cases_seed42.svg"
        _plot_controlled_case_pair(
            controlled_case_cache,
            primary,
            p,
            "Seed 42: primary controlled dynamic-response anomalies",
        )
        outputs.append(str(p))

    if all(k in pr_case_cache for k in primary):
        p = figure_dir / "FigS1_Primary_PR_Curves_seed42.svg"
        _plot_primary_pr_curves(pr_case_cache, p)
        outputs.append(str(p))

    secondary = ["response_attenuation", "driver_without_thermal_response"]
    if all(k in controlled_case_cache for k in secondary):
        p = figure_dir / "FigS2_Secondary_Stress_Cases_seed42.svg"
        _plot_controlled_case_pair(
            controlled_case_cache,
            secondary,
            p,
            "Seed 42: secondary controlled stress tests",
        )
        outputs.append(str(p))

    return outputs


# =============================================================================
# Descriptive anomaly score and single consolidated final-check report
# =============================================================================


def data_audit_summary(
    df: pd.DataFrame,
) -> Dict[str, object]:
    times = pd.to_datetime(
        df["时间"]
    )

    dt = times.diff().dropna()
    modal = (
        str(dt.mode().iloc[0])
        if len(dt)
        else None
    )

    duplicate_times = int(
        times.duplicated().sum()
    )

    non_one_minute = int(
        np.sum(
            dt.to_numpy()
            != np.timedelta64(
                1,
                "m",
            )
        )
    ) if len(dt) else 0

    # Longest exact-constant temperature run.
    T = df["T"].to_numpy()
    longest = 1
    cur = 1
    for i in range(1, len(T)):
        if T[i] == T[i-1]:
            cur += 1
            longest = max(
                longest,
                cur,
            )
        else:
            cur = 1

    return {
        "aligned_points": int(len(df)),
        "start_time": str(
            pd.Timestamp(times.iloc[0])
        ),
        "end_time": str(
            pd.Timestamp(times.iloc[-1])
        ),
        "modal_sampling_interval": modal,
        "duplicate_timestamps": duplicate_times,
        "non_1min_intervals": non_one_minute,
        "temperature_min": float(
            df["T"].min()
        ),
        "temperature_max": float(
            df["T"].max()
        ),
        "temperature_exact_999_count": int(
            np.sum(T == 999)
        ),
        "longest_exact_constant_T_run_samples": int(
            longest
        ),
    }



# =============================================================================
# 15. Reports
# =============================================================================

def save_data_report(
    df: pd.DataFrame,
    p: PreparedData,
    cfg: Config,
    outdir: Path,
) -> None:
    dt = df["时间"].diff().dropna()

    rows = [
        ("aligned_points", len(df)),
        ("start_time", str(df["时间"].iloc[0])),
        ("end_time", str(df["时间"].iloc[-1])),
        ("train_end_index", p.train_end),
        ("validation_end_index", p.val_end),
        ("gross_invalid_points", int((~p.gross_valid).sum())),
        ("temperature_min", float(df["T"].min())),
        ("temperature_max", float(df["T"].max())),
        ("temperature_999_count", int((df["T"] == 999).sum())),
        ("modal_interval", str(dt.mode().iloc[0]) if len(dt) else ""),
    ]

    for c in RAW_DRIVER_COLS:
        rows.append(
            (f"{c}_zero_count", int((df[c] == 0).sum()))
        )

    rows.append(
        ("driver_mode", cfg.driver_mode)
    )
    rows.append(
        ("matcher_mode", cfg.matcher_mode)
    )
    rows.append(
        (
            "driver_features",
            "|".join(p.driver_feature_names),
        )
    )

    pd.DataFrame(
        rows,
        columns=["item", "value"],
    ).to_csv(
        outdir / "data_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        outdir / "config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            asdict(cfg),
            f,
            indent=2,
            ensure_ascii=False,
        )

    scalers = {
        "T_center": p.t_stats.center.tolist(),
        "T_scale": p.t_stats.scale.tolist(),
        "dT_center": p.dt_stats.center.tolist(),
        "dT_scale": p.dt_stats.scale.tolist(),
        "driver_center": p.driver_stats.center.tolist(),
        "driver_scale": p.driver_stats.scale.tolist(),
        "driver_feature_names": p.driver_feature_names,
    }

    with open(
        outdir / "scalers.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            scalers,
            f,
            indent=2,
            ensure_ascii=False,
        )


# =============================================================================
# 16. Main
# =============================================================================


# =============================================================================
# 17. Final paper experiment utilities
# =============================================================================

DEFAULT_MONTHS = ("730", "830", "930", "1028")
DEFAULT_SEEDS = (42, 2024, 2025, 2026, 2027)

ANOMALY_TYPES = (
    "response_attenuation",
    "lag_drift",
    "driver_without_thermal_response",
    "unexplained_thermal_response",
)


def json_safe(x: Any):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not np.isfinite(v) else v
    if isinstance(x, (pd.Timestamp,)):
        return str(x)
    if isinstance(x, float):
        return None if not np.isfinite(x) else x
    return x


def month_paths(data_dir: Path, month: str) -> Tuple[str, str]:
    t = data_dir / f"{month}T.csv"
    v = data_dir / f"{month}V.csv"
    if not t.exists():
        raise FileNotFoundError(f"Missing temperature file: {t}")
    if not v.exists():
        raise FileNotFoundError(f"Missing electrical file: {v}")
    return str(t), str(v)


def clone_cfg_for_month(
    base_cfg: Config,
    data_dir: Path,
    month: str,
    seed: int,
    outdir: Path,
    **overrides,
) -> Config:
    t_csv, v_csv = month_paths(data_dir, month)
    cfg = replace(
        base_cfg,
        t_csv=t_csv,
        v_csv=v_csv,
        seed=int(seed),
        outdir=str(outdir),
    )
    for k, v in overrides.items():
        cfg = replace(cfg, **{k: v})
    return cfg


def data_quality_mask(
    df: pd.DataFrame,
    cfg: Config,
) -> np.ndarray:
    T = df["T"].to_numpy(np.float32)
    raw_x = df[RAW_DRIVER_COLS].to_numpy(np.float32)

    mask = (
        np.isfinite(T)
        & np.all(np.isfinite(raw_x), axis=1)
    )
    if cfg.temp_gross_min is not None:
        mask &= T > cfg.temp_gross_min
    if cfg.temp_gross_max is not None:
        mask &= T < cfg.temp_gross_max
    return mask


def prepare_with_reference_scalers(
    df: pd.DataFrame,
    reference: PreparedData,
    cfg: Config,
) -> PreparedData:
    """
    Apply scalers learned on a reference/source TRAIN period to another data frame.
    This is used for controlled injections and cross-month generalization.
    """
    n = len(df)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))

    T = df["T"].to_numpy(np.float32)

    driver_df = build_driver_feature_frame(df, cfg)
    feature_names = list(driver_df.columns)
    if feature_names != reference.driver_feature_names:
        raise ValueError(
            "Driver feature mismatch between reference and target data. "
            f"reference={reference.driver_feature_names}, target={feature_names}"
        )
    X = driver_df.to_numpy(np.float32)

    dT = np.zeros_like(T, dtype=np.float32)
    dT[1:] = T[1:] - T[:-1]

    mask = data_quality_mask(df, cfg)

    return PreparedData(
        raw=df,
        time=df["时间"].to_numpy(),
        T_scaled=reference.t_stats.transform(
            T[:, None]
        ).astype(np.float32).squeeze(1),
        dT_scaled=reference.dt_stats.transform(
            dT[:, None]
        ).astype(np.float32).squeeze(1),
        drivers_scaled=reference.driver_stats.transform(
            X
        ).astype(np.float32),
        gross_valid=mask,
        train_end=train_end,
        val_end=val_end,
        t_stats=reference.t_stats,
        dt_stats=reference.dt_stats,
        driver_stats=reference.driver_stats,
        driver_feature_names=feature_names,
    )


def split_starts(
    prepared: PreparedData,
    cfg: Config,
):
    n = len(prepared.raw)

    train_starts = build_starts(
        n=n,
        region_start=0,
        region_end=prepared.train_end,
        cfg=cfg,
        gross_valid=prepared.gross_valid,
        require_clean=True,
    )
    val_starts = build_starts(
        n=n,
        region_start=prepared.train_end,
        region_end=prepared.val_end,
        cfg=cfg,
        gross_valid=prepared.gross_valid,
        require_clean=True,
    )
    test_starts = build_starts(
        n=n,
        region_start=prepared.val_end,
        region_end=n,
        cfg=cfg,
        gross_valid=prepared.gross_valid,
        require_clean=True,
    )

    if min(
        len(train_starts),
        len(val_starts),
        len(test_starts),
    ) == 0:
        raise ValueError(
            "At least one chronological split has zero valid windows."
        )

    return train_starts, val_starts, test_starts


def load_temperature_model(
    cfg: Config,
    checkpoint: Path,
    device: torch.device,
) -> TemperatureOnlyNet:
    model = TemperatureOnlyNet(cfg).to(device)
    saved = torch.load(
        checkpoint,
        map_location=device,
    )
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model


def load_drc_model(
    cfg: Config,
    checkpoint: Path,
    device: torch.device,
) -> DRCNet:
    model = DRCNet(cfg).to(device)
    saved = torch.load(
        checkpoint,
        map_location=device,
    )
    model.load_state_dict(saved["model_state"])
    model.baseline_frozen = cfg.freeze_thermal_baseline
    if model.baseline_frozen:
        for p in model.thermal_encoder.parameters():
            p.requires_grad = False
        for p in model.baseline_decoder.parameters():
            p.requires_grad = False
    model.eval()
    return model


def summarize_history(hist: pd.DataFrame) -> Dict[str, Any]:
    idx = int(hist["val_total"].idxmin())
    row = hist.loc[idx]
    return {
        "best_epoch": int(row["epoch"]),
        "best_validation_loss": float(row["val_total"]),
        "last_epoch": int(hist["epoch"].iloc[-1]),
        "last_validation_loss": float(hist["val_total"].iloc[-1]),
    }


def metric_row(
    name: str,
    target: np.ndarray,
    pred: np.ndarray,
    stats: RobustStats,
) -> Dict[str, Any]:
    return {
        "method": name,
        **regression_metrics(
            target,
            pred,
            stats,
        ),
    }


def dataframe_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return [
        {
            str(k): json_safe(v)
            for k, v in row.items()
        }
        for row in df.to_dict(
            orient="records"
        )
    ]



# =============================================================================
# 18. TRAIN-only direct lag-evidence bank
# =============================================================================

def rolling_driver_descriptors(
    prepared: PreparedData,
    cfg: Config,
) -> np.ndarray:
    """
    Precompute fixed-length driver descriptors for every possible segment end.

    Descriptor at index e summarizes X[e-L:e].
    This makes N x K lag evidence evaluation cheap and avoids repeatedly
    materializing driver segments.
    """
    X = np.asarray(
        prepared.drivers_scaled,
        dtype=np.float32,
    )
    n, C = X.shape
    L = int(
        cfg.driver_context
    )

    if L <= 1:
        raise ValueError(
            "driver_context must be > 1."
        )

    desc = np.zeros(
        (
            n + 1,
            4 * C,
        ),
        dtype=np.float32,
    )

    cs = np.vstack(
        [
            np.zeros(
                (1, C),
                dtype=np.float64,
            ),
            np.cumsum(
                X,
                axis=0,
                dtype=np.float64,
            ),
        ]
    )
    cs2 = np.vstack(
        [
            np.zeros(
                (1, C),
                dtype=np.float64,
            ),
            np.cumsum(
                X * X,
                axis=0,
                dtype=np.float64,
            ),
        ]
    )

    ends = np.arange(
        L,
        n + 1,
        dtype=np.int64,
    )
    starts = ends - L

    sums = (
        cs[ends]
        - cs[starts]
    )
    sums2 = (
        cs2[ends]
        - cs2[starts]
    )

    mean = sums / L
    var = np.maximum(
        sums2 / L
        - mean * mean,
        0.0,
    )
    std = np.sqrt(var)

    delta = (
        X[
            ends - 1
        ]
        - X[
            starts
        ]
    )

    t = np.arange(
        L,
        dtype=np.float64,
    )
    tc = t - t.mean()
    denom = max(
        float(
            np.sum(
                tc * tc
            )
        ),
        1e-8,
    )

    slope = np.empty(
        (
            len(ends),
            C,
        ),
        dtype=np.float64,
    )

    # np.correlate with mode='valid' computes exactly the weighted dot product
    # over every contiguous L-sample segment.
    for c in range(C):
        slope[
            :,
            c,
        ] = np.correlate(
            X[:, c].astype(
                np.float64
            ),
            tc,
            mode="valid",
        ) / denom

    desc[
        ends,
        :C,
    ] = mean.astype(
        np.float32
    )
    desc[
        ends,
        C:2*C,
    ] = std.astype(
        np.float32
    )
    desc[
        ends,
        2*C:3*C,
    ] = delta.astype(
        np.float32
    )
    desc[
        ends,
        3*C:4*C,
    ] = slope.astype(
        np.float32
    )

    return desc


def lag_candidate_descriptors(
    prepared: PreparedData,
    starts: np.ndarray,
    cfg: Config,
    chunk_size: int = 0,
) -> np.ndarray:
    """
    [N,K,F] descriptors obtained by indexing precomputed rolling descriptors.

    Segment for lag tau is [s-tau-Ld, s-tau), therefore its descriptor end
    index is simply s-tau.
    """
    starts = np.asarray(
        starts,
        dtype=np.int64,
    )
    lags = lag_values(
        cfg
    ).astype(
        np.int64
    )

    rolling = rolling_driver_descriptors(
        prepared,
        cfg,
    )

    ends = (
        starts[:, None]
        - lags[
            None,
            :
        ]
    )

    if (
        np.any(
            ends < cfg.driver_context
        )
        or np.any(
            ends
            >= len(rolling)
        )
    ):
        raise ValueError(
            "Lag descriptor index outside valid historical range."
        )

    return rolling[
        ends
    ].astype(
        np.float32,
        copy=False,
    )


def _evaluate_lag_evidence_from_descriptors(
    model: Any,
    desc: np.ndarray,
    observed_residual: np.ndarray,
    cfg: Config,
) -> Dict[str, np.ndarray]:
    N, K, Fdim = desc.shape

    pred_residual = model.predict(
        desc.reshape(
            N * K,
            Fdim,
        )
    ).reshape(
        N,
        K,
        cfg.response_horizon,
    ).astype(np.float32)

    y = observed_residual[
        :,
        None,
        :,
    ].astype(np.float32)

    mse = np.mean(
        (
            pred_residual
            - y
        ) ** 2,
        axis=-1,
    )

    dot = np.sum(
        pred_residual * y,
        axis=-1,
    )
    npred = np.sqrt(
        np.sum(
            pred_residual
            * pred_residual,
            axis=-1,
        )
        + 1e-8
    )
    ny = np.sqrt(
        np.sum(
            y * y,
            axis=-1,
        )
        + 1e-8
    )
    cos = dot / (
        npred * ny + 1e-8
    )

    shape_err = 1.0 - np.clip(
        cos,
        -1.0,
        1.0,
    )

    err = (
        mse
        + cfg.evidence_shape_weight
        * shape_err
    )

    z = (
        err
        - err.mean(
            axis=1,
            keepdims=True,
        )
    ) / np.maximum(
        err.std(
            axis=1,
            keepdims=True,
        ),
        1e-4,
    )

    logits = (
        -z
        / cfg.direct_evidence_temperature
    )
    logits -= logits.max(
        axis=1,
        keepdims=True,
    )

    q = np.exp(logits)
    q /= np.maximum(
        q.sum(
            axis=1,
            keepdims=True,
        ),
        1e-12,
    )

    return {
        "q_direct":
            q.astype(np.float32),
        "candidate_error":
            err.astype(np.float32),
        "min_error":
            err.min(
                axis=1
            ).astype(np.float32),
        "predicted_residual_by_lag":
            pred_residual,
    }


@dataclass
class LagEvidenceBank:
    model: Any
    reference_lag: int
    reference_lag_index: int

    def evaluate(
        self,
        prepared: PreparedData,
        starts: np.ndarray,
        baseline_scaled: np.ndarray,
        target_scaled: np.ndarray,
        cfg: Config,
    ) -> Dict[str, np.ndarray]:
        desc = lag_candidate_descriptors(
            prepared,
            starts,
            cfg,
        )

        observed_residual = (
            target_scaled
            - baseline_scaled
        ).astype(np.float32)

        return _evaluate_lag_evidence_from_descriptors(
            self.model,
            desc,
            observed_residual,
            cfg,
        )


def _reference_lag_selection(
    prepared: PreparedData,
    cfg: Config,
) -> Tuple[int, int]:
    selection = select_fixed_lag_from_train_raw(
        prepared.raw,
        prepared,
        cfg,
    )
    reference_lag = int(
        selection[
            "selected_lag"
        ]
    )
    lags = lag_values(cfg)
    reference_idx = int(
        np.argmin(
            np.abs(
                lags
                - reference_lag
            )
        )
    )
    return (
        reference_lag,
        reference_idx,
    )


def fit_lag_evidence_bank(
    prepared: PreparedData,
    cfg: Config,
    train_starts: np.ndarray,
    train_temp_result: Dict[str, np.ndarray],
) -> LagEvidenceBank:
    """
    Final TRAIN-only evidence bank used for validation/test inference.
    """
    (
        reference_lag,
        reference_idx,
    ) = _reference_lag_selection(
        prepared,
        cfg,
    )

    desc = lag_candidate_descriptors(
        prepared,
        train_starts,
        cfg,
    )

    residual = (
        train_temp_result["target"]
        - train_temp_result["pred"]
    ).astype(np.float32)

    model = Ridge(
        alpha=cfg.evidence_ridge_alpha,
        fit_intercept=True,
    )
    model.fit(
        desc[
            :,
            reference_idx,
            :,
        ],
        residual,
    )

    return LagEvidenceBank(
        model=model,
        reference_lag=reference_lag,
        reference_lag_index=reference_idx,
    )


def crossfit_train_direct_q(
    prepared: PreparedData,
    cfg: Config,
    train_starts: np.ndarray,
    train_temp_result: Dict[str, np.ndarray],
    n_folds: int = 5,
) -> Dict[str, np.ndarray]:
    """
    PURGED blocked cross-fitted q targets for DRC training.

    Why purging is needed:
    adjacent response windows overlap heavily. A simple contiguous holdout still
    leaks almost the same raw history/response samples through neighboring
    training windows. Therefore every fold removes an embargo zone around the
    held-out time block.

    The purge radius covers the longest historical dependency plus the response
    horizon, so evidence-model fitting windows do not share raw samples with the
    held-out q-target block.
    """
    starts = np.asarray(
        train_starts,
        dtype=np.int64,
    )

    (
        reference_lag,
        reference_idx,
    ) = _reference_lag_selection(
        prepared,
        cfg,
    )

    desc = lag_candidate_descriptors(
        prepared,
        starts,
        cfg,
    )

    residual = (
        train_temp_result["target"]
        - train_temp_result["pred"]
    ).astype(np.float32)

    N = len(starts)
    n_folds = int(
        max(
            2,
            min(
                n_folds,
                N,
            ),
        )
    )

    boundaries = np.linspace(
        0,
        N,
        n_folds + 1,
        dtype=int,
    )

    q_all = np.empty(
        (
            N,
            len(
                lag_values(cfg)
            ),
        ),
        dtype=np.float32,
    )

    min_err_all = np.empty(
        N,
        dtype=np.float32,
    )

    history = max(
        cfg.thermal_context,
        cfg.lag_max + cfg.driver_context,
    )
    purge_radius = int(
        history + cfg.response_horizon
    )

    fold_audit = []

    for fold in range(n_folds):
        lo = int(
            boundaries[fold]
        )
        hi = int(
            boundaries[
                fold + 1
            ]
        )

        hold_idx = np.arange(
            lo,
            hi,
            dtype=int,
        )

        hold_start_time = int(
            starts[hold_idx[0]]
        )
        hold_end_time = int(
            starts[hold_idx[-1]]
        )

        # Purge all training-window starts whose raw dependency interval can
        # overlap the held-out block.
        fit_mask = (
            (starts < hold_start_time - purge_radius)
            | (starts > hold_end_time + purge_radius)
        )

        if int(fit_mask.sum()) < 100:
            raise ValueError(
                "Purged cross-fitting left too few evidence-training windows. "
                f"fold={fold}, fit_windows={int(fit_mask.sum())}, "
                f"purge_radius={purge_radius}"
            )

        model = Ridge(
            alpha=cfg.evidence_ridge_alpha,
            fit_intercept=True,
        )

        model.fit(
            desc[
                fit_mask,
                reference_idx,
                :,
            ],
            residual[
                fit_mask
            ],
        )

        ev = _evaluate_lag_evidence_from_descriptors(
            model,
            desc[
                hold_idx
            ],
            residual[
                hold_idx
            ],
            cfg,
        )

        q_all[
            hold_idx
        ] = ev[
            "q_direct"
        ]
        min_err_all[
            hold_idx
        ] = ev[
            "min_error"
        ]

        fold_audit.append({
            "fold": int(fold),
            "holdout_windows": int(len(hold_idx)),
            "fit_windows_after_purge": int(fit_mask.sum()),
            "holdout_start_index": hold_start_time,
            "holdout_end_index": hold_end_time,
            "purge_radius_samples": purge_radius,
        })

    return {
        "q_direct":
            q_all,
        "min_error":
            min_err_all,
        "reference_lag":
            np.asarray(
                [reference_lag],
                dtype=np.int64,
            ),
        "purge_radius":
            np.asarray(
                [purge_radius],
                dtype=np.int64,
            ),
        "fold_audit":
            fold_audit,
    }


def build_q_lookup(
    n_points: int,
    starts: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    K = q.shape[1]
    lookup = np.full(
        (
            n_points,
            K,
        ),
        1.0 / K,
        dtype=np.float32,
    )
    lookup[
        np.asarray(
            starts,
            dtype=np.int64,
        )
    ] = q.astype(
        np.float32
    )
    return lookup


def js_divergence_np(
    p: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    p = np.clip(
        p,
        1e-12,
        1.0,
    )
    q = np.clip(
        q,
        1e-12,
        1.0,
    )
    p /= p.sum(
        axis=1,
        keepdims=True,
    )
    q /= q.sum(
        axis=1,
        keepdims=True,
    )
    m = 0.5 * (
        p + q
    )
    return 0.5 * (
        np.sum(
            p * (
                np.log(p)
                - np.log(m)
            ),
            axis=1,
        )
        + np.sum(
            q * (
                np.log(q)
                - np.log(m)
            ),
            axis=1,
        )
    )



# =============================================================================
# 18. Unsupervised response-consistency score
# =============================================================================

@dataclass
class EmpiricalTailCalibrator:
    """Empirical upper-tail calibrator fitted on normal validation windows."""
    sorted_values: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "EmpiricalTailCalibrator":
        return cls(
            sorted_values=np.sort(
                np.asarray(x, dtype=np.float64)
            )
        )

    def tail_p(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        ref = self.sorted_values
        n = len(ref)
        left = np.searchsorted(ref, x, side="left")
        ge = n - left
        return (ge + 1.0) / (n + 1.0)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return -np.log10(
            np.maximum(
                self.tail_p(x),
                1e-12,
            )
        )


def response_rmse_raw(
    target_scaled: np.ndarray,
    pred_scaled: np.ndarray,
    prepared: PreparedData,
) -> np.ndarray:
    """Window-wise response RMSE in physical dT units."""
    target = inverse_dt(target_scaled, prepared.dt_stats)
    pred = inverse_dt(pred_scaled, prepared.dt_stats)
    return np.sqrt(
        np.mean(
            (target - pred) ** 2,
            axis=-1,
        )
    )


@dataclass
class ResponseScoreBundle:
    """
    Response-only anomaly calibration.

    Validation is split chronologically into:
      A) calibration block: fit the empirical normal-error distribution;
      B) threshold block: choose the operating quantile.

    No anomaly labels are used.
    """
    calibrators: Dict[str, EmpiricalTailCalibrator]
    thresholds: Dict[str, float]
    calibration_windows: int
    threshold_windows: int


def _strategy_validation_predictions(
    val_drc: Dict[str, np.ndarray],
    val_temp: Dict[str, np.ndarray],
    fixed_idx: int,
) -> Dict[str, np.ndarray]:
    out = strategy_predictions(
        val_drc,
        fixed_idx,
    )
    out["Temperature_only"] = val_temp["pred"]
    return out


def calibrate_response_scores(
    val_drc: Dict[str, np.ndarray],
    val_temp: Dict[str, np.ndarray],
    prepared: PreparedData,
    fixed_idx: int,
    cfg: Config,
) -> ResponseScoreBundle:
    """Chronological two-stage validation-only response-error calibration."""
    n = len(val_drc["target"])
    if n < 400:
        raise ValueError(
            "Validation set too small for two-stage response-score calibration."
        )

    cut = n // 2
    cal_slice = slice(0, cut)
    thr_slice = slice(cut, n)

    strategies = _strategy_validation_predictions(
        val_drc,
        val_temp,
        fixed_idx,
    )

    calibrators: Dict[str, EmpiricalTailCalibrator] = {}
    thresholds: Dict[str, float] = {}

    for name, pred in strategies.items():
        raw = response_rmse_raw(
            val_drc["target"],
            pred,
            prepared,
        )

        cal = EmpiricalTailCalibrator.fit(
            raw[cal_slice]
        )
        score_thr = cal.transform(
            raw[thr_slice]
        )

        calibrators[name] = cal
        thresholds[name] = float(
            np.quantile(
                score_thr,
                cfg.anomaly_threshold_quantile,
            )
        )

    return ResponseScoreBundle(
        calibrators=calibrators,
        thresholds=thresholds,
        calibration_windows=int(cut),
        threshold_windows=int(n - cut),
    )


def score_prediction_response(
    target_scaled: np.ndarray,
    pred_scaled: np.ndarray,
    prepared: PreparedData,
    calibrator: EmpiricalTailCalibrator,
) -> Dict[str, np.ndarray]:
    raw = response_rmse_raw(
        target_scaled,
        pred_scaled,
        prepared,
    )
    return {
        "raw_rmse": raw,
        "score": calibrator.transform(raw),
    }


def score_drc_response(
    result: Dict[str, np.ndarray],
    prepared: PreparedData,
    bundle: ResponseScoreBundle,
    fixed_idx: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    strategies = strategy_predictions(
        result,
        fixed_idx,
    )

    scored = {}
    for name, pred in strategies.items():
        scored[name] = score_prediction_response(
            result["target"],
            pred,
            prepared,
            bundle.calibrators[name],
        )
    return scored


def score_temp_response(
    result: Dict[str, np.ndarray],
    prepared: PreparedData,
    bundle: ResponseScoreBundle,
) -> Dict[str, np.ndarray]:
    return score_prediction_response(
        result["target"],
        result["pred"],
        prepared,
        bundle.calibrators["Temperature_only"],
    )


# =============================================================================
# 19. Controlled driver-response mismatch protocol
# =============================================================================

@dataclass
class ControlledEvent:
    # [start,end) is always the RESPONSE interval used for anomaly labels.
    start: int
    end: int
    anomaly_type: str
    severity_level: int
    severity_value: float

    # The actually modified raw-data interval can differ from the response
    # interval. This matters for driver-without-response anomalies, whose
    # electrical perturbation must occur historically before the response.
    perturb_start: Optional[int] = None
    perturb_end: Optional[int] = None


def ui_sum_proxy(df: pd.DataFrame) -> np.ndarray:
    return (
        df["U_A"].to_numpy(float)
        * df["I_A"].to_numpy(float)
        + df["U_B"].to_numpy(float)
        * df["I_B"].to_numpy(float)
        + df["U_C"].to_numpy(float)
        * df["I_C"].to_numpy(float)
    )


def rolling_sum_abs_dt(
    T: np.ndarray,
    window: int,
) -> np.ndarray:
    d = np.zeros_like(
        T,
        dtype=float,
    )
    d[1:] = np.abs(
        np.diff(T)
    )
    cs = np.concatenate(
        [[0.0], np.cumsum(d)]
    )

    out = np.zeros(
        len(T),
        dtype=float,
    )
    for s in range(
        0,
        max(len(T) - window + 1, 0),
    ):
        out[s] = (
            cs[s + window]
            - cs[s]
        )
    return out


def rolling_mean_abs_current(
    df: pd.DataFrame,
    window: int,
) -> np.ndarray:
    I = np.abs(
        df[
            ["I_A", "I_B", "I_C"]
        ].to_numpy(float)
    ).mean(axis=1)

    cs = np.concatenate(
        [[0.0], np.cumsum(I)]
    )
    out = np.zeros(
        len(I),
        dtype=float,
    )
    for s in range(
        0,
        max(len(I) - window + 1, 0),
    ):
        out[s] = (
            cs[s + window]
            - cs[s]
        ) / window
    return out


def rolling_lag_distance(
    x: np.ndarray,
    window: int,
    shift: int,
    robust_scale: float,
) -> np.ndarray:
    out = np.zeros(
        len(x),
        dtype=float,
    )
    robust_scale = max(
        float(robust_scale),
        1e-8,
    )

    for s in range(
        shift,
        max(len(x) - window + 1, shift),
    ):
        a = x[s:s + window]
        b = x[
            s - shift:
            s - shift + window
        ]
        out[s] = (
            np.mean(np.abs(a - b))
            / robust_scale
        )

    return out


def deterministic_spaced_selection(
    eligible: Sequence[int],
    n_events: int,
    min_gap: int,
) -> List[int]:
    """
    Deterministic selection: no model score and no stochastic search is used.
    """
    eligible = np.asarray(
        sorted(set(int(x) for x in eligible)),
        dtype=int,
    )

    if len(eligible) == 0:
        return []

    desired = min(
        int(n_events),
        len(eligible),
    )

    # First try approximately even coverage over the eligible time range.
    targets = np.linspace(
        0,
        len(eligible) - 1,
        desired,
    )

    selected: List[int] = []

    for pos in targets:
        center = int(round(pos))
        order = np.argsort(
            np.abs(
                np.arange(len(eligible))
                - center
            )
        )
        for j in order:
            s = int(eligible[j])
            if all(
                abs(s - x) >= min_gap
                for x in selected
            ):
                selected.append(s)
                break

    # Deterministic greedy fill if evenly spaced pass could not fill all events.
    if len(selected) < desired:
        for s in eligible:
            s = int(s)
            if all(
                abs(s - x) >= min_gap
                for x in selected
            ):
                selected.append(s)
            if len(selected) >= desired:
                break

    selected = sorted(selected)
    return selected[:desired]


def controlled_training_thresholds(
    df: pd.DataFrame,
    prepared: PreparedData,
    cfg: Config,
    shift: int,
    reference_lag: int,
) -> Dict[str, float]:
    """
    TRAIN-only, model-score-independent eligibility thresholds.

    For relation anomalies, activity is measured in the HISTORICAL driver
    context that should explain the response, not in the contemporaneous
    response interval.

    Lag-drift identifiability uses the contrast between:
        driver context at reference_lag
    and
        driver context at reference_lag + shift.
    """
    L = cfg.controlled_event_len
    Ld = cfg.driver_context

    T = df["T"].to_numpy(float)
    current = np.abs(
        df[
            ["I_A", "I_B", "I_C"]
        ].to_numpy(float)
    ).mean(axis=1)
    uis = ui_sum_proxy(df)

    train_ui = uis[
        :prepared.train_end
    ]
    q1 = float(
        np.quantile(
            train_ui,
            0.25,
        )
    )
    q3 = float(
        np.quantile(
            train_ui,
            0.75,
        )
    )
    ui_scale = max(
        q3 - q1,
        np.std(train_ui),
        1e-8,
    )

    net_change = np.zeros(
        len(T),
        dtype=float,
    )
    monotonicity = np.zeros(
        len(T),
        dtype=float,
    )
    historical_current = np.zeros(
        len(T),
        dtype=float,
    )
    historical_lag_contrast = np.zeros(
        len(T),
        dtype=float,
    )

    history = max(
        cfg.thermal_context,
        cfg.lag_max
        + cfg.driver_context,
        reference_lag
        + shift
        + cfg.driver_context,
        1,
    )

    start_min = history
    start_max = max(
        prepared.train_end - L,
        start_min,
    )

    train_starts = np.arange(
        start_min,
        start_max,
        cfg.controlled_candidate_step,
        dtype=int,
    )

    if len(train_starts) == 0:
        raise ValueError(
            "No TRAIN windows available for controlled-event eligibility."
        )

    for s in train_starts:
        # Thermal-response strength.
        seg = T[
            s - 1:
            s + L
        ]
        if len(seg) == L + 1:
            diff = np.diff(seg)
            net_change[s] = abs(
                seg[-1]
                - seg[0]
            )
            monotonicity[s] = (
                abs(
                    np.sum(diff)
                )
                / max(
                    np.sum(
                        np.abs(diff)
                    ),
                    1e-8,
                )
            )

        # Historical driver activity at the TRAIN-selected reference lag.
        a0 = (
            s
            - reference_lag
            - Ld
        )
        b0 = (
            s
            - reference_lag
        )

        a1 = (
            s
            - reference_lag
            - shift
            - Ld
        )
        b1 = (
            s
            - reference_lag
            - shift
        )

        if (
            a1 >= 0
            and b0 <= len(df)
        ):
            historical_current[s] = float(
                np.mean(
                    current[
                        a0:b0
                    ]
                )
            )
            historical_lag_contrast[s] = float(
                np.mean(
                    np.abs(
                        uis[
                            a0:b0
                        ]
                        - uis[
                            a1:b1
                        ]
                    )
                )
                / ui_scale
            )

    return {
        "net_temperature_change_q60":
            float(
                np.quantile(
                    net_change[
                        train_starts
                    ],
                    0.60,
                )
            ),
        "monotonicity_q50":
            float(
                np.quantile(
                    monotonicity[
                        train_starts
                    ],
                    0.50,
                )
            ),
        "historical_current_q40":
            float(
                np.quantile(
                    historical_current[
                        train_starts
                    ],
                    0.40,
                )
            ),
        "historical_lag_contrast_q60":
            float(
                np.quantile(
                    historical_lag_contrast[
                        train_starts
                    ],
                    0.60,
                )
            ),
        "ui_robust_scale":
            float(ui_scale),
        "reference_lag_min":
            float(reference_lag),
        "contrast_shift_min":
            float(shift),
    }


def eligible_event_starts(
    df: pd.DataFrame,
    prepared: PreparedData,
    cfg: Config,
    anomaly_type: str,
    severity_value: float,
    reference_lag: Optional[int] = None,
) -> Tuple[List[int], Dict[str, float]]:
    L = cfg.controlled_event_len
    Ld = cfg.driver_context
    n = len(df)

    if reference_lag is None:
        reference_lag = int(
            select_fixed_lag_from_train_raw(
                df,
                prepared,
                cfg,
            )[
                "selected_lag"
            ]
        )

    # Same positions for all lag-drift severity levels.
    eligibility_shift = max(
        int(
            cfg.lag_drift_levels[-1]
        ),
        1,
    )

    thresholds = controlled_training_thresholds(
        df,
        prepared,
        cfg,
        shift=eligibility_shift,
        reference_lag=int(
            reference_lag
        ),
    )

    history = max(
        cfg.thermal_context,
        cfg.lag_max
        + cfg.driver_context,
        int(reference_lag)
        + eligibility_shift
        + Ld,
        1,
    )

    start_lo = max(
        prepared.val_end
        + cfg.response_horizon,
        history,
    )

    start_hi = (
        n
        - L
        - cfg.response_horizon
        - 1
    )

    if start_hi <= start_lo:
        return [], thresholds

    T = df["T"].to_numpy(float)
    current = np.abs(
        df[
            ["I_A", "I_B", "I_C"]
        ].to_numpy(float)
    ).mean(axis=1)
    uis = ui_sum_proxy(df)

    mask = data_quality_mask(
        df,
        cfg,
    )

    candidates: List[int] = []

    for s in range(
        start_lo,
        start_hi + 1,
        cfg.controlled_candidate_step,
    ):
        lo = s - history
        hi = (
            s
            + L
            + cfg.response_horizon
        )

        if not np.all(
            mask[lo:hi]
        ):
            continue

        # Response characteristics.
        tseg = T[
            s - 1:
            s + L
        ]
        if len(tseg) != L + 1:
            continue

        diff = np.diff(tseg)
        net_change = abs(
            tseg[-1]
            - tseg[0]
        )
        monotonicity = (
            abs(
                np.sum(diff)
            )
            / max(
                np.sum(
                    np.abs(diff)
                ),
                1e-8,
            )
        )

        # Historical driver characteristics at the relation-relevant lag.
        a0 = (
            s
            - int(reference_lag)
            - Ld
        )
        b0 = (
            s
            - int(reference_lag)
        )

        a1 = (
            s
            - int(reference_lag)
            - eligibility_shift
            - Ld
        )
        b1 = (
            s
            - int(reference_lag)
            - eligibility_shift
        )

        if a1 < 0:
            continue

        hist_current = float(
            np.mean(
                current[
                    a0:b0
                ]
            )
        )

        hist_lag_contrast = float(
            np.mean(
                np.abs(
                    uis[
                        a0:b0
                    ]
                    - uis[
                        a1:b1
                    ]
                )
            )
            / max(
                thresholds[
                    "ui_robust_scale"
                ],
                1e-8,
            )
        )

        if anomaly_type == "response_attenuation":
            if (
                net_change
                < thresholds[
                    "net_temperature_change_q60"
                ]
                or monotonicity
                < thresholds[
                    "monotonicity_q50"
                ]
            ):
                continue

        elif anomaly_type == "lag_drift":
            if (
                net_change
                < thresholds[
                    "net_temperature_change_q60"
                ]
                or hist_current
                < thresholds[
                    "historical_current_q40"
                ]
                or hist_lag_contrast
                < thresholds[
                    "historical_lag_contrast_q60"
                ]
            ):
                continue

        elif (
            anomaly_type
            == "driver_without_thermal_response"
        ):
            if (
                hist_current
                < thresholds[
                    "historical_current_q40"
                ]
            ):
                continue

        elif (
            anomaly_type
            == "unexplained_thermal_response"
        ):
            pass

        else:
            raise ValueError(
                f"Unknown anomaly type: {anomaly_type}"
            )

        candidates.append(
            int(s)
        )

    selected = deterministic_spaced_selection(
        candidates,
        n_events=cfg.controlled_events_per_scenario,
        min_gap=max(
            cfg.controlled_min_gap,
            L
            + cfg.lag_max
            + cfg.driver_context
            + cfg.response_horizon,
        ),
    )

    return selected, thresholds


def smooth_event_envelope(
    length: int,
) -> np.ndarray:
    # Nonzero but small at both ends; avoids an exact hard edge.
    x = (
        np.arange(length, dtype=float)
        + 1.0
    ) / (
        length + 1.0
    )
    return np.sin(
        np.pi * x
    ) ** 2


def inject_controlled_scenario(
    df: pd.DataFrame,
    prepared: PreparedData,
    cfg: Config,
    anomaly_type: str,
    severity_level: int,
    severity_value: float,
    reference_lag: Optional[int] = None,
) -> Tuple[
    pd.DataFrame,
    np.ndarray,
    List[ControlledEvent],
    Dict[str, float],
]:
    """
    Deterministic controlled driver-response mismatch.

    [s,e) always denotes the RESPONSE interval to be evaluated.

    Important temporal rule:
    - response attenuation / lag drift / unexplained thermal response modify T
      inside [s,e);
    - driver-without-thermal-response modifies the HISTORICAL electrical input
      that should explain [s,e), while T[s:e) is left unchanged.

    No random time reassignment is used.
    """
    if reference_lag is None:
        reference_lag = int(
            select_fixed_lag_from_train_raw(
                df,
                prepared,
                cfg,
            )[
                "selected_lag"
            ]
        )

    starts, thresholds = eligible_event_starts(
        df,
        prepared,
        cfg,
        anomaly_type,
        severity_value,
        reference_lag=reference_lag,
    )

    out = df.copy()
    label = np.zeros(
        len(out),
        dtype=np.int64,
    )

    T = out["T"].to_numpy(float).copy()
    raw_driver = out[
        RAW_DRIVER_COLS
    ].to_numpy(float).copy()

    original_T = T.copy()
    original_driver = raw_driver.copy()

    L = cfg.controlled_event_len
    env = smooth_event_envelope(L)

    events: List[ControlledEvent] = []

    for s in starts:
        e = s + L

        perturb_start = s
        perturb_end = e

        if anomaly_type == "response_attenuation":
            retain = float(
                severity_value
            )

            # Attenuate incremental thermal response, then remove the accumulated
            # endpoint offset smoothly to avoid an artificial boundary step.
            original_path = np.concatenate(
                [[original_T[s - 1]], original_T[s:e]]
            )
            original_dt = np.diff(original_path)
            factor = 1.0 - (1.0 - retain) * env
            modified_dt = original_dt * factor
            modified_path = original_T[s - 1] + np.cumsum(modified_dt)
            endpoint_offset = modified_path[-1] - original_T[e - 1]
            correction = endpoint_offset * np.linspace(1.0 / L, 1.0, L)
            T[s:e] = modified_path - correction

        elif anomaly_type == "lag_drift":
            shift = int(
                round(
                    severity_value
                )
            )

            source = original_T[
                s - shift:
                e - shift
            ].copy()

            # y_delayed(t)=y(t-shift), with level alignment and smooth entry/
            # exit to avoid artificial step discontinuities.
            source = (
                source
                + (
                    original_T[s]
                    - source[0]
                )
            )

            T[s:e] = (
                (
                    1.0 - env
                )
                * original_T[s:e]
                + env * source
            )

        elif (
            anomaly_type
            == "driver_without_thermal_response"
        ):
            gain = float(
                severity_value
            )

            # The response interval is [s,e). Candidate lag tau uses historical
            # driver context [r-tau-Ld, r-tau) for response start r.
            #
            # To create "electrical loading change without corresponding thermal
            # response", perturb the UNION of reference-lag historical contexts
            # that should support all response windows in [s,e).
            perturb_start = (
                s
                - reference_lag
                - cfg.driver_context
            )
            perturb_end = (
                e
                - reference_lag
            )

            if perturb_start < 0:
                raise ValueError(
                    "Historical driver perturbation would start before data."
                )

            plen = (
                perturb_end
                - perturb_start
            )

            # Smooth plateau: ramp in/out but remain elevated through most of
            # the historical driver interval.
            edge = max(
                2,
                min(
                    cfg.driver_context // 3,
                    plen // 4,
                ),
            )
            w = np.ones(
                plen,
                dtype=float,
            )
            if edge > 1:
                ramp = np.linspace(
                    0.0,
                    1.0,
                    edge,
                    endpoint=False,
                )
                w[:edge] = ramp
                w[-edge:] = ramp[::-1]

            gain_curve = (
                1.0
                + gain * w
            )[:, None]

            # Change currents only; voltage and T are left untouched.
            raw_driver[
                perturb_start:perturb_end,
                3:6,
            ] = (
                original_driver[
                    perturb_start:perturb_end,
                    3:6,
                ]
                * gain_curve
            )

        elif (
            anomaly_type
            == "unexplained_thermal_response"
        ):
            amp = float(
                severity_value
            )

            T[s:e] = (
                original_T[s:e]
                + amp * env
            )

        else:
            raise ValueError(
                f"Unknown anomaly type: {anomaly_type}"
            )

        # Labels always refer to the response interval, never the raw
        # perturbation interval.
        label[s:e] = 1

        events.append(
            ControlledEvent(
                start=int(s),
                end=int(e),
                anomaly_type=anomaly_type,
                severity_level=int(
                    severity_level
                ),
                severity_value=float(
                    severity_value
                ),
                perturb_start=int(
                    perturb_start
                ),
                perturb_end=int(
                    perturb_end
                ),
            )
        )

    out["T"] = T.astype(
        np.float32
    )
    out.loc[
        :,
        RAW_DRIVER_COLS,
    ] = raw_driver.astype(
        np.float32
    )

    return (
        out,
        label,
        events,
        {
            **thresholds,
            "driver_without_response_reference_lag_min":
                float(reference_lag),
        },
    )


def window_labels_from_events(
    starts: np.ndarray,
    events: Sequence[ControlledEvent],
    horizon: int,
    min_overlap_fraction: float = 0.50,
) -> np.ndarray:
    """
    A response window is positive only if a substantial part of its target
    interval overlaps an injected event. This avoids labeling one-sample edge
    overlaps as full anomaly windows.
    """
    y = np.zeros(
        len(starts),
        dtype=np.int64,
    )

    required = max(
        1,
        int(
            math.ceil(
                horizon
                * min_overlap_fraction
            )
        ),
    )

    for i, s in enumerate(starts):
        a = int(s)
        b = a + horizon

        for ev in events:
            overlap = max(
                0,
                min(
                    b,
                    ev.end,
                )
                - max(
                    a,
                    ev.start,
                ),
            )

            if overlap >= required:
                y[i] = 1
                break

    return y


def controlled_metrics(
    y_true: np.ndarray,
    score: np.ndarray,
    threshold: float,
    starts: np.ndarray,
    events: Sequence[ControlledEvent],
    cfg: Config,
) -> Dict[str, float]:
    y_true = np.asarray(
        y_true,
        dtype=int,
    )
    score = np.asarray(
        score,
        dtype=float,
    )

    pred = (
        score > threshold
    ).astype(int)

    p, r, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            pred,
            average="binary",
            zero_division=0,
        )
    )

    negatives = y_true == 0
    positives = y_true == 1

    far = float(
        np.mean(
            pred[negatives]
        )
    ) if np.any(negatives) else float("nan")

    mdr = float(
        1.0
        - np.mean(
            pred[positives]
        )
    ) if np.any(positives) else float("nan")

    if len(
        np.unique(y_true)
    ) == 2:
        roc = float(
            roc_auc_score(
                y_true,
                score,
            )
        )
        pr = float(
            average_precision_score(
                y_true,
                score,
            )
        )
    else:
        roc = float("nan")
        pr = float("nan")

    # Event-level detection. Score becomes available at response-window end.
    detected_events = 0
    delays: List[float] = []

    for ev in events:
        hit_times: List[int] = []

        for i, s in enumerate(starts):
            a = int(s)
            b = a + cfg.response_horizon

            overlap = max(
                0,
                min(
                    b,
                    ev.end,
                )
                - max(
                    a,
                    ev.start,
                ),
            )

            required = max(
                1,
                int(
                    math.ceil(
                        cfg.response_horizon
                        * cfg.controlled_min_overlap_fraction
                    )
                ),
            )

            if (
                overlap >= required
                and pred[i] == 1
            ):
                score_time = (
                    a
                    + cfg.response_horizon
                    - 1
                )
                if (
                    score_time
                    >= ev.start
                ):
                    hit_times.append(
                        score_time
                    )

        if hit_times:
            detected_events += 1
            delays.append(
                float(
                    min(hit_times)
                    - ev.start
                )
            )

    event_recall = (
        detected_events
        / max(len(events), 1)
    )

    mean_delay = (
        float(np.mean(delays))
        if delays
        else float("nan")
    )

    return {
        "Precision_controlled_labels": float(
            p
        ),
        "Recall_controlled_labels": float(
            r
        ),
        "F1_controlled_labels": float(
            f1
        ),
        "FAR_uninjected_windows": far,
        "MDR_injected_windows": mdr,
        "ROC_AUC_controlled": roc,
        "PR_AUC_controlled": pr,
        "EventRecall": float(
            event_recall
        ),
        "MeanDetectionDelay_samples": mean_delay,
        "NumEvents": float(
            len(events)
        ),
        "NumPositiveWindows": float(
            positives.sum()
        ),
        "NumNegativeWindows": float(
            negatives.sum()
        ),
    }


def severity_protocol(
    cfg: Config,
) -> Dict[str, Tuple[float, float, float]]:
    return {
        "response_attenuation":
            tuple(
                float(x)
                for x
                in cfg.attenuation_levels
            ),
        "lag_drift":
            tuple(
                float(x)
                for x
                in cfg.lag_drift_levels
            ),
        "driver_without_thermal_response":
            tuple(
                float(x)
                for x
                in cfg.driver_gain_levels
            ),
        "unexplained_thermal_response":
            tuple(
                float(x)
                for x
                in cfg.thermal_pulse_levels
            ),
    }


# =============================================================================
# 20. One month / one seed full run
# =============================================================================

def train_full_run(
    cfg: Config,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Train one 730 seed with the revised relation-evidence design.

    Sequence:
      1) train frozen thermal baseline;
      2) build TRAIN-only direct lag-evidence bank from baseline residual;
      3) precompute direct q targets on TRAIN/validation;
      4) train DRC expected kernel p against those external q targets;
      5) calibrate anomaly score on validation only.
    """
    seed_everything(
        cfg.seed
    )

    outdir = Path(
        cfg.outdir
    )
    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_month(
        cfg.t_csv,
        cfg.v_csv,
    )
    prepared = prepare_data(
        df,
        cfg,
    )

    (
        train_starts,
        val_starts,
        test_starts,
    ) = split_starts(
        prepared,
        cfg,
    )

    train_loader = make_loader(
        prepared,
        train_starts,
        cfg,
        shuffle=False,
    )
    val_loader = make_loader(
        prepared,
        val_starts,
        cfg,
        shuffle=False,
    )
    test_loader = make_loader(
        prepared,
        test_starts,
        cfg,
        shuffle=False,
    )

    # -------------------------------------------------------------------------
    # 1) Thermal-inertia baseline
    # -------------------------------------------------------------------------
    temp = TemperatureOnlyNet(
        cfg
    ).to(device)

    temp_hist = train_temp_only(
        temp,
        train_loader,
        val_loader,
        device,
        cfg,
        outdir,
    )

    # train_temp_only reloads the best checkpoint before returning.
    train_temp = infer_temp_only(
        temp,
        train_loader,
        device,
    )
    val_temp_for_evidence = infer_temp_only(
        temp,
        val_loader,
        device,
    )

    # -------------------------------------------------------------------------
    # 2) TRAIN-only direct lag-evidence bank for p supervision
    # -------------------------------------------------------------------------
    evidence_bank = fit_lag_evidence_bank(
        prepared=prepared,
        cfg=cfg,
        train_starts=train_starts,
        train_temp_result=train_temp,
    )

    train_ev = crossfit_train_direct_q(
        prepared=prepared,
        cfg=cfg,
        train_starts=train_starts,
        train_temp_result=train_temp,
        n_folds=5,
    )
    val_ev = evidence_bank.evaluate(
        prepared=prepared,
        starts=val_starts,
        baseline_scaled=val_temp_for_evidence["pred"],
        target_scaled=val_temp_for_evidence["target"],
        cfg=cfg,
    )

    train_q_lookup = build_q_lookup(
        len(prepared.raw),
        train_starts,
        train_ev["q_direct"],
    )
    val_q_lookup = build_q_lookup(
        len(prepared.raw),
        val_starts,
        val_ev["q_direct"],
    )

    # -------------------------------------------------------------------------
    # 3) Full DRC initialized from the same frozen thermal baseline
    # -------------------------------------------------------------------------
    drc = DRCNet(
        cfg
    ).to(device)
    drc.load_temperature_baseline(
        temp,
        freeze=cfg.freeze_thermal_baseline,
    )

    drc_hist = train_drc(
        drc,
        train_loader,
        val_loader,
        device,
        cfg,
        outdir,
        train_q_lookup=train_q_lookup,
        val_q_lookup=val_q_lookup,
    )

    # -------------------------------------------------------------------------
    # 4) Reload exact best checkpoints
    # -------------------------------------------------------------------------
    temp = load_temperature_model(
        cfg,
        outdir
        / "temp_only_best_model.pt",
        device,
    )
    drc = load_drc_model(
        cfg,
        outdir
        / "drc_best_model.pt",
        device,
    )

    val_drc = infer_drc(
        drc,
        val_loader,
        device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_infer = time.perf_counter()

    test_drc = infer_drc(
        drc,
        test_loader,
        device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    drc_test_seconds = (
        time.perf_counter()
        - t_infer
    )

    val_temp = infer_temp_only(
        temp,
        val_loader,
        device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_infer = time.perf_counter()

    test_temp = infer_temp_only(
        temp,
        test_loader,
        device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    temp_test_seconds = (
        time.perf_counter()
        - t_infer
    )

    # -------------------------------------------------------------------------
    # 5) Response-model comparisons
    # -------------------------------------------------------------------------
    fixed_idx, _ = (
        select_fixed_lag_on_validation(
            val_drc,
            prepared.dt_stats,
        )
    )

    strategies = strategy_predictions(
        test_drc,
        fixed_idx,
    )

    comparison = [
        metric_row(
            name,
            test_drc["target"],
            pred,
            prepared.dt_stats,
        )
        for name, pred
        in strategies.items()
    ]
    comparison.append(
        metric_row(
            "Temperature_only",
            test_temp["target"],
            test_temp["pred"],
            prepared.dt_stats,
        )
    )

    # C2 diagnostics continue to use the independent TRAIN-only evidence target
    # that supervises p. Final C3 does not interpret this q as a test-time anomaly score.
    test_q_evidence = evidence_bank.evaluate(
        prepared=prepared,
        starts=test_starts,
        baseline_scaled=test_temp["pred"],
        target_scaled=test_temp["target"],
        cfg=cfg,
    )

    diag_result = dict(
        test_drc
    )
    diag_result[
        "q"
    ] = test_q_evidence[
        "q_direct"
    ]

    diag = build_window_diagnostics(
        diag_result,
        prepared,
        cfg,
    )

    ksum = kernel_summary(
        diag,
        diag_result,
        prepared,
        cfg,
    )

    csum = electrical_correction_summary(
        test_drc,
        prepared,
    )

    # -------------------------------------------------------------------------
    # 6) Validation-only dynamic-response anomaly calibration
    # -------------------------------------------------------------------------
    score_bundle = calibrate_response_scores(
        val_drc,
        val_temp,
        prepared,
        fixed_idx,
        cfg,
    )

    real_drc_scores = score_drc_response(
        test_drc,
        prepared,
        score_bundle,
        fixed_idx,
    )
    real_temp_score = score_temp_response(
        test_temp,
        prepared,
        score_bundle,
    )

    main_score_name = "DRC_soft_dynamic_kernel"
    main_real_score = real_drc_scores[main_score_name]["score"]
    main_threshold = score_bundle.thresholds[main_score_name]
    real_flag_rate = float(
        np.mean(
            main_real_score > main_threshold
        )
    )

    architecture_check = architecture_integrity_check(
        drc,
        temp,
        val_loader,
        device,
        cfg,
    )
    if not architecture_check["all_core_connections_pass"]:
        raise RuntimeError(
            "Architecture integrity check failed; do not use this run for the paper."
        )

    # -------------------------------------------------------------------------
    # 7) Paired block bootstrap for overlapping response windows
    # -------------------------------------------------------------------------
    bootstrap = {}

    bootstrap[
        "Full_vs_Temperature_only"
    ] = (
        moving_block_bootstrap_relative_rmse_improvement(
            test_drc["target"],
            strategies[
                "DRC_soft_dynamic_kernel"
            ],
            test_temp["pred"],
            prepared.dt_stats,
            reps=cfg.bootstrap_reps,
            block_len=cfg.bootstrap_block_windows,
            seed=cfg.seed + 100,
        )
    )

    for ref_name in (
        "DRC_hard_lag_selection",
        "DRC_uniform_lag_aggregation",
        "DRC_validation_fixed_lag",
    ):
        bootstrap[
            f"Full_vs_{ref_name}"
        ] = (
            moving_block_bootstrap_relative_rmse_improvement(
                test_drc["target"],
                strategies[
                    "DRC_soft_dynamic_kernel"
                ],
                strategies[
                    ref_name
                ],
                prepared.dt_stats,
                reps=cfg.bootstrap_reps,
                block_len=cfg.bootstrap_block_windows,
                seed=cfg.seed + 101,
            )
        )

    record = {
        "seed":
            int(cfg.seed),
        "data_audit":
            data_audit_summary(df),
        "train_windows":
            int(len(train_starts)),
        "validation_windows":
            int(len(val_starts)),
        "test_windows":
            int(len(test_starts)),
        "training_health": {
            "temperature_only":
                summarize_history(
                    temp_hist
                ),
            "full_DRC":
                summarize_history(
                    drc_hist
                ),
        },
        "direct_lag_evidence": {
            "reference_lag_train_only_min":
                int(
                    evidence_bank.reference_lag
                ),
            "crossfit_purge_radius_samples":
                int(
                    train_ev[
                        "purge_radius"
                    ][0]
                ),
            "crossfit_fold_audit":
                train_ev[
                    "fold_audit"
                ],
            "ridge_alpha":
                float(
                    cfg.evidence_ridge_alpha
                ),
            "evidence_temperature":
                float(
                    cfg.direct_evidence_temperature
                ),
            "role": (
                "TRAIN/validation-only auxiliary supervision for p_t(tau); "
                "not part of the inference anomaly score"
            ),
        },
        "efficiency": {
            "temperature_only_total_parameters":
                int(
                    sum(
                        p.numel()
                        for p in temp.parameters()
                    )
                ),
            "DRC_total_parameters":
                int(
                    sum(
                        p.numel()
                        for p in drc.parameters()
                    )
                ),
            "DRC_trainable_parameters_after_freezing":
                int(
                    sum(
                        p.numel()
                        for p in drc.parameters()
                        if p.requires_grad
                    )
                ),
            "temperature_only_training_seconds":
                float(
                    temp_hist[
                        "seconds"
                    ].sum()
                ),
            "DRC_training_seconds":
                float(
                    drc_hist[
                        "seconds"
                    ].sum()
                ),
            "temperature_only_test_inference_seconds":
                float(
                    temp_test_seconds
                ),
            "DRC_test_inference_seconds":
                float(
                    drc_test_seconds
                ),
            "DRC_ms_per_test_window":
                float(
                    1000.0
                    * drc_test_seconds
                    / max(
                        len(test_starts),
                        1,
                    )
                ),
        },
        "response_comparison":
            comparison,
        "validation_selected_fixed_lag":
            int(
                lag_values(cfg)[
                    fixed_idx
                ]
            ),
        "kernel_summary":
            dataframe_records(
                ksum
            ),
        "electrical_correction_summary":
            dataframe_records(
                csum
            ),
        "moving_block_bootstrap":
            bootstrap,
        "architecture_integrity": architecture_check,
        "real_unlabeled_score": {
            "score_design": (
                "final dynamic-aligned response consistency: validation-calibrated "
                "RMSE of the H-step dT response only"
            ),
            "main_method": main_score_name,
            "threshold": float(main_threshold),
            "validation_quantile": float(cfg.anomaly_threshold_quantile),
            "calibration_windows": int(score_bundle.calibration_windows),
            "threshold_windows": int(score_bundle.threshold_windows),
            "test_flag_rate": real_flag_rate,
            "test_flagged_windows": int(
                np.sum(main_real_score > main_threshold)
            ),
            "temperature_only_test_flag_rate": float(
                np.mean(
                    real_temp_score["score"]
                    > score_bundle.thresholds["Temperature_only"]
                )
            ),
            "claim": (
                "Descriptive only. The raw industrial month has no verified "
                "anomaly labels."
            ),
        },
    }

    return {
        "record":
            record,
        "df":
            df,
        "prepared":
            prepared,
        "train_starts":
            train_starts,
        "val_starts":
            val_starts,
        "test_starts":
            test_starts,
        "temp_model":
            temp,
        "drc_model":
            drc,
        "val_temp":
            val_temp,
        "test_temp":
            test_temp,
        "val_drc":
            val_drc,
        "test_drc":
            test_drc,
        "evidence_bank":
            evidence_bank,
        "score_bundle":
            score_bundle,
        "fixed_idx":
            fixed_idx,
        "run_dir":
            outdir,
    }


# =============================================================================
# 21. Controlled evaluation for one trained run
# =============================================================================

def controlled_eval_for_run(
    run: Dict[str, Any],
    cfg: Config,
    device: torch.device,
    paper_figure_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    df = run["df"]
    prepared = run["prepared"]
    drc = run["drc_model"]
    temp = run["temp_model"]
    test_starts = run["test_starts"]
    bundle = run["score_bundle"]
    evidence_bank = run["evidence_bank"]

    protocol = severity_protocol(
        cfg
    )

    rows: List[Dict[str, Any]] = []

    make_paper_figures = bool(
        paper_figure_dir is not None
        and int(cfg.seed) == PAPER_FIGURE_SEED
    )
    controlled_case_cache: Dict[str, Dict[str, Any]] = {}
    pr_case_cache: Dict[str, Dict[str, Any]] = {}

    clean_drc_scores = None
    if make_paper_figures:
        clean_drc_scores = score_drc_response(
            run["test_drc"],
            prepared,
            bundle,
            run["fixed_idx"],
        )

    for anomaly_type in ANOMALY_TYPES:
        values = protocol[
            anomaly_type
        ]

        for level, severity in enumerate(
            values,
            start=1,
        ):
            (
                injected_df,
                _point_label,
                events,
                eligibility_thresholds,
            ) = inject_controlled_scenario(
                df=df,
                prepared=prepared,
                cfg=cfg,
                anomaly_type=anomaly_type,
                severity_level=level,
                severity_value=severity,
                reference_lag=int(
                    evidence_bank.reference_lag
                ),
            )

            if len(events) == 0:
                rows.append({
                    "anomaly_type":
                        anomaly_type,
                    "severity_level":
                        int(level),
                    "severity_value":
                        float(severity),
                    "score_method":
                        "NO_ELIGIBLE_EVENTS",
                    "NumEvents":
                        0.0,
                    "eligibility_thresholds":
                        eligibility_thresholds,
                })
                continue

            inj_prepared = (
                prepare_with_reference_scalers(
                    injected_df,
                    prepared,
                    cfg,
                )
            )

            inj_loader = make_loader(
                inj_prepared,
                test_starts,
                cfg,
                shuffle=False,
            )

            drc_res = infer_drc(
                drc,
                inj_loader,
                device,
            )
            temp_res = infer_temp_only(
                temp,
                inj_loader,
                device,
            )

            drc_scores = score_drc_response(
                drc_res,
                inj_prepared,
                bundle,
                run["fixed_idx"],
            )
            temp_scores = score_temp_response(
                temp_res,
                inj_prepared,
                bundle,
            )

            y = window_labels_from_events(
                test_starts,
                events,
                cfg.response_horizon,
                min_overlap_fraction=(
                    cfg.controlled_min_overlap_fraction
                ),
            )

            method_scores = {
                "DRC_soft_dynamic_response": (
                    drc_scores["DRC_soft_dynamic_kernel"]["score"],
                    bundle.thresholds["DRC_soft_dynamic_kernel"],
                ),
                "Temperature_only_response": (
                    temp_scores["score"],
                    bundle.thresholds["Temperature_only"],
                ),
                # Same-trained-model lag aggregation diagnostics. These are not
                # substitutes for the separately retrained structural ablations.
                "DRC_hard_lag_response_diagnostic": (
                    drc_scores["DRC_hard_lag_selection"]["score"],
                    bundle.thresholds["DRC_hard_lag_selection"],
                ),
                "DRC_uniform_lag_response_diagnostic": (
                    drc_scores["DRC_uniform_lag_aggregation"]["score"],
                    bundle.thresholds["DRC_uniform_lag_aggregation"],
                ),
                "DRC_validation_fixed_lag_response_diagnostic": (
                    drc_scores["DRC_validation_fixed_lag"]["score"],
                    bundle.thresholds["DRC_validation_fixed_lag"],
                ),
            }

            # Fixed manuscript-figure rule: seed42, severity level 3, first
            # deterministic eligible event. No score/result-based case selection.
            if (
                make_paper_figures
                and int(level) == 3
                and len(events) > 0
            ):
                first_event = events[0]
                severity_text = (
                    f"{anomaly_type}; severity={severity:g}; first eligible event"
                )
                controlled_case_cache[anomaly_type] = {
                    "event": first_event,
                    "clean_df": df,
                    "injected_df": injected_df,
                    "time": prepared.time,
                    "test_starts": np.asarray(test_starts, dtype=np.int64),
                    "response_horizon": int(cfg.response_horizon),
                    "clean_score": np.asarray(
                        clean_drc_scores["DRC_soft_dynamic_kernel"]["score"],
                        dtype=float,
                    ),
                    "injected_score": np.asarray(
                        drc_scores["DRC_soft_dynamic_kernel"]["score"],
                        dtype=float,
                    ),
                    "threshold": float(
                        bundle.thresholds["DRC_soft_dynamic_kernel"]
                    ),
                    "title": severity_text,
                }

                if anomaly_type in (
                    "lag_drift",
                    "unexplained_thermal_response",
                ):
                    pr_case_cache[anomaly_type] = {
                        "y": np.asarray(y, dtype=int),
                        "method_scores": {
                            k: (np.asarray(v[0], dtype=float), float(v[1]))
                            for k, v in method_scores.items()
                        },
                        "title": severity_text,
                    }

            manifest = [
                {
                    "response_start_index":
                        int(ev.start),
                    "response_end_index":
                        int(ev.end),
                    "response_start_time":
                        str(
                            pd.Timestamp(
                                prepared.time[
                                    ev.start
                                ]
                            )
                        ),
                    "response_end_time":
                        str(
                            pd.Timestamp(
                                prepared.time[
                                    min(
                                        ev.end - 1,
                                        len(
                                            prepared.time
                                        ) - 1,
                                    )
                                ]
                            )
                        ),
                    "perturb_start_index":
                        (
                            None
                            if ev.perturb_start is None
                            else int(
                                ev.perturb_start
                            )
                        ),
                    "perturb_end_index":
                        (
                            None
                            if ev.perturb_end is None
                            else int(
                                ev.perturb_end
                            )
                        ),
                    "perturb_start_time":
                        (
                            None
                            if ev.perturb_start is None
                            else str(
                                pd.Timestamp(
                                    prepared.time[
                                        ev.perturb_start
                                    ]
                                )
                            )
                        ),
                    "perturb_end_time":
                        (
                            None
                            if ev.perturb_end is None
                            else str(
                                pd.Timestamp(
                                    prepared.time[
                                        min(
                                            ev.perturb_end - 1,
                                            len(
                                                prepared.time
                                            ) - 1,
                                        )
                                    ]
                                )
                            )
                        ),
                }
                for ev in events
            ]

            for method, (
                score,
                threshold,
            ) in method_scores.items():
                m = controlled_metrics(
                    y_true=y,
                    score=score,
                    threshold=threshold,
                    starts=test_starts,
                    events=events,
                    cfg=cfg,
                )

                rows.append({
                    "anomaly_type":
                        anomaly_type,
                    "severity_level":
                        int(level),
                    "severity_value":
                        float(severity),
                    "score_method":
                        method,
                    "threshold":
                        float(threshold),
                    **m,
                    "eligibility_thresholds":
                        eligibility_thresholds,
                    "event_manifest":
                        manifest,
                    "metric_scope_note": (
                        "Controlled labels identify injected relation-mismatch "
                        "intervals. Uninjected industrial windows are treated as "
                        "nominal for this benchmark, although unknown real events "
                        "may exist because the original month is unlabeled."
                    ),
                })

    if make_paper_figures:
        finalize_seed42_controlled_figures(
            controlled_case_cache,
            pr_case_cache,
            Path(paper_figure_dir),
        )

    return rows



def select_fixed_lag_from_train_raw(
    df: pd.DataFrame,
    prepared: PreparedData,
    cfg: Config,
) -> Dict[str, Any]:
    """
    Select a fixed physical lag using TRAIN data only.

    For every candidate lag:
      driver statistic = mean UI_SUM over [s-lag-Ld, s-lag)
      response statistic = mean dT over [s, s+H)

    The lag with the largest absolute Pearson correlation is selected.
    This avoids choosing a fixed lag using validation/test performance from the
    proposed model.
    """
    lags = lag_values(cfg)
    T = df["T"].to_numpy(float)
    dT = np.zeros_like(T)
    dT[1:] = np.diff(T)
    ui = ui_sum_proxy(df)

    history = max(
        cfg.thermal_context,
        cfg.lag_max + cfg.driver_context,
    )
    starts = np.arange(
        history,
        max(
            prepared.train_end
            - cfg.response_horizon,
            history,
        ),
        dtype=int,
    )

    correlations = []

    for lag in lags:
        driver_stat = []
        response_stat = []

        for s in starts:
            a = (
                s
                - int(lag)
                - cfg.driver_context
            )
            b = (
                s
                - int(lag)
            )
            if a < 0:
                continue

            x = ui[a:b]
            y = dT[
                s:
                s + cfg.response_horizon
            ]

            if (
                len(x)
                != cfg.driver_context
                or len(y)
                != cfg.response_horizon
            ):
                continue

            driver_stat.append(
                float(np.mean(x))
            )
            response_stat.append(
                float(np.mean(y))
            )

        x = np.asarray(
            driver_stat,
            dtype=float,
        )
        y = np.asarray(
            response_stat,
            dtype=float,
        )

        if (
            len(x) < 10
            or np.std(x) < 1e-12
            or np.std(y) < 1e-12
        ):
            corr = 0.0
        else:
            corr = float(
                np.corrcoef(
                    x,
                    y,
                )[0, 1]
            )
            if not np.isfinite(corr):
                corr = 0.0

        correlations.append(
            corr
        )

    correlations = np.asarray(
        correlations,
        dtype=float,
    )
    idx = int(
        np.argmax(
            np.abs(correlations)
        )
    )

    return {
        "selected_lag":
            int(lags[idx]),
        "criterion":
            "max absolute TRAIN-only Pearson correlation between lagged mean UI_SUM and future mean dT",
        "lag_curve": [
            {
                "lag": int(l),
                "correlation": float(c),
            }
            for l, c
            in zip(
                lags,
                correlations,
            )
        ],
    }



# =============================================================================
# 22. Primary-month structural ablations
# =============================================================================

def train_drc_variant_using_pretrained_thermal(
    variant_cfg: Config,
    device: torch.device,
    temp_checkpoint: Path,
) -> Dict[str, Any]:
    """
    Retrain an actual structural variant.

    The same TRAIN-only direct lag-evidence construction is used for variants
    that retain kernel-consistency learning. Uniform/fixed/no-kernel variants
    naturally ignore that target through zero kernel-loss weights.
    """
    seed_everything(
        variant_cfg.seed
    )

    outdir = Path(
        variant_cfg.outdir
    )
    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_month(
        variant_cfg.t_csv,
        variant_cfg.v_csv,
    )
    prepared = prepare_data(
        df,
        variant_cfg,
    )

    (
        train_starts,
        val_starts,
        test_starts,
    ) = split_starts(
        prepared,
        variant_cfg,
    )

    train_loader = make_loader(
        prepared,
        train_starts,
        variant_cfg,
        shuffle=False,
    )
    val_loader = make_loader(
        prepared,
        val_starts,
        variant_cfg,
        shuffle=False,
    )
    test_loader = make_loader(
        prepared,
        test_starts,
        variant_cfg,
        shuffle=False,
    )

    temp = load_temperature_model(
        variant_cfg,
        temp_checkpoint,
        device,
    )

    train_temp = infer_temp_only(
        temp,
        train_loader,
        device,
    )
    val_temp = infer_temp_only(
        temp,
        val_loader,
        device,
    )

    evidence_bank = fit_lag_evidence_bank(
        prepared=prepared,
        cfg=variant_cfg,
        train_starts=train_starts,
        train_temp_result=train_temp,
    )

    train_ev = crossfit_train_direct_q(
        prepared=prepared,
        cfg=variant_cfg,
        train_starts=train_starts,
        train_temp_result=train_temp,
        n_folds=5,
    )
    val_ev = evidence_bank.evaluate(
        prepared,
        val_starts,
        val_temp["pred"],
        val_temp["target"],
        variant_cfg,
    )

    train_q_lookup = build_q_lookup(
        len(prepared.raw),
        train_starts,
        train_ev["q_direct"],
    )
    val_q_lookup = build_q_lookup(
        len(prepared.raw),
        val_starts,
        val_ev["q_direct"],
    )

    drc = DRCNet(
        variant_cfg
    ).to(device)
    drc.load_temperature_baseline(
        temp,
        freeze=variant_cfg.freeze_thermal_baseline,
    )

    hist = train_drc(
        drc,
        train_loader,
        val_loader,
        device,
        variant_cfg,
        outdir,
        train_q_lookup=train_q_lookup,
        val_q_lookup=val_q_lookup,
    )

    drc = load_drc_model(
        variant_cfg,
        outdir
        / "drc_best_model.pt",
        device,
    )

    val_drc = infer_drc(
        drc,
        val_loader,
        device,
    )
    test_drc = infer_drc(
        drc,
        test_loader,
        device,
    )
    test_temp = infer_temp_only(
        temp,
        test_loader,
        device,
    )

    fixed_idx, _ = (
        select_fixed_lag_on_validation(
            val_drc,
            prepared.dt_stats,
        )
    )

    # Direct q is used for kernel diagnostics.
    test_q_evidence = evidence_bank.evaluate(
        prepared=prepared,
        starts=test_starts,
        baseline_scaled=test_temp["pred"],
        target_scaled=test_temp["target"],
        cfg=variant_cfg,
    )
    diag_result = dict(
        test_drc
    )
    diag_result["q"] = test_q_evidence[
        "q_direct"
    ]

    result = {
        "training_health":
            summarize_history(hist),
        "Full_variant":
            regression_metrics(
                test_drc["target"],
                test_drc["pred"],
                prepared.dt_stats,
            ),
        "Temperature_only":
            regression_metrics(
                test_temp["target"],
                test_temp["pred"],
                prepared.dt_stats,
            ),
        "validation_selected_fixed_lag":
            int(
                lag_values(
                    variant_cfg
                )[fixed_idx]
            ),
        "direct_evidence_reference_lag":
            int(
                evidence_bank.reference_lag
            ),
        "kernel_summary":
            dataframe_records(
                kernel_summary(
                    build_window_diagnostics(
                        diag_result,
                        prepared,
                        variant_cfg,
                    ),
                    diag_result,
                    prepared,
                    variant_cfg,
                )
            ),
    }

    return result


# =============================================================================
# 23. Cross-month generalization
# =============================================================================

def evaluate_cross_month(
    source_cfg: Config,
    source_prepared: PreparedData,
    source_checkpoint: Path,
    target_month: str,
    data_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    target_t, target_v = month_paths(
        data_dir,
        target_month,
    )
    target_df = load_month(
        target_t,
        target_v,
    )

    target_cfg = replace(
        source_cfg,
        t_csv=target_t,
        v_csv=target_v,
    )

    target_prepared = (
        prepare_with_reference_scalers(
            target_df,
            source_prepared,
            target_cfg,
        )
    )

    _, _, target_starts = split_starts(
        target_prepared,
        target_cfg,
    )

    target_loader = make_loader(
        target_prepared,
        target_starts,
        target_cfg,
        shuffle=False,
    )

    model = load_drc_model(
        source_cfg,
        source_checkpoint,
        device,
    )

    result = infer_drc(
        model,
        target_loader,
        device,
    )

    metrics = regression_metrics(
        result["target"],
        result["pred"],
        source_prepared.dt_stats,
    )

    diag = kernel_summary(
        build_window_diagnostics(
            result,
            target_prepared,
            target_cfg,
        ),
        result,
        target_prepared,
        target_cfg,
    )

    return {
        "target_month":
            target_month,
        "response_metrics":
            metrics,
        "kernel_summary":
            dataframe_records(diag),
        "target_test_windows":
            int(len(target_starts)),
        "note": (
            "Target month is transformed using source-month TRAIN scalers only; "
            "no target-month training or validation information is used."
        ),
    }


# =============================================================================
# 24. Aggregation helpers
# =============================================================================

def get_method_metric(
    run_record: Dict[str, Any],
    method: str,
    metric: str,
) -> float:
    for row in run_record[
        "response_comparison"
    ]:
        if row["method"] == method:
            return float(
                row[metric]
            )
    raise KeyError(
        f"{method}/{metric} not found"
    )


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(
        [
            float(x)
            for x in values
            if np.isfinite(float(x))
        ],
        dtype=float,
    )
    if len(arr) == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "n": 0,
        }
    return {
        "mean": float(
            np.mean(arr)
        ),
        "std": float(
            np.std(
                arr,
                ddof=1,
            )
        ) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
    }


def aggregate_main_runs(
    records_by_month: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    summary = {}

    methods = (
        "DRC_soft_dynamic_kernel",
        "Temperature_only",
        "DRC_hard_lag_selection",
        "DRC_uniform_lag_aggregation",
        "DRC_validation_fixed_lag",
    )

    for month, rows in records_by_month.items():
        month_summary = {}

        for method in methods:
            month_summary[method] = {
                metric: mean_std([
                    get_method_metric(
                        r,
                        method,
                        metric,
                    )
                    for r in rows
                ])
                for metric in (
                    "MAE_dT_degC_per_min",
                    "RMSE_dT_degC_per_min",
                    "R2",
                )
            }

        # Direct contribution differences per seed.
        full_rmse = [
            get_method_metric(
                r,
                "DRC_soft_dynamic_kernel",
                "RMSE_dT_degC_per_min",
            )
            for r in rows
        ]
        temp_rmse = [
            get_method_metric(
                r,
                "Temperature_only",
                "RMSE_dT_degC_per_min",
            )
            for r in rows
        ]
        fixed_rmse = [
            get_method_metric(
                r,
                "DRC_validation_fixed_lag",
                "RMSE_dT_degC_per_min",
            )
            for r in rows
        ]
        uniform_rmse = [
            get_method_metric(
                r,
                "DRC_uniform_lag_aggregation",
                "RMSE_dT_degC_per_min",
            )
            for r in rows
        ]

        month_summary[
            "paired_relative_improvements"
        ] = {
            "Full_vs_TemperatureOnly":
                mean_std([
                    (b - a)
                    / max(b, 1e-12)
                    for a, b
                    in zip(
                        full_rmse,
                        temp_rmse,
                    )
                ]),
            "Soft_vs_Fixed":
                mean_std([
                    (b - a)
                    / max(b, 1e-12)
                    for a, b
                    in zip(
                        full_rmse,
                        fixed_rmse,
                    )
                ]),
            "Soft_vs_Uniform":
                mean_std([
                    (b - a)
                    / max(b, 1e-12)
                    for a, b
                    in zip(
                        full_rmse,
                        uniform_rmse,
                    )
                ]),
        }

        summary[
            month
        ] = month_summary

    return summary


def aggregate_controlled_rows(
    rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    grouped: Dict[
        Tuple[str, int, str],
        List[Dict[str, Any]],
    ] = {}

    for r in rows:
        if (
            r.get("score_method")
            == "NO_ELIGIBLE_EVENTS"
        ):
            continue

        key = (
            str(r["anomaly_type"]),
            int(r["severity_level"]),
            str(r["score_method"]),
        )
        grouped.setdefault(
            key,
            [],
        ).append(r)

    out = []

    metrics = (
        "Precision_controlled_labels",
        "Recall_controlled_labels",
        "F1_controlled_labels",
        "FAR_uninjected_windows",
        "ROC_AUC_controlled",
        "PR_AUC_controlled",
        "EventRecall",
        "MeanDetectionDelay_samples",
    )

    for (
        anomaly_type,
        severity_level,
        method,
    ), rs in sorted(
        grouped.items()
    ):
        row = {
            "anomaly_type":
                anomaly_type,
            "severity_level":
                severity_level,
            "score_method":
                method,
            "num_runs":
                len(rs),
        }
        for m in metrics:
            row[m] = mean_std([
                float(x[m])
                for x in rs
                if m in x
                and x[m] is not None
                and np.isfinite(
                    float(x[m])
                )
            ])
        out.append(row)

    return {
        "grouped_summary":
            out
    }



def run_primary_sensitivity(
    base_cfg: Config,
    data_dir: Path,
    primary_month: str,
    seed: int,
    root: Path,
    temp_checkpoint: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Compact one-factor sensitivity analysis on one representative month/seed.

    Central settings are the final proposed configuration. Each variant changes
    exactly one factor; no test result is used to choose the tested values.
    """
    specs = {
        "lag_max": [
            30,
            60,
            90,
        ],
        "driver_context": [
            15,
            30,
            60,
        ],
        "lambda_kernel_match": [
            0.25,
            0.50,
            1.00,
        ],
        "beta": [
            0.20,
            0.35,
            0.70,
        ],
    }

    central = {
        "lag_max":
            int(base_cfg.lag_max),
        "driver_context":
            int(base_cfg.driver_context),
        "lambda_kernel_match":
            float(
                base_cfg.lambda_kernel_match
            ),
        "beta":
            float(base_cfg.beta),
    }

    out: Dict[str, Any] = {
        "seed":
            int(seed),
        "primary_month":
            primary_month,
        "central_settings":
            central,
        "note": (
            "One-factor sensitivity only. Values are predeclared around the "
            "final configuration and are not selected from test performance."
        ),
        "factors":
            {},
    }

    for factor, values in specs.items():
        factor_rows = []

        for value in values:
            if (
                float(value)
                == float(
                    central[factor]
                )
            ):
                factor_rows.append({
                    "value":
                        value,
                    "is_central":
                        True,
                    "source":
                        "main full-model run",
                })
                continue

            variant_dir = (
                root
                / "sensitivity"
                / primary_month
                / factor
                / str(value)
                / f"seed_{seed}"
            )

            cfg = clone_cfg_for_month(
                base_cfg,
                data_dir,
                primary_month,
                seed,
                variant_dir,
                **{
                    factor:
                        value
                },
            )

            print(
                f"\n=== SENSITIVITY {factor}={value} "
                f"month={primary_month} seed={seed} ==="
            )

            result = (
                train_drc_variant_using_pretrained_thermal(
                    cfg,
                    device,
                    temp_checkpoint,
                )
            )

            factor_rows.append({
                "value":
                    value,
                "is_central":
                    False,
                "Full_variant":
                    result[
                        "Full_variant"
                    ],
                "kernel_summary":
                    result[
                        "kernel_summary"
                    ],
                "training_health":
                    result[
                        "training_health"
                    ],
            })

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        out["factors"][
            factor
        ] = factor_rows

    return out




# =============================================================================
# 25. STRICT PROTOCOL V1.0 — FULL DRC ONLY
# =============================================================================
#
# IMPORTANT
# ---------
# Everything above this line is copied from the frozen
# drc_net_730_final_converged_v2 implementation.
#
# This V1.0 runner changes ONLY experiment execution:
#   - strict split/guard management;
#   - Train-only epoch selection followed by full-Train refit;
#   - Validation-A / Validation-B normal-only score calibration;
#   - frozen controlled-event manifest;
#   - explicit leakage assertions;
#   - Window-F1 + true Event-F1;
#   - per-seed PT + NPZ + JSON persistence and restart support.
#
# It does NOT change:
#   - DRCNet architecture;
#   - thermal baseline architecture;
#   - raw three-phase U/I input;
#   - candidate lag grid;
#   - explicit thermal-driver matcher;
#   - soft lag kernel;
#   - lag correction decoder;
#   - auxiliary lag target construction;
#   - DRC loss terms or their default weights;
#   - final response-RMSE anomaly score;
#   - controlled-anomaly perturbation formulas.
#
# The method described in the manuscript is therefore preserved.
# =============================================================================


STRICT_PROTOCOL_VERSION = "DRC730_PROTOCOL_V1_0"
STRICT_DEFAULT_SEEDS = (
    42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032
)


# -----------------------------------------------------------------------------
# 25.1 File/hash helpers
# -----------------------------------------------------------------------------

def strict_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def strict_json_load(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def strict_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            json_safe(obj),
            f,
            indent=2,
            ensure_ascii=False,
        )


def strict_resolve_project_root(script_path: Path) -> Path:
    """
    Expected layout:
        730final/
          730T.csv
          730V.csv
          00_xxx/
          01_full_drc/
              01_full_drc.py
    """
    script_dir = script_path.resolve().parent
    parent = script_dir.parent
    if (parent / "730T.csv").exists() and (parent / "730V.csv").exists():
        return parent
    if (script_dir / "730T.csv").exists() and (script_dir / "730V.csv").exists():
        return script_dir
    return parent


def strict_protocol_semantic_fingerprint(
    lock: Dict[str, Any],
    manifest: Dict[str, Any],
    audit: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Cross-environment semantic fingerprint.

    The JSON byte hash may differ across Python/NumPy environments because of
    serialization/float text representation. For deciding whether two duplicated
    protocol folders represent the SAME frozen benchmark, compare the scientific
    content that actually affects later experiments:
      - raw-data hashes;
      - chronological split/guard;
      - event count/length;
      - severity protocol;
      - threshold rule and zero rule;
      - every frozen event location/dependency interval for every anomaly family.

    TRAIN-only eligibility floating thresholds are intentionally NOT used to
    decide duplicate equivalence here, because 01 never re-selects event positions;
    it consumes the already-frozen event manifest. Each candidate protocol set
    must still pass its own LOCK/AUDIT/hash checks before reaching this comparison.
    """
    families: Dict[str, Any] = {}

    for anomaly_type in sorted(manifest["anomaly_families"].keys()):
        family = manifest["anomaly_families"][anomaly_type]
        events = []
        for r in family["events"]:
            events.append({
                "event_id": int(r["event_id"]),
                "response_start_index": int(r["response_start_index"]),
                "response_end_index_exclusive": int(
                    r["response_end_index_exclusive"]
                ),
                "dependency_start_index": int(r["dependency_start_index"]),
                "dependency_end_index_exclusive": int(
                    r["dependency_end_index_exclusive"]
                ),
            })
        families[anomaly_type] = {
            "severity_values": [
                float(x) for x in family["severity_values"]
            ],
            "selected_event_count": int(family["selected_event_count"]),
            "events": events,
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
        "event_count_per_family": int(lock["event_count_per_family"]),
        "event_length_samples": int(lock["event_length_samples"]),
        "severity_protocol": {
            str(k): [float(x) for x in v]
            for k, v in sorted(lock["severity_protocol"].items())
        },
        "threshold_rule": {
            "source": str(lock["threshold_rule"]["source"]),
            "quantile": float(lock["threshold_rule"]["quantile"]),
            "uses_anomaly_labels": bool(
                lock["threshold_rule"]["uses_anomaly_labels"]
            ),
        },
        "zero_rule": {
            "raw_zero_rows_removed": bool(
                lock["zero_rule"]["raw_zero_rows_removed"]
            ),
            "event_dependency_blocks_with_zero_are_ineligible": bool(
                lock["zero_rule"][
                    "event_dependency_blocks_with_zero_are_ineligible"
                ]
            ),
        },
        "outer_split": {
            "train_end_exclusive": int(
                audit["outer_split"]["train_end_exclusive"]
            ),
            "validation_end_exclusive": int(
                audit["outer_split"]["validation_end_exclusive"]
            ),
        },
        "anomaly_families": families,
    }


def strict_semantic_fingerprint_sha256(
    obj: Dict[str, Any],
) -> str:
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def strict_find_protocol_files(
    project_root: Path,
    explicit_protocol_dir: Optional[str] = None,
) -> Tuple[Path, Path, Path]:
    """
    Find the official 00 protocol set safely.

    Why this exists:
    The 00 package can contain a packaged top-level copy AND a newly generated
    local ``drc_730_protocol_audit_outputs`` copy. Their JSON byte hashes can
    differ even when the actual frozen experiment definition is identical.

    Safety rule:
      1) Every candidate must be internally self-consistent:
           actual manifest hash == its PROTOCOL_LOCK hash
                                == its PROTOCOL_AUDIT_REPORT hash.
      2) Compare duplicated candidates by a SCIENTIFIC/SEMANTIC fingerprint
         containing raw-data hashes, split/guard rules, threshold/zero rules,
         severities, and every frozen event index.
      3) If semantic fingerprints differ -> HARD STOP.
      4) If semantics are identical -> prefer the locally generated audit-output
         folder, then the shallowest path deterministically.

    This never permits two genuinely different event manifests to be mixed.
    """
    if explicit_protocol_dir:
        roots = [Path(explicit_protocol_dir).expanduser().resolve()]
    else:
        roots = sorted(
            p for p in project_root.iterdir()
            if p.is_dir() and p.name.startswith("00")
        )

    candidates: List[Tuple[Path, Path, Path]] = []

    for root in roots:
        # Exact root first.
        direct_lock = root / "PROTOCOL_LOCK.json"
        direct_manifest = root / "CONTROLLED_EVENT_MANIFEST.json"
        direct_audit = root / "PROTOCOL_AUDIT_REPORT.json"
        if (
            direct_lock.exists()
            and direct_manifest.exists()
            and direct_audit.exists()
        ):
            candidates.append(
                (
                    direct_lock.resolve(),
                    direct_manifest.resolve(),
                    direct_audit.resolve(),
                )
            )

        # Then nested complete output folders.
        for lock_path in root.rglob("PROTOCOL_LOCK.json"):
            d = lock_path.parent
            manifest = d / "CONTROLLED_EVENT_MANIFEST.json"
            audit = d / "PROTOCOL_AUDIT_REPORT.json"
            triple = (
                lock_path.resolve(),
                manifest.resolve(),
                audit.resolve(),
            )
            if manifest.exists() and audit.exists():
                candidates.append(triple)

    # Deduplicate exact path triples.
    unique: List[Tuple[Path, Path, Path]] = []
    seen = set()
    for triple in candidates:
        key = tuple(str(x) for x in triple)
        if key not in seen:
            seen.add(key)
            unique.append(triple)

    if len(unique) == 0:
        raise FileNotFoundError(
            "Could not find a complete 00 protocol set containing "
            "PROTOCOL_LOCK.json, CONTROLLED_EVENT_MANIFEST.json and "
            "PROTOCOL_AUDIT_REPORT.json."
        )

    validated = []

    for lock_path, manifest_path, audit_path in unique:
        lock = strict_json_load(lock_path)
        manifest = strict_json_load(manifest_path)
        audit = strict_json_load(audit_path)

        if str(lock.get("protocol_version")) != STRICT_PROTOCOL_VERSION:
            raise RuntimeError(
                "Unexpected protocol version in:\n%s"
                % lock_path.parent
            )
        if not bool(lock.get("locked")):
            raise RuntimeError(
                "Unlocked protocol set found:\n%s"
                % lock_path.parent
            )
        if audit.get("status") != "PASS":
            raise RuntimeError(
                "Protocol audit status is not PASS:\n%s"
                % audit_path.parent
            )

        actual_manifest_hash = strict_sha256_file(manifest_path)
        lock_manifest_hash = str(
            lock.get("controlled_event_manifest_sha256")
        )
        audit_manifest_hash = str(
            audit.get("controlled_benchmark", {}).get("manifest_sha256")
        )

        if actual_manifest_hash != lock_manifest_hash:
            raise RuntimeError(
                "Manifest SHA256 does not match its own PROTOCOL_LOCK:\n%s"
                % manifest_path.parent
            )
        if actual_manifest_hash != audit_manifest_hash:
            raise RuntimeError(
                "Manifest SHA256 does not match its own PROTOCOL_AUDIT_REPORT:\n%s"
                % manifest_path.parent
            )

        semantic = strict_protocol_semantic_fingerprint(
            lock=lock,
            manifest=manifest,
            audit=audit,
        )
        semantic_hash = strict_semantic_fingerprint_sha256(
            semantic
        )

        validated.append({
            "lock_path": lock_path,
            "manifest_path": manifest_path,
            "audit_path": audit_path,
            "manifest_byte_sha256": actual_manifest_hash,
            "semantic_sha256": semantic_hash,
            "semantic": semantic,
        })

    semantic_groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in validated:
        semantic_groups.setdefault(
            item["semantic_sha256"],
            []
        ).append(item)

    if len(semantic_groups) > 1:
        lines = [
            "Multiple SCIENTIFICALLY DIFFERENT protocol sets were found. "
            "Refusing to guess."
        ]
        for sem_hash, items in semantic_groups.items():
            lines.append("\nSemantic fingerprint: " + sem_hash)
            for item in items:
                lines.append(
                    "  - %s | manifest-bytes=%s"
                    % (
                        item["lock_path"].parent,
                        item["manifest_byte_sha256"],
                    )
                )
        lines.append(
            "\nThe differing protocol folders must be reconciled before training."
        )
        raise RuntimeError("\n".join(lines))

    equivalent = next(iter(semantic_groups.values()))

    def _preference(item: Dict[str, Any]) -> Tuple[int, int, str]:
        folder = item["lock_path"].parent
        name = folder.name.lower()

        # Prefer the output generated by the user's local 00 audit run.
        local_output_priority = (
            0
            if (
                name == "drc_730_protocol_audit_outputs"
                or name == "outputs"
            )
            else 1
        )

        try:
            rel = folder.relative_to(project_root)
            depth = len(rel.parts)
        except ValueError:
            depth = len(folder.parts)

        return (
            local_output_priority,
            depth,
            str(folder).lower(),
        )

    equivalent = sorted(
        equivalent,
        key=_preference,
    )
    chosen = equivalent[0]

    if len(equivalent) > 1:
        distinct_byte_hashes = sorted(
            set(
                item["manifest_byte_sha256"]
                for item in equivalent
            )
        )
        print(
            "[PROTOCOL] Found %d semantically equivalent protocol copies."
            % len(equivalent)
        )
        if len(distinct_byte_hashes) > 1:
            print(
                "[PROTOCOL] Their JSON byte-level manifest hashes differ, "
                "but raw-data hashes, split/guard rules, severities and ALL "
                "frozen event indices are identical."
            )
        print(
            "[PROTOCOL] Using the locally generated/canonical set:"
        )
        print(
            "           " + str(chosen["lock_path"].parent)
        )
        print(
            "[PROTOCOL] Chosen manifest SHA256: "
            + chosen["manifest_byte_sha256"]
        )
        print(
            "[PROTOCOL] Semantic fingerprint: "
            + chosen["semantic_sha256"]
        )

    return (
        chosen["lock_path"],
        chosen["manifest_path"],
        chosen["audit_path"],
    )

# -----------------------------------------------------------------------------
# 25.2 Strict data preparation and raw-time guards
# -----------------------------------------------------------------------------

def strict_prepare_data(
    df: pd.DataFrame,
    cfg: Config,
    scaler_fit_end: int,
    logical_train_end: int,
    logical_val_end: int,
) -> PreparedData:
    """
    Frozen preprocessing with an explicit scaler-fit boundary.

    No zero-valued electrical row is removed. Only non-finite values and optional
    site-approved temperature limits affect gross_valid, exactly as in the frozen
    method implementation.
    """
    n = len(df)
    if not (0 < scaler_fit_end <= logical_train_end <= logical_val_end <= n):
        raise ValueError("Invalid strict_prepare_data boundaries.")

    T = df["T"].to_numpy(np.float32)
    driver_df = build_driver_feature_frame(df, cfg)
    feature_names = list(driver_df.columns)
    X = driver_df.to_numpy(np.float32)

    dT = np.zeros_like(T, dtype=np.float32)
    dT[1:] = T[1:] - T[:-1]

    gross_valid = (
        np.isfinite(T)
        & np.all(
            np.isfinite(
                df[RAW_DRIVER_COLS].to_numpy(np.float32)
            ),
            axis=1,
        )
    )
    if cfg.temp_gross_min is not None:
        gross_valid &= (T > cfg.temp_gross_min)
    if cfg.temp_gross_max is not None:
        gross_valid &= (T < cfg.temp_gross_max)

    fit_mask = gross_valid[:scaler_fit_end]
    if int(fit_mask.sum()) < 100:
        raise ValueError("Too few valid points in scaler-fit region.")

    t_stats = fit_robust_stats(
        T[:scaler_fit_end][fit_mask, None]
    )
    dt_stats = fit_robust_stats(
        dT[:scaler_fit_end][fit_mask, None]
    )
    driver_stats = fit_robust_stats(
        X[:scaler_fit_end][fit_mask]
    )

    T_s = t_stats.transform(
        T[:, None]
    ).astype(np.float32).squeeze(1)
    dT_s = dt_stats.transform(
        dT[:, None]
    ).astype(np.float32).squeeze(1)
    X_s = driver_stats.transform(
        X
    ).astype(np.float32)

    return PreparedData(
        raw=df,
        time=df["时间"].to_numpy(),
        T_scaled=T_s,
        dT_scaled=dT_s,
        drivers_scaled=X_s,
        gross_valid=gross_valid,
        train_end=int(logical_train_end),
        val_end=int(logical_val_end),
        t_stats=t_stats,
        dt_stats=dt_stats,
        driver_stats=driver_stats,
        driver_feature_names=feature_names,
    )


def strict_history(cfg: Config) -> int:
    return int(
        max(
            cfg.thermal_context,
            cfg.lag_max + cfg.driver_context,
        )
    )


def strict_region_starts(
    prepared: PreparedData,
    cfg: Config,
    region_start: int,
    region_end: int,
) -> np.ndarray:
    """
    A legal response window s must satisfy:
        [s-history, s) and [s, s+H)
    both lie entirely inside [region_start, region_end).
    """
    history = strict_history(cfg)
    lo = int(region_start + history)
    hi = int(region_end - cfg.response_horizon + 1)

    if hi <= lo:
        return np.empty(0, dtype=np.int64)

    starts = np.arange(lo, hi, dtype=np.int64)
    keep = []
    for s in starts:
        keep.append(
            bool(
                np.all(
                    prepared.gross_valid[
                        s-history:
                        s+cfg.response_horizon
                    ]
                )
            )
        )
    return starts[np.asarray(keep, dtype=bool)]


def strict_assert_region_dependencies(
    starts: np.ndarray,
    region_start: int,
    region_end: int,
    cfg: Config,
    name: str,
) -> None:
    if len(starts) == 0:
        raise AssertionError("%s has zero legal windows." % name)
    h = strict_history(cfg)
    if int(np.min(starts - h)) < int(region_start):
        raise AssertionError("%s history crosses its left boundary." % name)
    if int(np.max(starts + cfg.response_horizon)) > int(region_end):
        raise AssertionError("%s target crosses its right boundary." % name)


def strict_raw_dependency_bounds(
    starts: np.ndarray,
    cfg: Config,
) -> Tuple[int, int]:
    h = strict_history(cfg)
    return (
        int(np.min(starts - h)),
        int(np.max(starts + cfg.response_horizon)),
    )


def strict_assert_disjoint_dependencies(
    starts_a: np.ndarray,
    starts_b: np.ndarray,
    cfg: Config,
    name_a: str,
    name_b: str,
) -> None:
    a0, a1 = strict_raw_dependency_bounds(starts_a, cfg)
    b0, b1 = strict_raw_dependency_bounds(starts_b, cfg)
    if not (a1 <= b0 or b1 <= a0):
        raise AssertionError(
            "%s and %s share raw dependency samples." % (name_a, name_b)
        )


# -----------------------------------------------------------------------------
# 25.3 Explicit CAUSAL inference
# -----------------------------------------------------------------------------

@torch.no_grad()
def strict_infer_drc_causal(
    model: DRCNet,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """
    Test/validation prediction calls DRCNet with target=None.

    This is stronger than merely relying on the fact that the frozen forward()
    does not use target to form p or pred. It makes target-independence explicit
    in the executable inference path.
    """
    model.eval()

    store = {
        "starts": [],
        "target": [],
        "baseline": [],
        "weighted_correction": [],
        "candidate_correction": [],
        "candidate_pred": [],
        "pred": [],
        "p": [],
        "kernel_logits": [],
    }

    for thermal, driver_buf, target, starts in loader:
        thermal = thermal.to(device)
        driver_buf = driver_buf.to(device)

        out = model(
            thermal,
            driver_buf,
            target=None,
        )

        store["starts"].append(starts.numpy())
        store["target"].append(target.numpy())
        for k in (
            "baseline",
            "weighted_correction",
            "candidate_correction",
            "candidate_pred",
            "pred",
            "p",
            "kernel_logits",
        ):
            store[k].append(out[k].detach().cpu().numpy())

    return {
        k: np.concatenate(v, axis=0)
        for k, v in store.items()
    }


# -----------------------------------------------------------------------------
# 25.4 Train-only model selection -> full-Train refit
# -----------------------------------------------------------------------------

def strict_train_temp_fixed_epochs(
    model: TemperatureOnlyNet,
    train_loader: DataLoader,
    device: torch.device,
    cfg: Config,
    epochs: int,
) -> pd.DataFrame:
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    history = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        vals = []
        t0 = time.time()

        for thermal, _, target, _ in train_loader:
            thermal = thermal.to(device)
            target = target.to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(thermal)
            loss = F.smooth_l1_loss(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )
            opt.step()
            vals.append(float(loss.detach().cpu()))

        row = {
            "epoch": int(epoch),
            "train_total": float(np.mean(vals)),
            "seconds": float(time.time() - t0),
        }
        history.append(row)
        print(
            "[FINAL T-only] epoch %03d/%03d | train=%.6f"
            % (epoch, int(epochs), row["train_total"])
        )

    return pd.DataFrame(history)


def strict_train_drc_fixed_epochs(
    model: DRCNet,
    train_loader: DataLoader,
    device: torch.device,
    cfg: Config,
    epochs: int,
    train_q_lookup: np.ndarray,
) -> pd.DataFrame:
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    history = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        model.keep_frozen_baseline_eval()

        accum = {
            "total": [],
            "mix": [],
            "energy": [],
            "kernel_match": [],
            "residual": [],
            "baseline": [],
            "q_confidence": [],
            "curvature": [],
        }
        t0 = time.time()

        for thermal, driver_buf, target, starts in train_loader:
            thermal = thermal.to(device)
            driver_buf = driver_buf.to(device)
            target = target.to(device)

            opt.zero_grad(set_to_none=True)
            out = model(
                thermal,
                driver_buf,
                target,
            )

            q_target = torch.from_numpy(
                train_q_lookup[
                    starts.numpy()
                ].astype(np.float32)
            ).to(device)

            loss, parts = drc_loss(
                out,
                target,
                cfg,
                q_target=q_target,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )
            opt.step()

            for k, v in parts.items():
                accum[k].append(v)

        row = {
            "epoch": int(epoch),
            "train_total": float(np.mean(accum["total"])),
            "train_mix": float(np.mean(accum["mix"])),
            "train_energy": float(np.mean(accum["energy"])),
            "train_kernel_match": float(np.mean(accum["kernel_match"])),
            "train_residual": float(np.mean(accum["residual"])),
            "train_baseline": float(np.mean(accum["baseline"])),
            "train_q_confidence": float(np.mean(accum["q_confidence"])),
            "train_curvature": float(np.mean(accum["curvature"])),
            "seconds": float(time.time() - t0),
        }
        history.append(row)
        print(
            "[FINAL DRC] epoch %03d/%03d | train=%.6f"
            % (epoch, int(epochs), row["train_total"])
        )

    return pd.DataFrame(history)


# -----------------------------------------------------------------------------
# 25.5 Model/checkpoint persistence
# -----------------------------------------------------------------------------

def strict_checkpoint_payload(
    model: nn.Module,
    cfg: Config,
    seed: int,
    selected_epochs: int,
    protocol_fingerprint: Dict[str, Any],
    role: str,
) -> Dict[str, Any]:
    return {
        "role": role,
        "model_state": model.state_dict(),
        "config": asdict(cfg),
        "seed": int(seed),
        "selected_epochs": int(selected_epochs),
        "protocol_fingerprint": protocol_fingerprint,
    }


def strict_save_state_dict_npz(
    path: Path,
    models: Dict[str, nn.Module],
    metadata: Dict[str, Any],
) -> None:
    """
    Portable NPZ backup of model parameters in addition to canonical .pt files.
    """
    arrays: Dict[str, np.ndarray] = {}
    key_map: Dict[str, str] = {}

    for model_name, model in models.items():
        for key, tensor in model.state_dict().items():
            safe_key = (
                model_name
                + "__"
                + key.replace(".", "__DOT__")
            )
            arrays[safe_key] = tensor.detach().cpu().numpy()
            key_map[safe_key] = model_name + "::" + key

    meta = dict(metadata)
    meta["state_key_map"] = key_map
    arrays["__metadata_json__"] = np.asarray(
        json.dumps(
            json_safe(meta),
            ensure_ascii=False,
            sort_keys=True,
        )
    )

    np.savez_compressed(str(path), **arrays)

    # Immediate reload verification.
    with np.load(str(path), allow_pickle=False) as z:
        for k, arr in arrays.items():
            if k not in z.files:
                raise RuntimeError("NPZ verification missing key: %s" % k)
            loaded = z[k]
            expected = np.asarray(arr)
            if loaded.shape != expected.shape:
                raise RuntimeError("NPZ verification shape mismatch: %s" % k)
            if loaded.dtype.kind in ("U", "S", "O"):
                if not np.array_equal(loaded, expected):
                    raise RuntimeError("NPZ verification value mismatch: %s" % k)
            else:
                if not np.array_equal(loaded, expected):
                    raise RuntimeError("NPZ verification value mismatch: %s" % k)


def strict_reload_checkpoint_verify(
    original_temp: TemperatureOnlyNet,
    original_drc: DRCNet,
    temp_ckpt: Path,
    drc_ckpt: Path,
    cfg: Config,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Verify BOTH:
      1) state_dict bytes restored from checkpoint match the just-trained model;
      2) fixed-batch predictions match before/after reload.
    """
    temp_loaded = load_temperature_model(
        cfg,
        temp_ckpt,
        device,
    )
    drc_loaded = load_drc_model(
        cfg,
        drc_ckpt,
        device,
    )

    temp_state_err = 0.0
    for key, tensor in original_temp.state_dict().items():
        other = temp_loaded.state_dict()[key]
        temp_state_err = max(
            temp_state_err,
            float(
                torch.max(
                    torch.abs(
                        tensor.detach().to(device)
                        - other.detach().to(device)
                    )
                ).cpu()
            ),
        )

    drc_state_err = 0.0
    for key, tensor in original_drc.state_dict().items():
        other = drc_loaded.state_dict()[key]
        drc_state_err = max(
            drc_state_err,
            float(
                torch.max(
                    torch.abs(
                        tensor.detach().to(device)
                        - other.detach().to(device)
                    )
                ).cpu()
            ),
        )

    thermal, driver_buf, _, _ = next(iter(loader))
    thermal = thermal[: min(16, len(thermal))].to(device)
    driver_buf = driver_buf[: len(thermal)].to(device)

    original_temp.eval()
    original_drc.eval()

    with torch.no_grad():
        temp_pred_before = original_temp(thermal)
        drc_pred_before = original_drc(
            thermal,
            driver_buf,
            target=None,
        )["pred"]

        temp_pred_after = temp_loaded(thermal)
        drc_pred_after = drc_loaded(
            thermal,
            driver_buf,
            target=None,
        )["pred"]

    temp_pred_err = float(
        torch.max(
            torch.abs(
                temp_pred_before
                - temp_pred_after
            )
        ).cpu()
    )
    drc_pred_err = float(
        torch.max(
            torch.abs(
                drc_pred_before
                - drc_pred_after
            )
        ).cpu()
    )

    tol = 1e-6
    if (
        temp_state_err > tol
        or drc_state_err > tol
        or temp_pred_err > tol
        or drc_pred_err > tol
    ):
        raise RuntimeError(
            "Checkpoint reload verification failed: "
            "temp_state=%.3e, drc_state=%.3e, "
            "temp_pred=%.3e, drc_pred=%.3e"
            % (
                temp_state_err,
                drc_state_err,
                temp_pred_err,
                drc_pred_err,
            )
        )

    return {
        "temperature_state_max_abs_error": float(temp_state_err),
        "drc_state_max_abs_error": float(drc_state_err),
        "temperature_prediction_max_abs_error": float(temp_pred_err),
        "drc_prediction_max_abs_error": float(drc_pred_err),
        "pass": True,
    }

# -----------------------------------------------------------------------------
# 25.6 Validation-A / Validation-B response-score calibration
# -----------------------------------------------------------------------------

@dataclass
class StrictScoreCalibration:
    calibrator: EmpiricalTailCalibrator
    threshold: float
    reference_raw_error: np.ndarray
    threshold_raw_error: np.ndarray
    threshold_scores: np.ndarray


def strict_fit_score_calibration(
    reference_result: Dict[str, np.ndarray],
    threshold_result: Dict[str, np.ndarray],
    prepared: PreparedData,
    cfg: Config,
    prediction_key: str = "pred",
) -> StrictScoreCalibration:
    ref_raw = response_rmse_raw(
        reference_result["target"],
        reference_result[prediction_key],
        prepared,
    )
    thr_raw = response_rmse_raw(
        threshold_result["target"],
        threshold_result[prediction_key],
        prepared,
    )

    cal = EmpiricalTailCalibrator.fit(ref_raw)
    thr_score = cal.transform(thr_raw)
    threshold = float(
        np.quantile(
            thr_score,
            cfg.anomaly_threshold_quantile,
        )
    )

    return StrictScoreCalibration(
        calibrator=cal,
        threshold=threshold,
        reference_raw_error=ref_raw,
        threshold_raw_error=thr_raw,
        threshold_scores=thr_score,
    )


# -----------------------------------------------------------------------------
# 25.7 Frozen-manifest controlled anomaly injection
# -----------------------------------------------------------------------------

def strict_manifest_events(
    manifest: Dict[str, Any],
    anomaly_type: str,
    severity_level: int,
    severity_value: float,
) -> List[ControlledEvent]:
    family = manifest["anomaly_families"][anomaly_type]
    records = family["events"]

    out = []
    for r in records:
        out.append(
            ControlledEvent(
                start=int(r["response_start_index"]),
                end=int(r["response_end_index_exclusive"]),
                anomaly_type=anomaly_type,
                severity_level=int(severity_level),
                severity_value=float(severity_value),
                perturb_start=None,
                perturb_end=None,
            )
        )
    return out


def strict_inject_from_manifest(
    df: pd.DataFrame,
    cfg: Config,
    manifest: Dict[str, Any],
    anomaly_type: str,
    severity_level: int,
    severity_value: float,
    reference_lag: int,
) -> Tuple[pd.DataFrame, List[ControlledEvent]]:
    """
    Same perturbation equations as the frozen original implementation, but event
    starts are read from the already-frozen manifest. No event-position search
    occurs here.
    """
    out = df.copy()

    T = out["T"].to_numpy(float).copy()
    raw_driver = out[RAW_DRIVER_COLS].to_numpy(float).copy()
    original_T = T.copy()
    original_driver = raw_driver.copy()

    L = cfg.controlled_event_len
    env = smooth_event_envelope(L)

    events = strict_manifest_events(
        manifest,
        anomaly_type,
        severity_level,
        severity_value,
    )

    for ev in events:
        s = int(ev.start)
        e = int(ev.end)

        if e - s != L:
            raise AssertionError(
                "Manifest event length mismatch for %s." % anomaly_type
            )

        perturb_start = s
        perturb_end = e

        if anomaly_type == "response_attenuation":
            retain = float(severity_value)

            original_path = np.concatenate(
                [[original_T[s - 1]], original_T[s:e]]
            )
            original_dt = np.diff(original_path)
            factor = 1.0 - (1.0 - retain) * env
            modified_dt = original_dt * factor
            modified_path = original_T[s - 1] + np.cumsum(modified_dt)
            endpoint_offset = (
                modified_path[-1]
                - original_T[e - 1]
            )
            correction = (
                endpoint_offset
                * np.linspace(1.0 / L, 1.0, L)
            )
            T[s:e] = modified_path - correction

        elif anomaly_type == "lag_drift":
            shift = int(round(severity_value))
            source = original_T[
                s - shift:
                e - shift
            ].copy()

            if len(source) != L:
                raise AssertionError("Lag-drift source length mismatch.")

            source = (
                source
                + (
                    original_T[s]
                    - source[0]
                )
            )
            T[s:e] = (
                (1.0 - env) * original_T[s:e]
                + env * source
            )

        elif anomaly_type == "driver_without_thermal_response":
            gain = float(severity_value)
            perturb_start = (
                s
                - reference_lag
                - cfg.driver_context
            )
            perturb_end = (
                e
                - reference_lag
            )

            if perturb_start < 0:
                raise ValueError(
                    "Historical driver perturbation starts before data."
                )

            plen = perturb_end - perturb_start
            edge = max(
                2,
                min(
                    cfg.driver_context // 3,
                    plen // 4,
                ),
            )
            w = np.ones(plen, dtype=float)
            if edge > 1:
                ramp = np.linspace(
                    0.0,
                    1.0,
                    edge,
                    endpoint=False,
                )
                w[:edge] = ramp
                w[-edge:] = ramp[::-1]

            gain_curve = (
                1.0 + gain * w
            )[:, None]

            raw_driver[
                perturb_start:perturb_end,
                3:6,
            ] = (
                original_driver[
                    perturb_start:perturb_end,
                    3:6,
                ]
                * gain_curve
            )

        elif anomaly_type == "unexplained_thermal_response":
            amp = float(severity_value)
            T[s:e] = (
                original_T[s:e]
                + amp * env
            )

        else:
            raise ValueError(
                "Unknown anomaly type: %s" % anomaly_type
            )

        ev.perturb_start = int(perturb_start)
        ev.perturb_end = int(perturb_end)

    out["T"] = T.astype(np.float32)
    out.loc[:, RAW_DRIVER_COLS] = raw_driver.astype(np.float32)

    return out, events


# -----------------------------------------------------------------------------
# 25.8 Window metrics + TRUE one-to-one Event-F1
# -----------------------------------------------------------------------------

def strict_binary_episodes(
    starts: np.ndarray,
    pred: np.ndarray,
) -> List[Tuple[int, int]]:
    """
    Return [first_window_start, last_window_start] for every continuous alarm
    episode. Windows are continuous only when their start indices differ by 1.
    """
    starts = np.asarray(starts, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)

    alarm_starts = starts[pred == 1]
    if len(alarm_starts) == 0:
        return []

    episodes = []
    a = int(alarm_starts[0])
    b = int(alarm_starts[0])

    for s in alarm_starts[1:]:
        s = int(s)
        if s == b + 1:
            b = s
        else:
            episodes.append((a, b))
            a = s
            b = s
    episodes.append((a, b))
    return episodes


def strict_event_positive_window_range(
    starts: np.ndarray,
    ev: ControlledEvent,
    cfg: Config,
) -> Optional[Tuple[int, int]]:
    required = max(
        1,
        int(
            math.ceil(
                cfg.response_horizon
                * cfg.controlled_min_overlap_fraction
            )
        ),
    )

    pos = []
    for s in starts:
        a = int(s)
        b = a + cfg.response_horizon
        overlap = max(
            0,
            min(b, int(ev.end))
            - max(a, int(ev.start)),
        )
        if overlap >= required:
            pos.append(a)

    if not pos:
        return None
    return int(min(pos)), int(max(pos))


def strict_controlled_metrics(
    y_true: np.ndarray,
    calibrated_score: np.ndarray,
    raw_score: np.ndarray,
    threshold: float,
    starts: np.ndarray,
    events: Sequence[ControlledEvent],
    cfg: Config,
) -> Dict[str, float]:
    """
    Operating-point metrics use calibrated score + normal Validation-B threshold.
    ROC/PR AUC use raw anomaly evidence to avoid ECDF saturation/ties.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    calibrated_score = np.asarray(calibrated_score, dtype=float)
    raw_score = np.asarray(raw_score, dtype=float)
    starts = np.asarray(starts, dtype=np.int64)

    if not (
        len(y_true)
        == len(calibrated_score)
        == len(raw_score)
        == len(starts)
    ):
        raise ValueError("Metric arrays have inconsistent lengths.")

    pred = (
        calibrated_score > float(threshold)
    ).astype(np.int64)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        pred,
        average="binary",
        zero_division=0,
    )

    negatives = y_true == 0
    positives = y_true == 1

    far = (
        float(np.mean(pred[negatives]))
        if np.any(negatives)
        else float("nan")
    )
    mdr = (
        float(1.0 - np.mean(pred[positives]))
        if np.any(positives)
        else float("nan")
    )

    if len(np.unique(y_true)) == 2:
        roc = float(
            roc_auc_score(
                y_true,
                raw_score,
            )
        )
        pr = float(
            average_precision_score(
                y_true,
                raw_score,
            )
        )
    else:
        roc = float("nan")
        pr = float("nan")

    pred_episodes = strict_binary_episodes(
        starts,
        pred,
    )

    gt_ranges = []
    for ev in events:
        rng = strict_event_positive_window_range(
            starts,
            ev,
            cfg,
        )
        if rng is None:
            raise AssertionError(
                "A controlled event has zero labeled response windows."
            )
        gt_ranges.append(rng)

    matched_gt = set()
    matches: List[Tuple[int, int]] = []

    # Strict chronological one-to-one matching.
    for pred_idx, (pa, pb) in enumerate(pred_episodes):
        candidates = []
        for gt_idx, (ga, gb) in enumerate(gt_ranges):
            if gt_idx in matched_gt:
                continue
            if not (pb < ga or pa > gb):
                overlap = (
                    min(pb, gb)
                    - max(pa, ga)
                    + 1
                )
                candidates.append((gt_idx, overlap))

        if candidates:
            # Largest temporal overlap; chronological index breaks ties.
            candidates.sort(key=lambda x: (-x[1], x[0]))
            gt_idx = int(candidates[0][0])
            matched_gt.add(gt_idx)
            matches.append((pred_idx, gt_idx))

    event_tp = int(len(matches))
    event_fp = int(len(pred_episodes) - event_tp)
    event_fn = int(len(events) - event_tp)

    event_precision = (
        event_tp / (event_tp + event_fp)
        if (event_tp + event_fp) > 0
        else 0.0
    )
    event_recall = (
        event_tp / (event_tp + event_fn)
        if (event_tp + event_fn) > 0
        else 0.0
    )
    event_f1 = (
        2.0 * event_precision * event_recall
        / (event_precision + event_recall)
        if (event_precision + event_recall) > 0
        else 0.0
    )

    delays = []
    for pred_idx, gt_idx in matches:
        pa, pb = pred_episodes[pred_idx]
        ga, gb = gt_ranges[gt_idx]
        ev = events[gt_idx]

        first_alarm_window = max(pa, ga)
        if first_alarm_window > min(pb, gb):
            continue

        score_time = (
            first_alarm_window
            + cfg.response_horizon
            - 1
        )
        delays.append(
            float(
                score_time
                - int(ev.start)
            )
        )

    mean_delay = (
        float(np.mean(delays))
        if delays
        else float("nan")
    )
    median_delay = (
        float(np.median(delays))
        if delays
        else float("nan")
    )

    evaluation_minutes = float(
        (int(starts[-1]) + cfg.response_horizon)
        - int(starts[0])
    )
    evaluation_days = max(
        evaluation_minutes / 1440.0,
        1e-12,
    )

    return {
        "WindowPrecision": float(p),
        "WindowRecall": float(r),
        "WindowF1": float(f1),
        "WindowFAR": far,
        "WindowMDR": mdr,
        "PRAUC": pr,
        "ROCAUC": roc,
        "EventPrecision": float(event_precision),
        "EventRecall": float(event_recall),
        "EventF1": float(event_f1),
        "DetectedEvents": int(event_tp),
        "MissedEvents": int(event_fn),
        "FalseAlarmEvents": int(event_fp),
        "FalseAlarmEventsPerDay": float(
            event_fp / evaluation_days
        ),
        "MeanDetectionDelay_min": mean_delay,
        "MedianDetectionDelay_min": median_delay,
        "NumEvents": int(len(events)),
        "PositiveWindows": int(positives.sum()),
        "NegativeWindows": int(negatives.sum()),
        "AnomalyPrevalence": float(np.mean(y_true)),
        "Threshold": float(threshold),
    }


# -----------------------------------------------------------------------------
# 25.9 Protocol verification
# -----------------------------------------------------------------------------

def strict_build_cfg_from_protocol(
    lock: Dict[str, Any],
    audit: Dict[str, Any],
    seed: int,
    outdir: Path,
    t_csv: Path,
    v_csv: Path,
    cpu: bool,
) -> Config:
    c = audit["config"]

    cfg = Config(
        t_csv=str(t_csv),
        v_csv=str(v_csv),
        outdir=str(outdir),
        train_ratio=float(c["train_ratio"]),
        val_ratio=float(c["val_ratio"]),
        thermal_context=int(c["thermal_context"]),
        driver_context=int(c["driver_context"]),
        response_horizon=int(c["response_horizon"]),
        lag_max=int(c["lag_max"]),
        lag_step=int(c["lag_step"]),
        driver_mode="raw",
        energy_window=30,
        matcher_mode="explicit",
        match_dim=48,
        kernel_mode="soft",
        fixed_lag_value=0,
        driver_hidden=48,
        thermal_hidden=48,
        latent_dim=64,
        dropout=0.10,
        epochs=80,
        patience=15,
        batch_size=128,
        lr=1e-3,
        weight_decay=1e-5,
        num_workers=0,
        seed=int(seed),
        beta=0.35,
        evidence_temperature=1.00,
        shape_weight=0.20,
        lambda_mix=1.00,
        lambda_energy=0.25,
        lambda_kernel_match=0.50,
        lambda_residual=0.01,
        lambda_curvature=0.02,
        freeze_thermal_baseline=True,
        temp_gross_min=None,
        temp_gross_max=None,
        evidence_ridge_alpha=10.0,
        direct_evidence_temperature=0.75,
        evidence_shape_weight=0.10,
        anomaly_threshold_quantile=float(
            c["anomaly_threshold_quantile"]
        ),
        bootstrap_reps=500,
        bootstrap_block_windows=240,
        controlled_event_len=int(c["controlled_event_len"]),
        controlled_events_per_scenario=int(
            lock["event_count_per_family"]
        ),
        controlled_candidate_step=int(c["controlled_candidate_step"]),
        controlled_min_gap=int(c["controlled_min_gap"]),
        attenuation_levels=tuple(
            float(x)
            for x in lock["severity_protocol"]["response_attenuation"]
        ),
        lag_drift_levels=tuple(
            int(round(float(x)))
            for x in lock["severity_protocol"]["lag_drift"]
        ),
        driver_gain_levels=tuple(
            float(x)
            for x in lock["severity_protocol"]["driver_without_thermal_response"]
        ),
        thermal_pulse_levels=tuple(
            float(x)
            for x in lock["severity_protocol"]["unexplained_thermal_response"]
        ),
        controlled_min_overlap_fraction=float(
            c["controlled_min_overlap_fraction"]
        ),
        cpu=bool(cpu),
    )

    # Architecture/loss settings must remain exactly those in the frozen method.
    frozen = {
        "thermal_context": 60,
        "driver_context": 30,
        "response_horizon": 10,
        "lag_max": 60,
        "lag_step": 2,
        "driver_mode": "raw",
        "matcher_mode": "explicit",
        "match_dim": 48,
        "kernel_mode": "soft",
        "driver_hidden": 48,
        "thermal_hidden": 48,
        "latent_dim": 64,
        "dropout": 0.10,
        "beta": 0.35,
        "evidence_temperature": 1.00,
        "shape_weight": 0.20,
        "lambda_mix": 1.00,
        "lambda_energy": 0.25,
        "lambda_kernel_match": 0.50,
        "lambda_residual": 0.01,
        "lambda_curvature": 0.02,
        "freeze_thermal_baseline": True,
        "evidence_ridge_alpha": 10.0,
        "direct_evidence_temperature": 0.75,
        "evidence_shape_weight": 0.10,
    }

    for key, expected in frozen.items():
        actual = getattr(cfg, key)
        if isinstance(expected, float):
            ok = abs(float(actual) - expected) < 1e-12
        else:
            ok = actual == expected
        if not ok:
            raise AssertionError(
                "Frozen method parameter changed: %s=%r expected=%r"
                % (key, actual, expected)
            )

    return cfg


def strict_verify_protocol(
    project_root: Path,
    t_csv: Path,
    v_csv: Path,
    lock_path: Path,
    manifest_path: Path,
    audit_path: Path,
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
]:
    lock = strict_json_load(lock_path)
    manifest = strict_json_load(manifest_path)
    audit = strict_json_load(audit_path)

    if lock.get("protocol_version") != STRICT_PROTOCOL_VERSION:
        raise AssertionError("Unexpected protocol version in PROTOCOL_LOCK.")
    if not bool(lock.get("locked")):
        raise AssertionError("PROTOCOL_LOCK is not marked locked.")
    if audit.get("status") != "PASS":
        raise AssertionError("00 protocol audit status is not PASS.")

    t_hash = strict_sha256_file(t_csv)
    v_hash = strict_sha256_file(v_csv)
    m_hash = strict_sha256_file(manifest_path)

    if t_hash != lock["temperature_csv_sha256"]:
        raise AssertionError(
            "730T.csv SHA256 differs from locked protocol."
        )
    if v_hash != lock["electrical_csv_sha256"]:
        raise AssertionError(
            "730V.csv SHA256 differs from locked protocol."
        )
    if m_hash != lock["controlled_event_manifest_sha256"]:
        raise AssertionError(
            "CONTROLLED_EVENT_MANIFEST.json SHA256 differs from locked protocol."
        )

    if m_hash != audit["controlled_benchmark"]["manifest_sha256"]:
        raise AssertionError(
            "Manifest hash differs between LOCK and AUDIT."
        )

    if int(lock["merged_rows"]) != int(audit["merged_data"]["rows"]):
        raise AssertionError("Merged-row count differs between LOCK and AUDIT.")

    if int(lock["history_guard_samples"]) != 90:
        raise AssertionError("Frozen history guard must be 90 samples.")
    if int(lock["response_horizon_samples"]) != 10:
        raise AssertionError("Frozen response horizon must be 10.")
    if int(lock["event_count_per_family"]) != 19:
        raise AssertionError("Frozen event count must be 19.")
    if int(lock["event_length_samples"]) != 30:
        raise AssertionError("Frozen event length must be 30.")

    if lock["threshold_rule"]["uses_anomaly_labels"] is not False:
        raise AssertionError(
            "Threshold rule must not use anomaly labels."
        )
    if abs(
        float(lock["threshold_rule"]["quantile"]) - 0.99
    ) > 1e-12:
        raise AssertionError("Frozen threshold quantile must be Q0.99.")

    if lock["zero_rule"]["raw_zero_rows_removed"] is not False:
        raise AssertionError(
            "Zero-valued electrical rows must stay in raw data."
        )
    if (
        lock["zero_rule"]["event_dependency_blocks_with_zero_are_ineligible"]
        is not True
    ):
        raise AssertionError(
            "Controlled event blocks containing exact-zero electrical rows "
            "must be ineligible."
        )

    # Verify manifest itself carries the frozen semantics.
    if int(manifest["target_events_per_anomaly_family"]) != 19:
        raise AssertionError("Manifest event count differs from lock.")
    if int(manifest["event_length_min"]) != 30:
        raise AssertionError("Manifest event length differs from lock.")
    if manifest["same_event_positions_for_all_severity_levels"] is not True:
        raise AssertionError("Severity levels must share event locations.")
    if manifest["event_selection"]["model_score_independent"] is not True:
        raise AssertionError("Event selection must be model-score independent.")
    if manifest["event_selection"]["anomaly_label_independent"] is not True:
        raise AssertionError("Event selection must be anomaly-label independent.")
    if manifest["event_selection"]["eligibility_threshold_source"] != "TRAIN only":
        raise AssertionError("Event eligibility thresholds must be TRAIN only.")

    fingerprint = {
        "protocol_version": STRICT_PROTOCOL_VERSION,
        "temperature_sha256": t_hash,
        "electrical_sha256": v_hash,
        "manifest_sha256": m_hash,
        "protocol_lock_sha256": strict_sha256_file(lock_path),
        "protocol_audit_sha256": strict_sha256_file(audit_path),
    }
    return lock, manifest, audit, fingerprint


def strict_verify_manifest_against_raw(
    df: pd.DataFrame,
    manifest: Dict[str, Any],
    val_end: int,
) -> Dict[str, Any]:
    driver = df[RAW_DRIVER_COLS].to_numpy(float)
    zero_any = np.any(driver == 0.0, axis=1)

    checks = []
    for anomaly_type, family in manifest["anomaly_families"].items():
        records = family["events"]
        if len(records) != 19:
            raise AssertionError(
                "%s does not contain 19 locked events." % anomaly_type
            )

        for r in records:
            a = int(r["dependency_start_index"])
            b = int(r["dependency_end_index_exclusive"])
            s = int(r["response_start_index"])
            e = int(r["response_end_index_exclusive"])

            if a < val_end:
                raise AssertionError(
                    "%s event dependency leaves Test." % anomaly_type
                )
            if e - s != 30:
                raise AssertionError(
                    "%s event length is not 30." % anomaly_type
                )
            if np.any(zero_any[a:b]):
                raise AssertionError(
                    "%s event dependency contains an exact-zero electrical row."
                    % anomaly_type
                )
            checks.append(True)

    return {
        "events_checked": int(len(checks)),
        "all_dependency_blocks_test_only": True,
        "all_dependency_blocks_zero_free": True,
        "zero_rows_removed_from_raw_data": False,
        "pass": True,
    }


# -----------------------------------------------------------------------------
# 25.10 One seed
# -----------------------------------------------------------------------------

def strict_internal_epoch_selection(
    df: pd.DataFrame,
    cfg: Config,
    device: torch.device,
    seed_dir: Path,
    train_end: int,
    train_cut: int,
) -> Dict[str, Any]:
    """
    Model/epoch selection uses ONLY the outer 55% Train block.

    Train-fit:
        [0, train_cut)
    Train-select:
        [train_cut, train_end)

    Both sides use strict raw-dependency guards and the internal scaler is fitted
    on Train-fit only.
    """
    selection_dir = seed_dir / "selection"
    selection_dir.mkdir(parents=True, exist_ok=True)

    selection_json = selection_dir / "INTERNAL_SELECTION.json"
    if selection_json.exists():
        saved = strict_json_load(selection_json)
        return saved

    seed_everything(cfg.seed)

    p = strict_prepare_data(
        df=df,
        cfg=cfg,
        scaler_fit_end=train_cut,
        logical_train_end=train_cut,
        logical_val_end=train_end,
    )

    fit_starts = strict_region_starts(
        p, cfg, 0, train_cut
    )
    select_starts = strict_region_starts(
        p, cfg, train_cut, train_end
    )

    strict_assert_region_dependencies(
        fit_starts, 0, train_cut, cfg, "Train-fit"
    )
    strict_assert_region_dependencies(
        select_starts, train_cut, train_end, cfg, "Train-select"
    )
    strict_assert_disjoint_dependencies(
        fit_starts,
        select_starts,
        cfg,
        "Train-fit",
        "Train-select",
    )

    fit_loader = make_loader(
        p,
        fit_starts,
        cfg,
        shuffle=False,
    )
    select_loader = make_loader(
        p,
        select_starts,
        cfg,
        shuffle=False,
    )

    # A. Thermal baseline epoch selection.
    temp = TemperatureOnlyNet(cfg).to(device)
    temp_hist = train_temp_only(
        temp,
        fit_loader,
        select_loader,
        device,
        cfg,
        selection_dir,
    )
    temp_ckpt = selection_dir / "temp_only_best_model.pt"
    temp_saved = torch.load(temp_ckpt, map_location=device)
    temp_epoch = int(temp_saved["epoch"])

    # Reload exact selected thermal baseline.
    temp = load_temperature_model(
        cfg,
        temp_ckpt,
        device,
    )

    fit_temp = infer_temp_only(
        temp,
        fit_loader,
        device,
    )
    select_temp = infer_temp_only(
        temp,
        select_loader,
        device,
    )

    # B. TRAIN-FIT-only evidence model and purged cross-fitted q.
    evidence_bank = fit_lag_evidence_bank(
        prepared=p,
        cfg=cfg,
        train_starts=fit_starts,
        train_temp_result=fit_temp,
    )
    fit_ev = crossfit_train_direct_q(
        prepared=p,
        cfg=cfg,
        train_starts=fit_starts,
        train_temp_result=fit_temp,
        n_folds=5,
    )
    select_ev = evidence_bank.evaluate(
        prepared=p,
        starts=select_starts,
        baseline_scaled=select_temp["pred"],
        target_scaled=select_temp["target"],
        cfg=cfg,
    )

    fit_q_lookup = build_q_lookup(
        len(p.raw),
        fit_starts,
        fit_ev["q_direct"],
    )
    select_q_lookup = build_q_lookup(
        len(p.raw),
        select_starts,
        select_ev["q_direct"],
    )

    # C. DRC epoch selection, frozen thermal baseline.
    drc = DRCNet(cfg).to(device)
    drc.load_temperature_baseline(
        temp,
        freeze=True,
    )

    drc_hist = train_drc(
        drc,
        fit_loader,
        select_loader,
        device,
        cfg,
        selection_dir,
        train_q_lookup=fit_q_lookup,
        val_q_lookup=select_q_lookup,
    )

    drc_ckpt = selection_dir / "drc_best_model.pt"
    drc_saved = torch.load(drc_ckpt, map_location=device)
    drc_epoch = int(drc_saved["epoch"])

    out = {
        "seed": int(cfg.seed),
        "train_fit_raw_region": [0, int(train_cut)],
        "train_select_raw_region": [int(train_cut), int(train_end)],
        "train_fit_window_count": int(len(fit_starts)),
        "train_select_window_count": int(len(select_starts)),
        "internal_scaler_fit_end_exclusive": int(train_cut),
        "thermal_selected_epoch": int(temp_epoch),
        "drc_selected_epoch": int(drc_epoch),
        "thermal_best_selection_loss": float(temp_saved["best_val"]),
        "drc_best_selection_loss": float(drc_saved["best_val"]),
        "reference_lag_train_fit_min": int(
            evidence_bank.reference_lag
        ),
        "q_crossfit_purge_radius_samples": int(
            fit_ev["purge_radius"][0]
        ),
        "uses_outer_validation_15pct": False,
        "uses_test": False,
        "pass": True,
    }

    strict_json_dump(out, selection_json)

    # Histories are already saved by frozen training functions.
    temp_hist.to_csv(
        selection_dir / "thermal_selection_history_copy.csv",
        index=False,
        encoding="utf-8-sig",
    )
    drc_hist.to_csv(
        selection_dir / "drc_selection_history_copy.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return out


def strict_train_final_full_train(
    df: pd.DataFrame,
    cfg: Config,
    device: torch.device,
    seed_dir: Path,
    train_end: int,
    val_end: int,
    selected: Dict[str, Any],
    protocol_fingerprint: Dict[str, Any],
) -> Tuple[
    PreparedData,
    TemperatureOnlyNet,
    DRCNet,
    Dict[str, Any],
]:
    """
    After Train-only epoch selection, refit FROM SCRATCH on the complete 55%
    Train block for exactly the selected epoch counts. No 15% validation sample
    is used here.
    """
    training_complete = seed_dir / "TRAINING_COMPLETE.json"
    temp_ckpt = seed_dir / "thermal_baseline_final.pt"
    drc_ckpt = seed_dir / "drc_full_final.pt"
    state_npz = seed_dir / "model_state_backup.npz"

    final_p = strict_prepare_data(
        df=df,
        cfg=cfg,
        scaler_fit_end=train_end,
        logical_train_end=train_end,
        logical_val_end=val_end,
    )
    full_train_starts = strict_region_starts(
        final_p,
        cfg,
        0,
        train_end,
    )
    strict_assert_region_dependencies(
        full_train_starts,
        0,
        train_end,
        cfg,
        "Final full Train",
    )
    full_train_loader = make_loader(
        final_p,
        full_train_starts,
        cfg,
        shuffle=False,
    )

    if (
        training_complete.exists()
        and temp_ckpt.exists()
        and drc_ckpt.exists()
        and state_npz.exists()
    ):
        tc = strict_json_load(training_complete)
        if tc.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError(
                "Existing TRAINING_COMPLETE belongs to a different protocol."
            )
        temp = load_temperature_model(
            cfg,
            temp_ckpt,
            device,
        )
        drc = load_drc_model(
            cfg,
            drc_ckpt,
            device,
        )
        return final_p, temp, drc, tc

    seed_everything(cfg.seed)

    # A. Final thermal baseline.
    temp = TemperatureOnlyNet(cfg).to(device)
    t0 = time.time()
    temp_hist = strict_train_temp_fixed_epochs(
        model=temp,
        train_loader=full_train_loader,
        device=device,
        cfg=cfg,
        epochs=int(selected["thermal_selected_epoch"]),
    )
    temp_training_seconds = float(time.time() - t0)

    torch.save(
        strict_checkpoint_payload(
            temp,
            cfg,
            cfg.seed,
            int(selected["thermal_selected_epoch"]),
            protocol_fingerprint,
            role="final_full_train_thermal_baseline",
        ),
        temp_ckpt,
    )

    # B. Final full-Train auxiliary q construction.
    train_temp = infer_temp_only(
        temp,
        full_train_loader,
        device,
    )

    evidence_bank = fit_lag_evidence_bank(
        prepared=final_p,
        cfg=cfg,
        train_starts=full_train_starts,
        train_temp_result=train_temp,
    )
    train_ev = crossfit_train_direct_q(
        prepared=final_p,
        cfg=cfg,
        train_starts=full_train_starts,
        train_temp_result=train_temp,
        n_folds=5,
    )
    train_q_lookup = build_q_lookup(
        len(final_p.raw),
        full_train_starts,
        train_ev["q_direct"],
    )

    # C. Final DRC, initialized from and freezing the final thermal baseline.
    drc = DRCNet(cfg).to(device)
    drc.load_temperature_baseline(
        temp,
        freeze=True,
    )

    t0 = time.time()
    drc_hist = strict_train_drc_fixed_epochs(
        model=drc,
        train_loader=full_train_loader,
        device=device,
        cfg=cfg,
        epochs=int(selected["drc_selected_epoch"]),
        train_q_lookup=train_q_lookup,
    )
    drc_training_seconds = float(time.time() - t0)

    torch.save(
        strict_checkpoint_payload(
            drc,
            cfg,
            cfg.seed,
            int(selected["drc_selected_epoch"]),
            protocol_fingerprint,
            role="final_full_train_drc",
        ),
        drc_ckpt,
    )

    temp_hist.to_csv(
        seed_dir / "thermal_final_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    drc_hist.to_csv(
        seed_dir / "drc_final_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    strict_save_state_dict_npz(
        state_npz,
        {
            "thermal_baseline": temp,
            "drc": drc,
        },
        {
            "seed": int(cfg.seed),
            "protocol_fingerprint": protocol_fingerprint,
            "thermal_selected_epoch": int(
                selected["thermal_selected_epoch"]
            ),
            "drc_selected_epoch": int(
                selected["drc_selected_epoch"]
            ),
        },
    )

    reload_check = strict_reload_checkpoint_verify(
        original_temp=temp,
        original_drc=drc,
        temp_ckpt=temp_ckpt,
        drc_ckpt=drc_ckpt,
        cfg=cfg,
        loader=full_train_loader,
        device=device,
    )

    architecture_check = architecture_integrity_check(
        drc,
        temp,
        full_train_loader,
        device,
        cfg,
    )
    if not architecture_check["all_core_connections_pass"]:
        raise RuntimeError(
            "Architecture-integrity check failed after final training."
        )

    training_record = {
        "seed": int(cfg.seed),
        "protocol_fingerprint": protocol_fingerprint,
        "full_train_raw_region": [0, int(train_end)],
        "full_train_window_count": int(len(full_train_starts)),
        "scaler_fit_source": "full 55% Train only",
        "thermal_selected_epoch": int(
            selected["thermal_selected_epoch"]
        ),
        "drc_selected_epoch": int(
            selected["drc_selected_epoch"]
        ),
        "thermal_training_seconds": temp_training_seconds,
        "drc_training_seconds": drc_training_seconds,
        "reference_lag_full_train_min": int(
            evidence_bank.reference_lag
        ),
        "q_crossfit_purge_radius_samples": int(
            train_ev["purge_radius"][0]
        ),
        "architecture_integrity": architecture_check,
        "checkpoint_reload_verification": reload_check,
        "canonical_checkpoints": {
            "thermal_pt": str(temp_ckpt.name),
            "drc_pt": str(drc_ckpt.name),
            "portable_model_state_npz": str(state_npz.name),
        },
        "uses_outer_validation_15pct_for_model_training": False,
        "uses_test_for_model_training": False,
        "pass": True,
    }
    strict_json_dump(
        training_record,
        training_complete,
    )

    # Training-side auxiliary arrays are cached now so they survive even if
    # later evaluation is interrupted.
    np.savez_compressed(
        str(seed_dir / "training_auxiliary_cache.npz"),
        train_starts=full_train_starts.astype(np.int64),
        train_q_direct=train_ev["q_direct"].astype(np.float32),
        train_q_min_error=train_ev["min_error"].astype(np.float32),
        reference_lag_min=np.asarray(
            [int(evidence_bank.reference_lag)],
            dtype=np.int64,
        ),
        purge_radius_samples=train_ev["purge_radius"].astype(np.int64),
    )

    return final_p, temp, drc, training_record


def strict_clean_and_controlled_evaluation(
    df: pd.DataFrame,
    cfg: Config,
    prepared: PreparedData,
    temp: TemperatureOnlyNet,
    drc: DRCNet,
    device: torch.device,
    seed_dir: Path,
    manifest: Dict[str, Any],
    audit: Dict[str, Any],
    protocol_fingerprint: Dict[str, Any],
) -> Dict[str, Any]:
    train_end = int(audit["outer_split"]["train_end_exclusive"])
    val_end = int(audit["outer_split"]["validation_end_exclusive"])
    val_mid = int(
        audit["future_training_code_contract"]
        ["validation_score_calibration"]
        ["threshold_region"][0]
    )
    n = len(df)

    val_a_starts = strict_region_starts(
        prepared,
        cfg,
        train_end,
        val_mid,
    )
    val_b_starts = strict_region_starts(
        prepared,
        cfg,
        val_mid,
        val_end,
    )
    test_starts = strict_region_starts(
        prepared,
        cfg,
        val_end,
        n,
    )

    strict_assert_region_dependencies(
        val_a_starts,
        train_end,
        val_mid,
        cfg,
        "Validation-A",
    )
    strict_assert_region_dependencies(
        val_b_starts,
        val_mid,
        val_end,
        cfg,
        "Validation-B",
    )
    strict_assert_region_dependencies(
        test_starts,
        val_end,
        n,
        cfg,
        "Test",
    )
    strict_assert_disjoint_dependencies(
        val_a_starts,
        val_b_starts,
        cfg,
        "Validation-A",
        "Validation-B",
    )

    expected_counts = audit["strict_window_counts"]
    if int(len(val_a_starts)) != int(
        expected_counts["validation_reference"]
    ):
        raise AssertionError("Validation-A window count differs from audit.")
    if int(len(val_b_starts)) != int(
        expected_counts["validation_threshold"]
    ):
        raise AssertionError("Validation-B window count differs from audit.")
    if int(len(test_starts)) != int(
        expected_counts["test"]
    ):
        raise AssertionError("Test window count differs from audit.")

    val_a_loader = make_loader(
        prepared,
        val_a_starts,
        cfg,
        shuffle=False,
    )
    val_b_loader = make_loader(
        prepared,
        val_b_starts,
        cfg,
        shuffle=False,
    )
    test_loader = make_loader(
        prepared,
        test_starts,
        cfg,
        shuffle=False,
    )

    # Explicit causal prediction: target=None inside DRC forward.
    val_a_drc = strict_infer_drc_causal(
        drc,
        val_a_loader,
        device,
    )
    val_b_drc = strict_infer_drc_causal(
        drc,
        val_b_loader,
        device,
    )
    test_drc = strict_infer_drc_causal(
        drc,
        test_loader,
        device,
    )

    val_a_temp = infer_temp_only(
        temp,
        val_a_loader,
        device,
    )
    val_b_temp = infer_temp_only(
        temp,
        val_b_loader,
        device,
    )
    test_temp = infer_temp_only(
        temp,
        test_loader,
        device,
    )

    drc_cal = strict_fit_score_calibration(
        val_a_drc,
        val_b_drc,
        prepared,
        cfg,
    )
    temp_cal = strict_fit_score_calibration(
        val_a_temp,
        val_b_temp,
        prepared,
        cfg,
    )

    clean_test_drc_raw = response_rmse_raw(
        test_drc["target"],
        test_drc["pred"],
        prepared,
    )
    clean_test_drc_score = drc_cal.calibrator.transform(
        clean_test_drc_raw
    )
    clean_test_temp_raw = response_rmse_raw(
        test_temp["target"],
        test_temp["pred"],
        prepared,
    )
    clean_test_temp_score = temp_cal.calibrator.transform(
        clean_test_temp_raw
    )

    clean_response = {
        "DRC_full": regression_metrics(
            test_drc["target"],
            test_drc["pred"],
            prepared.dt_stats,
        ),
        "Temperature_only": regression_metrics(
            test_temp["target"],
            test_temp["pred"],
            prepared.dt_stats,
        ),
    }

    lag_grid = lag_values(cfg).astype(np.float32)
    p_clean = test_drc["p"].astype(np.float32)
    expected_lag = np.sum(
        p_clean * lag_grid[None, :],
        axis=1,
    )
    entropy = -np.sum(
        p_clean * np.log(np.maximum(p_clean, 1e-12)),
        axis=1,
    ) / math.log(len(lag_grid))

    controlled_rows: List[Dict[str, Any]] = []
    cache_arrays: Dict[str, np.ndarray] = {
        "val_A_starts": val_a_starts.astype(np.int64),
        "val_B_starts": val_b_starts.astype(np.int64),
        "test_starts": test_starts.astype(np.int64),
        "val_A_drc_raw_error":
            drc_cal.reference_raw_error.astype(np.float32),
        "val_B_drc_raw_error":
            drc_cal.threshold_raw_error.astype(np.float32),
        "val_B_drc_calibrated_score":
            drc_cal.threshold_scores.astype(np.float32),
        "val_A_temp_raw_error":
            temp_cal.reference_raw_error.astype(np.float32),
        "val_B_temp_raw_error":
            temp_cal.threshold_raw_error.astype(np.float32),
        "val_B_temp_calibrated_score":
            temp_cal.threshold_scores.astype(np.float32),
        "clean_test_target_scaled":
            test_drc["target"].astype(np.float32),
        "clean_test_drc_pred_scaled":
            test_drc["pred"].astype(np.float32),
        "clean_test_thermal_baseline_scaled":
            test_drc["baseline"].astype(np.float32),
        "clean_test_weighted_electrical_correction_scaled":
            test_drc["weighted_correction"].astype(np.float32),
        "clean_test_temp_pred_scaled":
            test_temp["pred"].astype(np.float32),
        "clean_test_drc_raw_error":
            clean_test_drc_raw.astype(np.float32),
        "clean_test_drc_calibrated_score":
            clean_test_drc_score.astype(np.float32),
        "clean_test_temp_raw_error":
            clean_test_temp_raw.astype(np.float32),
        "clean_test_temp_calibrated_score":
            clean_test_temp_score.astype(np.float32),
        "clean_test_p_tau":
            p_clean.astype(np.float32),
        "clean_test_expected_lag_min":
            expected_lag.astype(np.float32),
        "clean_test_kernel_normalized_entropy":
            entropy.astype(np.float32),
        "lag_grid_min":
            lag_grid.astype(np.float32),
        "drc_threshold":
            np.asarray([drc_cal.threshold], dtype=np.float64),
        "temperature_only_threshold":
            np.asarray([temp_cal.threshold], dtype=np.float64),
    }

    # Seed 42 gets richer clean-test tensors for later figures/mechanism checks.
    if int(cfg.seed) == 42:
        cache_arrays[
            "seed42_clean_test_candidate_correction_scaled"
        ] = test_drc["candidate_correction"].astype(np.float32)
        cache_arrays[
            "seed42_clean_test_candidate_pred_scaled"
        ] = test_drc["candidate_pred"].astype(np.float32)
        cache_arrays[
            "seed42_clean_test_kernel_logits"
        ] = test_drc["kernel_logits"].astype(np.float32)

    # TRAIN-only fixed lag is used only where the frozen perturbation formula
    # needs a physical reference lag. It is not selected from Val/Test metrics.
    fixed_lag_selection = select_fixed_lag_from_train_raw(
        df,
        prepared,
        cfg,
    )
    reference_lag = int(
        fixed_lag_selection["selected_lag"]
    )

    audit_reference_lag = int(
        audit["fixed_lag_train_only"]["selected_lag_min"]
    )
    if reference_lag != audit_reference_lag:
        raise AssertionError(
            "TRAIN-only reference lag differs from protocol audit."
        )

    prot = severity_protocol(cfg)

    for anomaly_type in ANOMALY_TYPES:
        locked_severity = [
            float(x)
            for x in manifest[
                "anomaly_families"
            ][anomaly_type]["severity_values"]
        ]
        current_severity = [
            float(x)
            for x in prot[anomaly_type]
        ]
        if locked_severity != current_severity:
            raise AssertionError(
                "Severity protocol mismatch for %s." % anomaly_type
            )

        for level, severity in enumerate(
            current_severity,
            start=1,
        ):
            injected_df, events = strict_inject_from_manifest(
                df=df,
                cfg=cfg,
                manifest=manifest,
                anomaly_type=anomaly_type,
                severity_level=level,
                severity_value=severity,
                reference_lag=reference_lag,
            )

            injected_prepared = prepare_with_reference_scalers(
                injected_df,
                prepared,
                cfg,
            )
            injected_loader = make_loader(
                injected_prepared,
                test_starts,
                cfg,
                shuffle=False,
            )

            inj_drc = strict_infer_drc_causal(
                drc,
                injected_loader,
                device,
            )
            inj_temp = infer_temp_only(
                temp,
                injected_loader,
                device,
            )

            drc_raw = response_rmse_raw(
                inj_drc["target"],
                inj_drc["pred"],
                injected_prepared,
            )
            drc_score = drc_cal.calibrator.transform(
                drc_raw
            )

            temp_raw = response_rmse_raw(
                inj_temp["target"],
                inj_temp["pred"],
                injected_prepared,
            )
            temp_score = temp_cal.calibrator.transform(
                temp_raw
            )

            y = window_labels_from_events(
                starts=test_starts,
                events=events,
                horizon=cfg.response_horizon,
                min_overlap_fraction=(
                    cfg.controlled_min_overlap_fraction
                ),
            )

            drc_metrics = strict_controlled_metrics(
                y_true=y,
                calibrated_score=drc_score,
                raw_score=drc_raw,
                threshold=drc_cal.threshold,
                starts=test_starts,
                events=events,
                cfg=cfg,
            )
            temp_metrics = strict_controlled_metrics(
                y_true=y,
                calibrated_score=temp_score,
                raw_score=temp_raw,
                threshold=temp_cal.threshold,
                starts=test_starts,
                events=events,
                cfg=cfg,
            )

            for method, metrics in (
                ("DRC_full", drc_metrics),
                ("Temperature_only", temp_metrics),
            ):
                controlled_rows.append({
                    "seed": int(cfg.seed),
                    "method": method,
                    "anomaly_type": anomaly_type,
                    "severity_level": int(level),
                    "severity_value": float(severity),
                    **metrics,
                })

            prefix = (
                anomaly_type
                + "__L"
                + str(level)
            )
            cache_arrays[prefix + "__labels"] = y.astype(np.int8)
            cache_arrays[prefix + "__drc_raw_error"] = drc_raw.astype(
                np.float32
            )
            cache_arrays[prefix + "__drc_calibrated_score"] = drc_score.astype(
                np.float32
            )
            cache_arrays[prefix + "__temp_raw_error"] = temp_raw.astype(
                np.float32
            )
            cache_arrays[prefix + "__temp_calibrated_score"] = temp_score.astype(
                np.float32
            )

            if int(cfg.seed) == 42:
                # Rich case-study cache only for the predeclared figure seed.
                cache_arrays[
                    prefix + "__seed42_drc_pred_scaled"
                ] = inj_drc["pred"].astype(np.float32)
                cache_arrays[
                    prefix + "__seed42_target_scaled"
                ] = inj_drc["target"].astype(np.float32)
                cache_arrays[
                    prefix + "__seed42_p_tau"
                ] = inj_drc["p"].astype(np.float32)

    cache_path = seed_dir / (
        "seed_%d_cache.npz" % int(cfg.seed)
    )
    np.savez_compressed(
        str(cache_path),
        **cache_arrays
    )

    # Immediate cache verification.
    with np.load(str(cache_path), allow_pickle=False) as z:
        required_keys = [
            "test_starts",
            "clean_test_drc_raw_error",
            "clean_test_drc_calibrated_score",
            "clean_test_p_tau",
            "drc_threshold",
            "lag_drift__L3__labels",
            "unexplained_thermal_response__L3__labels",
        ]
        for k in required_keys:
            if k not in z.files:
                raise RuntimeError(
                    "Seed cache verification missing key: %s" % k
                )
        if len(z["test_starts"]) != len(test_starts):
            raise RuntimeError("Seed cache test length mismatch.")

    pd.DataFrame(controlled_rows).to_csv(
        seed_dir / "controlled_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    result = {
        "seed": int(cfg.seed),
        "protocol_fingerprint": protocol_fingerprint,
        "score_definition": {
            "operating_point_score":
                "Validation-A empirical-tail calibrated H-step response RMSE",
            "threshold":
                "Q0.99 of normal Validation-B calibrated score",
            "threshold_uses_anomaly_labels": False,
            "auc_score":
                "raw H-step response RMSE before ECDF calibration",
            "soft_lag_kernel_directly_used_as_anomaly_score": False,
            "auxiliary_q_used_at_test_time": False,
        },
        "split_window_counts": {
            "validation_A": int(len(val_a_starts)),
            "validation_B": int(len(val_b_starts)),
            "test": int(len(test_starts)),
        },
        "thresholds": {
            "DRC_full": float(drc_cal.threshold),
            "Temperature_only": float(temp_cal.threshold),
        },
        "clean_unlabeled_test": {
            "DRC_full_flag_rate": float(
                np.mean(
                    clean_test_drc_score
                    > drc_cal.threshold
                )
            ),
            "Temperature_only_flag_rate": float(
                np.mean(
                    clean_test_temp_score
                    > temp_cal.threshold
                )
            ),
            "claim": (
                "Descriptive only; original industrial Test has no verified "
                "anomaly labels."
            ),
        },
        "normal_response_modeling": clean_response,
        "lag_kernel_diagnostics": {
            "expected_lag_mean_min": float(np.mean(expected_lag)),
            "expected_lag_std_min": float(np.std(expected_lag)),
            "normalized_entropy_mean": float(np.mean(entropy)),
            "top1_probability_mean": float(np.mean(np.max(p_clean, axis=1))),
        },
        "controlled_rows": controlled_rows,
        "train_only_reference_lag": fixed_lag_selection,
        "cache_npz": str(cache_path.name),
        "pass": True,
    }
    return result


def strict_one_seed(
    df: pd.DataFrame,
    lock: Dict[str, Any],
    manifest: Dict[str, Any],
    audit: Dict[str, Any],
    protocol_fingerprint: Dict[str, Any],
    t_csv: Path,
    v_csv: Path,
    output_root: Path,
    seed: int,
    device: torch.device,
    cpu: bool,
    force_retrain: bool,
    force_reevaluate: bool,
) -> Dict[str, Any]:
    seed_dir = output_root / ("seed_%d" % int(seed))
    seed_dir.mkdir(parents=True, exist_ok=True)

    complete_path = seed_dir / "COMPLETE.json"
    report_path = seed_dir / ("seed_%d_report.json" % int(seed))

    if complete_path.exists() and report_path.exists() and not (
        force_retrain or force_reevaluate
    ):
        complete = strict_json_load(complete_path)
        if complete.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError(
                "Existing completed seed belongs to a different protocol."
            )
        print(
            "[RESUME] seed=%d already COMPLETE; skipping." % int(seed)
        )
        return strict_json_load(report_path)

    if force_retrain:
        # Preserve prior output rather than silently overwrite it.
        backup = seed_dir.with_name(
            seed_dir.name + "_backup_before_force_retrain"
        )
        if backup.exists():
            raise RuntimeError(
                "Backup path already exists: %s" % backup
            )
        shutil.copytree(str(seed_dir), str(backup))
        for p in seed_dir.iterdir():
            if p.is_dir():
                shutil.rmtree(str(p))
            else:
                p.unlink()

    cfg = strict_build_cfg_from_protocol(
        lock=lock,
        audit=audit,
        seed=seed,
        outdir=seed_dir,
        t_csv=t_csv,
        v_csv=v_csv,
        cpu=cpu,
    )

    train_end = int(lock["train_end_exclusive"])
    val_end = int(lock["validation_end_exclusive"])
    train_cut = int(
        audit["future_training_code_contract"]
        ["internal_model_selection"]
        ["selection_raw_region"][0]
    )

    running = {
        "seed": int(seed),
        "status": "RUNNING",
        "protocol_fingerprint": protocol_fingerprint,
        "started_unix_time": float(time.time()),
    }
    strict_json_dump(
        running,
        seed_dir / "RUNNING.json",
    )

    try:
        if force_reevaluate:
            # Do not retrain. Require finished model artifacts.
            selected_path = (
                seed_dir / "selection" / "INTERNAL_SELECTION.json"
            )
            training_complete = seed_dir / "TRAINING_COMPLETE.json"
            if not selected_path.exists() or not training_complete.exists():
                raise RuntimeError(
                    "--force-reevaluate requires existing completed training."
                )
            selected = strict_json_load(selected_path)

            cfg = strict_build_cfg_from_protocol(
                lock, audit, seed, seed_dir, t_csv, v_csv, cpu
            )
            prepared = strict_prepare_data(
                df=df,
                cfg=cfg,
                scaler_fit_end=train_end,
                logical_train_end=train_end,
                logical_val_end=val_end,
            )
            temp = load_temperature_model(
                cfg,
                seed_dir / "thermal_baseline_final.pt",
                device,
            )
            drc = load_drc_model(
                cfg,
                seed_dir / "drc_full_final.pt",
                device,
            )
            training_record = strict_json_load(training_complete)

        else:
            selected = strict_internal_epoch_selection(
                df=df,
                cfg=cfg,
                device=device,
                seed_dir=seed_dir,
                train_end=train_end,
                train_cut=train_cut,
            )

            prepared, temp, drc, training_record = (
                strict_train_final_full_train(
                    df=df,
                    cfg=cfg,
                    device=device,
                    seed_dir=seed_dir,
                    train_end=train_end,
                    val_end=val_end,
                    selected=selected,
                    protocol_fingerprint=protocol_fingerprint,
                )
            )

        evaluation = strict_clean_and_controlled_evaluation(
            df=df,
            cfg=cfg,
            prepared=prepared,
            temp=temp,
            drc=drc,
            device=device,
            seed_dir=seed_dir,
            manifest=manifest,
            audit=audit,
            protocol_fingerprint=protocol_fingerprint,
        )

        report = {
            "report_type": "DRC-Net 01 Full strict protocol seed report",
            "seed": int(seed),
            "status": "COMPLETE",
            "protocol_fingerprint": protocol_fingerprint,
            "frozen_method": architecture_spec(cfg),
            "internal_epoch_selection": selected,
            "final_training": training_record,
            "evaluation": evaluation,
            "model_persistence": {
                "thermal_checkpoint_pt":
                    "thermal_baseline_final.pt",
                "drc_checkpoint_pt":
                    "drc_full_final.pt",
                "portable_model_state_npz":
                    "model_state_backup.npz",
                "training_auxiliary_npz":
                    "training_auxiliary_cache.npz",
                "evaluation_cache_npz":
                    "seed_%d_cache.npz" % int(seed),
            },
            "runtime_environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "device": str(device),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": torch.version.cuda,
                "gpu_name": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else None
                ),
            },
            "code_sha256": strict_sha256_file(
                Path(__file__).resolve()
            ),
        }

        strict_json_dump(
            report,
            report_path,
        )

        complete = {
            "seed": int(seed),
            "status": "COMPLETE",
            "protocol_fingerprint": protocol_fingerprint,
            "report_file": report_path.name,
            "report_sha256": strict_sha256_file(report_path),
            "thermal_checkpoint_sha256": strict_sha256_file(
                seed_dir / "thermal_baseline_final.pt"
            ),
            "drc_checkpoint_sha256": strict_sha256_file(
                seed_dir / "drc_full_final.pt"
            ),
            "model_state_npz_sha256": strict_sha256_file(
                seed_dir / "model_state_backup.npz"
            ),
            "evaluation_cache_npz_sha256": strict_sha256_file(
                seed_dir / ("seed_%d_cache.npz" % int(seed))
            ),
        }
        strict_json_dump(
            complete,
            complete_path,
        )

        running_path = seed_dir / "RUNNING.json"
        if running_path.exists():
            running_path.unlink()

        return report

    except Exception as exc:
        failure = {
            "seed": int(seed),
            "status": "FAILED",
            "protocol_fingerprint": protocol_fingerprint,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        strict_json_dump(
            failure,
            seed_dir / "FAILED.json",
        )
        raise


# -----------------------------------------------------------------------------
# 25.11 Cross-seed summary
# -----------------------------------------------------------------------------

def strict_metric_mean_std(
    values: Sequence[float],
) -> Dict[str, Any]:
    x = np.asarray(
        [float(v) for v in values if v is not None and np.isfinite(float(v))],
        dtype=float,
    )
    if len(x) == 0:
        return {
            "mean": None,
            "std": None,
            "n": 0,
        }
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "n": int(len(x)),
    }


def strict_aggregate_seed_reports(
    reports: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    controlled_groups: Dict[
        Tuple[str, str, int],
        List[Dict[str, Any]]
    ] = {}

    for report in reports:
        for row in report["evaluation"]["controlled_rows"]:
            key = (
                str(row["method"]),
                str(row["anomaly_type"]),
                int(row["severity_level"]),
            )
            controlled_groups.setdefault(key, []).append(row)

    metric_names = (
        "WindowPrecision",
        "WindowRecall",
        "WindowF1",
        "WindowFAR",
        "WindowMDR",
        "PRAUC",
        "ROCAUC",
        "EventPrecision",
        "EventRecall",
        "EventF1",
        "FalseAlarmEventsPerDay",
        "MeanDetectionDelay_min",
        "MedianDetectionDelay_min",
        "AnomalyPrevalence",
    )

    controlled_summary = []
    for (method, anomaly_type, level), rows in sorted(
        controlled_groups.items()
    ):
        item = {
            "method": method,
            "anomaly_type": anomaly_type,
            "severity_level": int(level),
            "severity_value": float(rows[0]["severity_value"]),
            "n_seeds": int(len(rows)),
        }
        for m in metric_names:
            item[m] = strict_metric_mean_std(
                [r[m] for r in rows]
            )
        controlled_summary.append(item)

    clean_methods = ("DRC_full", "Temperature_only")
    clean_summary = {}
    for method in clean_methods:
        clean_summary[method] = {}
        for metric in (
            "MAE_dT_degC_per_min",
            "RMSE_dT_degC_per_min",
            "R2",
        ):
            clean_summary[method][metric] = strict_metric_mean_std([
                r["evaluation"]["normal_response_modeling"][method][metric]
                for r in reports
            ])

    return {
        "report_type": "DRC-Net 01 Full strict protocol aggregate",
        "protocol_version": STRICT_PROTOCOL_VERSION,
        "completed_seeds": [
            int(r["seed"]) for r in reports
        ],
        "n_completed_seeds": int(len(reports)),
        "normal_response_modeling": clean_summary,
        "controlled_mean_std": controlled_summary,
        "paper_main_metrics": [
            "WindowF1",
            "EventF1",
            "PRAUC",
            "ROCAUC",
            "WindowFAR",
            "MeanDetectionDelay_min",
        ],
        "paper_ablation_core_metrics": [
            "WindowF1",
            "EventF1",
            "PRAUC",
            "WindowFAR",
        ],
    }


# -----------------------------------------------------------------------------
# 25.12 Audit-only startup check
# -----------------------------------------------------------------------------

def strict_startup_audit(
    project_root: Path,
    t_csv: Path,
    v_csv: Path,
    lock: Dict[str, Any],
    manifest: Dict[str, Any],
    audit: Dict[str, Any],
    fingerprint: Dict[str, Any],
    cpu: bool,
) -> Dict[str, Any]:
    df = load_month(
        str(t_csv),
        str(v_csv),
    )

    if len(df) != int(lock["merged_rows"]):
        raise AssertionError("Merged data rows differ from PROTOCOL_LOCK.")

    cfg = strict_build_cfg_from_protocol(
        lock=lock,
        audit=audit,
        seed=42,
        outdir=Path(__file__).resolve().parent / "outputs" / "_audit",
        t_csv=t_csv,
        v_csv=v_csv,
        cpu=cpu,
    )

    train_end = int(lock["train_end_exclusive"])
    val_end = int(lock["validation_end_exclusive"])
    train_cut = int(
        audit["future_training_code_contract"]
        ["internal_model_selection"]
        ["selection_raw_region"][0]
    )
    val_mid = int(
        audit["future_training_code_contract"]
        ["validation_score_calibration"]
        ["threshold_region"][0]
    )

    # Internal prepared data proves scaler-fit boundary can be isolated.
    p_internal = strict_prepare_data(
        df,
        cfg,
        scaler_fit_end=train_cut,
        logical_train_end=train_cut,
        logical_val_end=train_end,
    )
    fit_starts = strict_region_starts(
        p_internal, cfg, 0, train_cut
    )
    select_starts = strict_region_starts(
        p_internal, cfg, train_cut, train_end
    )
    strict_assert_disjoint_dependencies(
        fit_starts,
        select_starts,
        cfg,
        "Train-fit",
        "Train-select",
    )

    # Final prepared data: scaler fit on full Train only.
    p_final = strict_prepare_data(
        df,
        cfg,
        scaler_fit_end=train_end,
        logical_train_end=train_end,
        logical_val_end=val_end,
    )
    final_train_starts = strict_region_starts(
        p_final, cfg, 0, train_end
    )
    val_a_starts = strict_region_starts(
        p_final, cfg, train_end, val_mid
    )
    val_b_starts = strict_region_starts(
        p_final, cfg, val_mid, val_end
    )
    test_starts = strict_region_starts(
        p_final, cfg, val_end, len(df)
    )

    strict_assert_disjoint_dependencies(
        val_a_starts,
        val_b_starts,
        cfg,
        "Validation-A",
        "Validation-B",
    )

    counts = {
        "train_fit": int(len(fit_starts)),
        "train_select": int(len(select_starts)),
        "final_train": int(len(final_train_starts)),
        "validation_reference": int(len(val_a_starts)),
        "validation_threshold": int(len(val_b_starts)),
        "test": int(len(test_starts)),
    }

    for k, v in counts.items():
        expected = int(audit["strict_window_counts"][k])
        if v != expected:
            raise AssertionError(
                "Window count mismatch %s: %d != %d"
                % (k, v, expected)
            )

    raw_manifest_check = strict_verify_manifest_against_raw(
        df,
        manifest,
        val_end,
    )

    # Recompute TRAIN-only reference lag and verify it equals the frozen audit.
    fixed = select_fixed_lag_from_train_raw(
        df,
        p_final,
        cfg,
    )
    if int(fixed["selected_lag"]) != int(
        audit["fixed_lag_train_only"]["selected_lag_min"]
    ):
        raise AssertionError("TRAIN-only fixed lag differs from audit.")

    # Instantiate untrained models and verify the diagram-level tensor topology.
    # No fitting occurs in --audit-only.
    device = torch.device(
        "cpu"
        if cpu or not torch.cuda.is_available()
        else "cuda"
    )
    temp = TemperatureOnlyNet(cfg).to(device)
    drc = DRCNet(cfg).to(device)
    drc.load_temperature_baseline(temp, freeze=True)

    loader = make_loader(
        p_final,
        final_train_starts[: max(16, cfg.batch_size)],
        cfg,
        shuffle=False,
    )
    arch = architecture_integrity_check(
        drc,
        temp,
        loader,
        device,
        cfg,
    )
    if not arch["all_core_connections_pass"]:
        raise RuntimeError("Frozen architecture topology audit failed.")

    return {
        "status": "PASS",
        "protocol_fingerprint": fingerprint,
        "window_counts": counts,
        "manifest_raw_check": raw_manifest_check,
        "train_only_fixed_lag": fixed,
        "architecture_integrity": arch,
        "leakage_contract": {
            "internal_scaler_source": "Train-fit only",
            "internal_epoch_selection_source": "Train-fit / Train-select only",
            "final_scaler_source": "full 55% Train only",
            "final_model_fit_source": "full 55% Train only",
            "auxiliary_q_source": "Train only with purged blocked cross-fitting",
            "validation_A_role": "normal reference distribution only",
            "validation_B_role": "normal Q0.99 threshold only",
            "validation_anomaly_labels_used": False,
            "test_used_for_model_or_threshold_selection": False,
            "test_target_passed_into_drc_forward_at_inference": False,
            "controlled_positions_source": "frozen manifest only",
            "controlled_positions_model_score_independent": True,
            "raw_zero_rows_removed": False,
        },
    }


# -----------------------------------------------------------------------------
# 25.13 CLI / runner
# -----------------------------------------------------------------------------

def strict_parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "01_full_drc: frozen DRC-Net method under strict leakage-audited "
            "Train/Validation/Test protocol."
        )
    )
    p.add_argument(
        "--project-root",
        default=None,
        help=(
            "730final root containing 730T.csv, 730V.csv and 00_xxx. "
            "Default: parent of this 01_full_drc folder."
        ),
    )
    p.add_argument(
        "--protocol-dir",
        default=None,
        help="Optional explicit directory containing the three 00 protocol JSONs.",
    )
    p.add_argument(
        "--outdir",
        default=None,
        help="Default: <project-root>/01_full_drc/outputs",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(STRICT_DEFAULT_SEEDS),
    )
    p.add_argument(
        "--audit-only",
        action="store_true",
        help="Run startup leakage/protocol/architecture checks without training.",
    )
    p.add_argument(
        "--force-retrain",
        action="store_true",
        help="Retrain selected seeds from scratch after backing up prior seed outputs.",
    )
    p.add_argument(
        "--force-reevaluate",
        action="store_true",
        help="Reuse completed model checkpoints and recompute evaluation/cache only.",
    )
    p.add_argument(
        "--cpu",
        action="store_true",
    )
    return p.parse_args()


def strict_run_01(args: argparse.Namespace) -> None:
    script_path = Path(__file__).resolve()

    if args.project_root:
        project_root = Path(
            args.project_root
        ).expanduser().resolve()
    else:
        project_root = strict_resolve_project_root(
            script_path
        )

    t_csv = project_root / "730T.csv"
    v_csv = project_root / "730V.csv"

    if not t_csv.exists() or not v_csv.exists():
        raise FileNotFoundError(
            "Expected 730T.csv and 730V.csv directly under project root:\n%s"
            % project_root
        )

    lock_path, manifest_path, audit_path = strict_find_protocol_files(
        project_root=project_root,
        explicit_protocol_dir=args.protocol_dir,
    )

    lock, manifest, audit, fingerprint = strict_verify_protocol(
        project_root=project_root,
        t_csv=t_csv,
        v_csv=v_csv,
        lock_path=lock_path,
        manifest_path=manifest_path,
        audit_path=audit_path,
    )

    output_root = (
        Path(args.outdir).expanduser().resolve()
        if args.outdir
        else script_path.parent / "outputs"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    startup = strict_startup_audit(
        project_root=project_root,
        t_csv=t_csv,
        v_csv=v_csv,
        lock=lock,
        manifest=manifest,
        audit=audit,
        fingerprint=fingerprint,
        cpu=bool(args.cpu),
    )
    strict_json_dump(
        startup,
        output_root / "01_STARTUP_PROTOCOL_AUDIT.json",
    )

    print("=" * 88)
    print("01 FULL DRC STARTUP AUDIT: PASS")
    print("=" * 88)
    print("Project root:", project_root)
    print("Protocol folder:", lock_path.parent)
    print("Manifest SHA256:", fingerprint["manifest_sha256"])
    print("Window counts:", startup["window_counts"])
    print(
        "Frozen TRAIN-only reference lag:",
        startup["train_only_fixed_lag"]["selected_lag"],
        "min",
    )
    print(
        "Target is NOT passed into DRC forward at validation/test inference."
    )

    if args.audit_only:
        print("Audit-only requested. No model training was started.")
        return

    if args.force_retrain and args.force_reevaluate:
        raise ValueError(
            "--force-retrain and --force-reevaluate cannot be used together."
        )

    seeds = [int(s) for s in args.seeds]
    if len(seeds) != 10:
        print(
            "[NOTE] Formal paper protocol uses 10 seeds. "
            "Current run has %d seed(s); suitable for smoke testing only "
            "unless this was intentional." % len(seeds)
        )

    device = torch.device(
        "cpu"
        if args.cpu or not torch.cuda.is_available()
        else "cuda"
    )
    print("Device:", device)

    df = load_month(
        str(t_csv),
        str(v_csv),
    )

    reports = []

    for seed in seeds:
        print("\n" + "#" * 88)
        print("01 FULL DRC | seed=%d" % int(seed))
        print("#" * 88)

        report = strict_one_seed(
            df=df,
            lock=lock,
            manifest=manifest,
            audit=audit,
            protocol_fingerprint=fingerprint,
            t_csv=t_csv,
            v_csv=v_csv,
            output_root=output_root,
            seed=int(seed),
            device=device,
            cpu=bool(args.cpu),
            force_retrain=bool(args.force_retrain),
            force_reevaluate=bool(args.force_reevaluate),
        )
        reports.append(report)

        # Persist partial aggregate after every successful seed.
        aggregate = strict_aggregate_seed_reports(reports)
        aggregate["protocol_fingerprint"] = fingerprint
        strict_json_dump(
            aggregate,
            output_root / "01_FULL_DRC_PARTIAL_SUMMARY.json",
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    aggregate = strict_aggregate_seed_reports(reports)
    aggregate["protocol_fingerprint"] = fingerprint
    aggregate["formal_10_seed_complete"] = bool(
        len(reports) == 10
        and sorted(int(r["seed"]) for r in reports)
        == sorted(int(x) for x in STRICT_DEFAULT_SEEDS)
    )

    final_summary = output_root / "01_FULL_DRC_10SEED_SUMMARY.json"
    strict_json_dump(
        aggregate,
        final_summary,
    )

    print("\n" + "=" * 88)
    print("01 FULL DRC FINISHED")
    print("=" * 88)
    print("Completed seeds:", aggregate["completed_seeds"])
    print("Final summary:", final_summary)


if __name__ == "__main__":
    strict_run_01(
        strict_parse_args()
    )
