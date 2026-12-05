#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_ablations.py

Strict DRC-Net ablation + replacement-variant experiments.

Design goals
------------
1) Reuse EXACTLY the frozen 00 protocol and 01 evaluation machinery.
2) Reuse the exact Temperature-only baselines trained in 01 for each seed.
3) Reuse the final full-Train auxiliary q cache from 01 wherever applicable.
4) Perform Train-fit / Train-select epoch selection separately for each newly
   trained variant, without using outer Validation or Test.
5) Keep the same 12 controlled scenarios, frozen event manifest, severity,
   Val-A reference, Val-B Q0.99 threshold and final metrics as 01/02.
6) Save PT + portable NPZ + JSON + CSV + evaluation NPZ + COMPLETE.json.
7) Full and Temperature-only are references imported from 01 and are NOT retrained.

Formal configs
--------------
References (not retrained):
  FULL  Full DRC-Net
  A1    Temperature-only

Ablations:
  A2    Synchronous tau=0
  A3    Uniform lag kernel
  A4    Static learned global lag kernel
  A5    w/o auxiliary lag supervision
  A6    w/o lag-conditioned correction

Replacement variants:
  V1    Fixed lag = 22 min (TRAIN-only frozen reference lag)
  V2    Simple-concat matcher
  V3    Dot-product attention matcher
  V4    Sparsemax lag kernel
  V5    TCN driver encoder
  V6    Linear correction head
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
import torch.nn as nn
import torch.nn.functional as F


FORMAL_SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
VARIANT_IDS = ("A2", "A3", "A4", "A5", "A6", "V1", "V2", "V3", "V4", "V5", "V6")
REFERENCE_IDS = ("FULL", "A1")
ALL_IDS = REFERENCE_IDS + VARIANT_IDS

VARIANT_REGISTRY = {
    "FULL": {
        "name": "DRC-Net (Full)",
        "group": "Reference",
        "retrain": False,
        "change": "None; imported from frozen 01 FULL ten-seed results.",
        "question": "Complete proposed method.",
    },
    "A1": {
        "name": "Temperature-only",
        "group": "Ablation",
        "retrain": False,
        "change": "Remove the entire electrical dynamic-correction branch.",
        "question": "Is electrical driver information necessary?",
    },
    "A2": {
        "name": "Synchronous tau=0",
        "group": "Ablation",
        "retrain": True,
        "change": "Keep only the synchronous electrical candidate at tau=0 for prediction.",
        "question": "Is explicit response-delay modeling necessary?",
    },
    "A3": {
        "name": "Uniform lag kernel",
        "group": "Ablation",
        "retrain": True,
        "change": "Set p_t(tau)=1/K for every sample.",
        "question": "Is selective lag weighting necessary?",
    },
    "A4": {
        "name": "Static learned kernel",
        "group": "Ablation",
        "retrain": True,
        "change": "Learn one global lag distribution shared by all time points.",
        "question": "Is state-conditioned dynamic lag necessary?",
    },
    "A5": {
        "name": "w/o auxiliary lag supervision",
        "group": "Ablation",
        "retrain": True,
        "change": "Remove the auxiliary q-based kernel-matching loss only.",
        "question": "Does TRAIN-only auxiliary lag evidence improve kernel learning?",
    },
    "A6": {
        "name": "w/o lag-conditioned correction",
        "group": "Ablation",
        "retrain": True,
        "change": "Aggregate electrical latent by p_t(tau) before a single correction head.",
        "question": "Must response correction remain lag-conditioned after alignment?",
    },
    "V1": {
        "name": "Fixed lag 22 min",
        "group": "Replacement variant",
        "retrain": True,
        "change": "Replace dynamic kernel by the frozen TRAIN-only 22-min reference lag.",
        "question": "Does dynamic lag improve over a conventional fixed delay?",
    },
    "V2": {
        "name": "Simple-concat matcher",
        "group": "Replacement variant",
        "retrain": True,
        "change": "Replace explicit pair features with [h_T,h_E,tau] + MLP.",
        "question": "Is the explicit relation matcher better than simple feature concatenation?",
    },
    "V3": {
        "name": "Dot-product attention matcher",
        "group": "Replacement variant",
        "retrain": True,
        "change": "Replace explicit relation matcher by scaled Q/K dot-product attention + lag bias.",
        "question": "Is the explicit matcher better than generic attention similarity?",
    },
    "V4": {
        "name": "Sparsemax lag kernel",
        "group": "Replacement variant",
        "retrain": True,
        "change": "Replace Softmax with Sparsemax over lag candidates.",
        "question": "Is a dense distributed lag preferable to sparse lag selection?",
    },
    "V5": {
        "name": "TCN driver encoder",
        "group": "Replacement variant",
        "retrain": True,
        "change": "Replace the electrical GRU encoder by a lightweight causal dilated depthwise-separable TCN encoder.",
        "question": "Does the gain depend on the GRU driver encoder?",
    },
    "V6": {
        "name": "Linear correction head",
        "group": "Replacement variant",
        "retrain": True,
        "change": "Replace nonlinear correction MLP by one linear residual head.",
        "question": "Is nonlinear lag-conditioned response mapping necessary?",
    },
}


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
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    os.replace(str(tmp), str(path))


def _json_default(x: Any) -> Any:
    if isinstance(x, Path): return str(x)
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating): return float(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    raise TypeError(type(x).__name__)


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
        raise FileNotFoundError("Could not find sibling 01_full_drc*/01_full_drc.py")
    raise RuntimeError("Multiple 01 FULL folders found; pass --full-dir explicitly:\n" + "\n".join("  - " + str(x) for x in hits))


def load_base_module(full_dir: Path):
    path = full_dir / "01_full_drc.py"
    spec = importlib.util.spec_from_file_location("drc01_frozen", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import frozen 01 FULL module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class CausalTCNEncoder(nn.Module):
    """Lightweight causal dilated TCN used only by V5.

    The original V5 used two dense temporal convolutions at hidden width 48 for
    every one of the 31 lag candidates.  With B=256 this creates 7,936 short
    sequences per optimizer step, and deterministic CUDA convolution makes that
    replacement disproportionately slow.  This implementation preserves the
    V5 scientific question (GRU -> causal TCN) while using a depthwise-separable
    TCN: temporal filtering is causal/dilated, channel mixing is performed by a
    1x1 projection, and the post-pooling MLP preserves a nontrivial nonlinear representation without
    doing dense 48x48 convolutions at every time point.
    """
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        h = int(hidden_dim)
        # First causal temporal filter is channel-wise, then a pointwise map
        # mixes the six electrical channels into the same hidden width as Full.
        self.dw1 = nn.Conv1d(input_dim, input_dim, kernel_size=3,
                             dilation=1, padding=2, groups=input_dim)
        self.pw = nn.Conv1d(input_dim, h, kernel_size=1)
        # Second causal dilated temporal filter stays depthwise.  This retains
        # a multi-scale temporal receptive field without an expensive h x h x k
        # convolution for each of the 31 lag candidates.
        self.dw2 = nn.Conv1d(h, h, kernel_size=3,
                             dilation=2, padding=4, groups=h)
        self.dropout = nn.Dropout(dropout)
        # Post-pooling capacity is cheap computationally and keeps the encoder
        # from becoming a trivial low-capacity replacement.
        mid = max(h, int(round((h + latent_dim) / 2.0)))
        self.proj = nn.Sequential(
            nn.Linear(h, mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _trim(y: torch.Tensor, trim: int) -> torch.Tensor:
        return y[:, :, :-trim] if trim > 0 else y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*K, L_D, C].  Make the transposed view contiguous once to avoid
        # repeated implicit copies inside Conv1d on Windows/CUDA.
        y = x.transpose(1, 2).contiguous()
        y = self._trim(self.dw1(y), 2)
        y = self.dropout(F.gelu(self.pw(y)))
        y = self._trim(self.dw2(y), 4)
        y = self.dropout(F.gelu(y))
        pooled = y.mean(dim=-1)
        return self.proj(pooled)


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    z = logits - torch.max(logits, dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    z_cumsum = torch.cumsum(z_sorted, dim=dim)
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.dim()
    shape[dim] = -1
    k = k.view(shape)
    support = 1 + k * z_sorted > z_cumsum
    k_z = torch.sum(support, dim=dim, keepdim=True).clamp_min(1)
    tau_sum = torch.gather(z_cumsum, dim, k_z.long() - 1)
    tau = (tau_sum - 1) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)


def configure_cfg(base, lock, audit, seed: int, outdir: Path, t_csv: Path, v_csv: Path, cpu: bool, variant_id: str):
    cfg = base.strict_build_cfg_from_protocol(lock, audit, seed, outdir, t_csv, v_csv, cpu)
    cfg.variant_id = str(variant_id)
    cfg.disable_aux_kernel_supervision = (variant_id == "A5")
    # Data/window geometry and all frozen benchmark values remain unchanged.
    cfg.driver_mode = "raw"
    cfg.matcher_mode = "explicit"
    cfg.kernel_mode = "soft"
    cfg.fixed_lag_value = 0
    if variant_id == "A2":
        cfg.kernel_mode = "fixed"
        cfg.fixed_lag_value = 0
    elif variant_id == "A3":
        cfg.kernel_mode = "uniform"
    elif variant_id == "V1":
        cfg.kernel_mode = "fixed"
        cfg.fixed_lag_value = int(audit["fixed_lag_train_only"]["selected_lag_min"])
    return cfg


def make_variant_model_class(base):
    class VariantDRCNet(base.DRCNet):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.variant_id = str(getattr(cfg, "variant_id", "FULL"))
            K = len(self.lag_values)

            if self.variant_id == "A4":
                self.static_kernel_logits = nn.Parameter(torch.zeros(K))

            if self.variant_id == "V2":
                self.simple_concat_scorer = nn.Sequential(
                    nn.Linear(2 * cfg.latent_dim + 1, cfg.latent_dim),
                    nn.GELU(), nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.latent_dim, 1),
                )

            if self.variant_id == "V3":
                d = cfg.match_dim
                self.attn_q = nn.Linear(cfg.latent_dim, d, bias=False)
                self.attn_k = nn.Linear(cfg.latent_dim, d, bias=False)
                self.attn_lag_bias = nn.Parameter(torch.zeros(K))

            if self.variant_id == "V5":
                self.driver_encoder = CausalTCNEncoder(
                    input_dim=self.driver_dim,
                    hidden_dim=cfg.driver_hidden,
                    latent_dim=cfg.latent_dim,
                    dropout=cfg.dropout,
                )

            if self.variant_id == "V6":
                self.correction_decoder = nn.Linear(
                    2 * cfg.latent_dim,
                    cfg.response_horizon,
                )
                nn.init.zeros_(self.correction_decoder.weight)
                nn.init.zeros_(self.correction_decoder.bias)

            if self.variant_id == "A6":
                # Same nonlinear family, but it receives one p-weighted electrical latent.
                self.aggregate_correction_decoder = nn.Sequential(
                    nn.Linear(2 * cfg.latent_dim, cfg.latent_dim),
                    nn.GELU(), nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.latent_dim, cfg.latent_dim // 2),
                    nn.GELU(), nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.latent_dim // 2, cfg.response_horizon),
                )
                last = self.aggregate_correction_decoder[-1]
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

        def _variant_logits(self, hT, z, thermal_context, cand):
            B, K, _ = z.shape
            vid = self.variant_id
            if vid == "V2":
                hrep = hT[:, None, :].expand(-1, K, -1)
                lag_norm = (self.lag_values.float() / max(float(self.cfg.lag_max), 1.0)).view(1, K, 1).expand(B, -1, -1)
                x = torch.cat([hrep, z, lag_norm], dim=-1)
                return self.simple_concat_scorer(x).squeeze(-1)
            if vid == "V3":
                q = self.attn_q(hT)[:, None, :]
                k = self.attn_k(z)
                return torch.sum(q * k, dim=-1) / math.sqrt(float(k.shape[-1])) + self.attn_lag_bias[None, :]
            if vid == "A4":
                return self.static_kernel_logits[None, :].expand(B, -1)
            return self.explicit_match_logits(hT, z, thermal_context, cand)

        def forward(self, thermal_context, driver_buffer, target=None):
            B = thermal_context.shape[0]
            K = len(self.lag_values)

            if self.baseline_frozen:
                self.keep_frozen_baseline_eval()
                with torch.no_grad():
                    hT = self.thermal_encoder(thermal_context)
                    baseline = self.baseline_decoder(hT)
            else:
                hT = self.thermal_encoder(thermal_context)
                baseline = self.baseline_decoder(hT)

            cand = self.gather_candidate_segments(driver_buffer)
            _, _, Ld, C = cand.shape
            z = self.driver_encoder(cand.reshape(B * K, Ld, C)).reshape(B, K, -1)
            hrep = hT[:, None, :].expand(-1, K, -1)
            logits = self._variant_logits(hT, z, thermal_context, cand)

            if self.cfg.kernel_mode == "uniform":
                p = torch.ones_like(logits) / logits.shape[-1]
            elif self.cfg.kernel_mode == "fixed":
                distance = torch.abs(self.lag_values - int(self.cfg.fixed_lag_value))
                idx = int(torch.argmin(distance).item())
                p = torch.zeros_like(logits)
                p[:, idx] = 1.0
            elif self.variant_id == "V4":
                p = sparsemax(logits, dim=-1)
            else:
                p = torch.softmax(logits, dim=-1)

            if self.variant_id == "A6":
                zbar = torch.sum(p.unsqueeze(-1) * z, dim=1)
                weighted_correction = self.aggregate_correction_decoder(torch.cat([hT, zbar], dim=-1))
                # Repeated only for bookkeeping/diagnostics. Prediction uses one aggregate correction.
                candidate_correction = weighted_correction[:, None, :].expand(-1, K, -1)
            else:
                pair = torch.cat([hrep, z], dim=-1)
                candidate_correction = self.correction_decoder(pair.reshape(B * K, -1)).reshape(B, K, self.cfg.response_horizon)
                weighted_correction = torch.sum(p.unsqueeze(-1) * candidate_correction, dim=1)

            pred = baseline + weighted_correction
            candidate_pred = baseline[:, None, :] + candidate_correction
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
                e = base.candidate_energy(candidate_pred, target, self.cfg.shape_weight)
                e_center = e - e.mean(dim=-1, keepdim=True)
                e_scale = e.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4)
                evidence_logits = -e_center / e_scale / self.cfg.evidence_temperature
                q = torch.softmax(evidence_logits, dim=-1)
                out["candidate_energy"] = e
                out["q"] = q
                out["evidence_logits"] = evidence_logits
            return out

    return VariantDRCNet


def variant_loss(base, out, target, cfg, q_target=None):
    if not bool(getattr(cfg, "disable_aux_kernel_supervision", False)):
        return base.drc_loss(out, target, cfg, q_target=q_target)

    p = out["p"]
    e = out["candidate_energy"]
    pred = out["pred"]
    baseline = out["baseline"]
    correction = out["candidate_correction"]

    loss_mix = F.smooth_l1_loss(pred, target)
    energy = -cfg.beta * torch.logsumexp(torch.log(p + 1e-12) - e / cfg.beta, dim=-1)
    loss_energy = energy.mean()
    loss_residual = torch.mean(torch.abs(correction))
    loss_curv = base.kernel_curvature_penalty(p)
    loss_baseline = F.smooth_l1_loss(baseline, target)
    zero = loss_mix.new_tensor(0.0)

    total = (
        cfg.lambda_mix * loss_mix
        + cfg.lambda_energy * loss_energy
        + cfg.lambda_residual * loss_residual
        + cfg.lambda_curvature * loss_curv
    )
    return total, {
        "total": float(total.detach().cpu()),
        "mix": float(loss_mix.detach().cpu()),
        "energy": float(loss_energy.detach().cpu()),
        "kernel_match": 0.0,
        "residual": float(loss_residual.detach().cpu()),
        "baseline": float(loss_baseline.detach().cpu()),
        "q_confidence": 0.0,
        "curvature": float(loss_curv.detach().cpu()),
    }


def train_variant_selection(base, model, train_loader, val_loader, device, cfg, outdir, train_q_lookup, val_q_lookup):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best = float("inf")
    bad = 0
    history = []
    ckpt = outdir / "variant_best_model.pt"
    for epoch in range(1, cfg.epochs + 1):
        model.train(); model.keep_frozen_baseline_eval()
        acc = {k: [] for k in ("total", "mix", "energy", "kernel_match", "residual", "baseline", "q_confidence", "curvature")}
        t0 = time.time()
        for thermal, driver_buf, target, starts in train_loader:
            thermal = thermal.to(device); driver_buf = driver_buf.to(device); target = target.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(thermal, driver_buf, target)
            q = None
            if train_q_lookup is not None:
                q = torch.from_numpy(train_q_lookup[starts.numpy()].astype(np.float32)).to(device)
            loss, parts = variant_loss(base, out, target, cfg, q_target=q)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            for k, v in parts.items(): acc[k].append(v)

        model.eval(); vals = []
        with torch.no_grad():
            for thermal, driver_buf, target, starts in val_loader:
                thermal = thermal.to(device); driver_buf = driver_buf.to(device); target = target.to(device)
                out = model(thermal, driver_buf, target)
                q = None
                if val_q_lookup is not None:
                    q = torch.from_numpy(val_q_lookup[starts.numpy()].astype(np.float32)).to(device)
                loss, _ = variant_loss(base, out, target, cfg, q_target=q)
                vals.append(float(loss.detach().cpu()))
        val = float(np.mean(vals))
        row = {"epoch": int(epoch), "val_total": val, "seconds": float(time.time()-t0)}
        for k in acc: row["train_"+k] = float(np.mean(acc[k]))
        history.append(row)
        print("[%s] epoch %03d | train=%.6f | val=%.6f" % (cfg.variant_id, epoch, row["train_total"], val))
        if val < best - 1e-6:
            best = val; bad = 0
            torch.save({"model_state": model.state_dict(), "best_val": best, "epoch": epoch, "variant_id": cfg.variant_id}, ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                print("[%s] early stopping at epoch %d" % (cfg.variant_id, epoch)); break

    pd.DataFrame(history).to_csv(outdir / "variant_selection_history.csv", index=False, encoding="utf-8-sig")
    saved = torch.load(ckpt, map_location=device)
    model.load_state_dict(saved["model_state"])
    return int(saved["epoch"]), float(saved["best_val"])


def train_variant_fixed_epochs(base, model, train_loader, device, cfg, epochs, train_q_lookup):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = []
    for epoch in range(1, int(epochs)+1):
        model.train(); model.keep_frozen_baseline_eval()
        acc = {k: [] for k in ("total", "mix", "energy", "kernel_match", "residual", "baseline", "q_confidence", "curvature")}
        t0 = time.time()
        for thermal, driver_buf, target, starts in train_loader:
            thermal = thermal.to(device); driver_buf = driver_buf.to(device); target = target.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(thermal, driver_buf, target)
            q = None
            if train_q_lookup is not None:
                q = torch.from_numpy(train_q_lookup[starts.numpy()].astype(np.float32)).to(device)
            loss, parts = variant_loss(base, out, target, cfg, q_target=q)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            for k, v in parts.items(): acc[k].append(v)
        row = {"epoch": int(epoch), "seconds": float(time.time()-t0)}
        for k in acc: row["train_"+k] = float(np.mean(acc[k]))
        history.append(row)
        print("[FINAL %s] epoch %03d/%03d | train=%.6f" % (cfg.variant_id, epoch, int(epochs), row["train_total"]))
    return pd.DataFrame(history)


def architecture_check(base, model, temp, loader, device, cfg):
    model.eval(); temp.eval()
    thermal, driver_buf, target, _ = next(iter(loader))
    thermal = thermal[:min(8,len(thermal))].to(device)
    driver_buf = driver_buf[:len(thermal)].to(device)
    target = target[:len(thermal)].to(device)
    with torch.no_grad():
        a = model(thermal, driver_buf, target=None)
        b = model(thermal, driver_buf, target=target)
        tp = temp(thermal)
    p = a["p"]
    rebuilt = torch.sum(p.unsqueeze(-1) * a["candidate_correction"], dim=1)
    checks = {
        "variant_id": cfg.variant_id,
        "kernel_sum_max_abs_error": float(torch.max(torch.abs(p.sum(dim=1)-1)).cpu()),
        "baseline_matches_reused_temperature_max_abs_error": float(torch.max(torch.abs(a["baseline"]-tp)).cpu()),
        "weighted_correction_reconstruction_max_abs_error": float(torch.max(torch.abs(a["weighted_correction"]-rebuilt)).cpu()),
        "final_additive_link_max_abs_error": float(torch.max(torch.abs(a["pred"]-(a["baseline"]+a["weighted_correction"]))).cpu()),
        "prediction_target_independence_max_abs_error": float(torch.max(torch.abs(a["pred"]-b["pred"])).cpu()),
        "kernel_target_independence_max_abs_error": float(torch.max(torch.abs(a["p"]-b["p"])).cpu()),
        "number_of_lag_candidates": int(p.shape[1]),
    }
    tol = 1e-6
    checks["pass"] = (
        checks["kernel_sum_max_abs_error"] < tol
        and checks["baseline_matches_reused_temperature_max_abs_error"] < tol
        and checks["weighted_correction_reconstruction_max_abs_error"] < tol
        and checks["final_additive_link_max_abs_error"] < tol
        and checks["prediction_target_independence_max_abs_error"] < tol
        and checks["kernel_target_independence_max_abs_error"] < tol
    )
    return checks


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
        "full_train_q": p / "training_auxiliary_cache.npz",
        "complete": p / "COMPLETE.json",
    }
    for name, path in req.items():
        if not path.exists(): raise FileNotFoundError("01 artifact missing for seed %d: %s" % (seed, path))
    return {k: str(v) for k,v in req.items()}


def internal_selection(base, VariantDRCNet, df, cfg, device, seed_dir, full_dir, train_end, train_cut):
    selection_dir = seed_dir / "selection"; selection_dir.mkdir(parents=True, exist_ok=True)
    out_json = selection_dir / "INTERNAL_SELECTION.json"
    if out_json.exists(): return json_load(out_json)

    base.seed_everything(cfg.seed)
    p = base.strict_prepare_data(df, cfg, scaler_fit_end=train_cut, logical_train_end=train_cut, logical_val_end=train_end)
    fit_starts = base.strict_region_starts(p, cfg, 0, train_cut)
    select_starts = base.strict_region_starts(p, cfg, train_cut, train_end)
    base.strict_assert_region_dependencies(fit_starts, 0, train_cut, cfg, "Train-fit")
    base.strict_assert_region_dependencies(select_starts, train_cut, train_end, cfg, "Train-select")
    base.strict_assert_disjoint_dependencies(fit_starts, select_starts, cfg, "Train-fit", "Train-select")
    fit_loader = base.make_loader(p, fit_starts, cfg, shuffle=False)
    select_loader = base.make_loader(p, select_starts, cfg, shuffle=False)

    src = get_01_seed_dir(full_dir, cfg.seed)
    temp_ckpt = src / "selection" / "temp_only_best_model.pt"
    temp = base.load_temperature_model(cfg, temp_ckpt, device)
    fit_temp = base.infer_temp_only(temp, fit_loader, device)
    select_temp = base.infer_temp_only(temp, select_loader, device)

    evidence_bank = base.fit_lag_evidence_bank(p, cfg, fit_starts, fit_temp)
    fit_ev = base.crossfit_train_direct_q(p, cfg, fit_starts, fit_temp, n_folds=5)
    select_ev = evidence_bank.evaluate(p, select_starts, select_temp["pred"], select_temp["target"], cfg)
    fit_q_lookup = base.build_q_lookup(len(p.raw), fit_starts, fit_ev["q_direct"])
    select_q_lookup = base.build_q_lookup(len(p.raw), select_starts, select_ev["q_direct"])

    model = VariantDRCNet(cfg).to(device); model.load_temperature_baseline(temp, freeze=True)
    epoch, best_val = train_variant_selection(base, model, fit_loader, select_loader, device, cfg, selection_dir, fit_q_lookup, select_q_lookup)

    source_sel = json_load(src / "selection" / "INTERNAL_SELECTION.json")
    out = {
        "seed": int(cfg.seed), "variant_id": cfg.variant_id,
        "train_fit_raw_region": [0,int(train_cut)], "train_select_raw_region": [int(train_cut),int(train_end)],
        "train_fit_window_count": int(len(fit_starts)), "train_select_window_count": int(len(select_starts)),
        "internal_scaler_fit_end_exclusive": int(train_cut),
        "thermal_baseline_reused_from_01": True,
        "thermal_source_selected_epoch": int(source_sel["thermal_selected_epoch"]),
        "variant_selected_epoch": int(epoch), "variant_best_selection_loss": float(best_val),
        "reference_lag_train_fit_min": int(evidence_bank.reference_lag),
        "q_crossfit_purge_radius_samples": int(fit_ev["purge_radius"][0]),
        "uses_outer_validation_15pct": False, "uses_test": False, "pass": True,
    }
    json_dump(out, out_json); return out


def final_train(base, VariantDRCNet, df, cfg, device, seed_dir, full_dir, train_end, val_end, selected, protocol_fingerprint):
    done = seed_dir / "TRAINING_COMPLETE.json"
    ckpt = seed_dir / "variant_final.pt"
    state_npz = seed_dir / "model_state_backup.npz"

    p = base.strict_prepare_data(df, cfg, scaler_fit_end=train_end, logical_train_end=train_end, logical_val_end=val_end)
    starts = base.strict_region_starts(p, cfg, 0, train_end)
    base.strict_assert_region_dependencies(starts, 0, train_end, cfg, "Final full Train")
    loader = base.make_loader(p, starts, cfg, shuffle=False)

    temp_src = get_01_seed_dir(full_dir, cfg.seed) / "thermal_baseline_final.pt"
    temp = base.load_temperature_model(cfg, temp_src, device)

    if done.exists() and ckpt.exists() and state_npz.exists():
        rec = json_load(done)
        if rec.get("protocol_fingerprint") != protocol_fingerprint or rec.get("variant_id") != cfg.variant_id:
            raise RuntimeError("Existing training artifacts belong to another protocol/config.")
        model = VariantDRCNet(cfg).to(device)
        saved = torch.load(ckpt, map_location=device); model.load_state_dict(saved["model_state"])
        model.baseline_frozen = True
        for q in model.thermal_encoder.parameters(): q.requires_grad=False
        for q in model.baseline_decoder.parameters(): q.requires_grad=False
        model.eval(); return p, temp, model, rec

    q_src = get_01_seed_dir(full_dir, cfg.seed) / "training_auxiliary_cache.npz"
    with np.load(str(q_src), allow_pickle=False) as z:
        q_starts = z["train_starts"].astype(np.int64)
        q_direct = z["train_q_direct"].astype(np.float32)
        ref_lag = int(np.ravel(z["reference_lag_min"])[0])
        purge = int(np.ravel(z["purge_radius_samples"])[0])
    if not np.array_equal(q_starts, starts):
        raise RuntimeError("01 full-Train q cache starts differ from 03 full-Train starts.")
    q_lookup = base.build_q_lookup(len(p.raw), starts, q_direct)

    base.seed_everything(cfg.seed)
    model = VariantDRCNet(cfg).to(device); model.load_temperature_baseline(temp, freeze=True)
    t0=time.time()
    hist = train_variant_fixed_epochs(base, model, loader, device, cfg, int(selected["variant_selected_epoch"]), q_lookup)
    seconds=float(time.time()-t0)
    hist.to_csv(seed_dir / "variant_final_training_history.csv", index=False, encoding="utf-8-sig")

    payload = {
        "model_state": model.state_dict(), "variant_id": cfg.variant_id,
        "seed": int(cfg.seed), "selected_epoch": int(selected["variant_selected_epoch"]),
        "protocol_fingerprint": protocol_fingerprint,
    }
    torch.save(payload, ckpt)
    base.strict_save_state_dict_npz(state_npz, {"variant": model}, {
        "seed": int(cfg.seed), "variant_id": cfg.variant_id,
        "protocol_fingerprint": protocol_fingerprint,
        "selected_epoch": int(selected["variant_selected_epoch"]),
    })
    np.savez_compressed(str(seed_dir / "training_auxiliary_cache.npz"),
        train_starts=starts.astype(np.int64), train_q_direct=q_direct.astype(np.float32),
        reference_lag_min=np.asarray([ref_lag],dtype=np.int64), purge_radius_samples=np.asarray([purge],dtype=np.int64))

    # Immediate exact reload check.
    clone = VariantDRCNet(cfg).to(device)
    saved = torch.load(ckpt,map_location=device); clone.load_state_dict(saved["model_state"]); clone.eval()
    model.eval()
    thermal, driver, _, _ = next(iter(loader)); thermal=thermal[:8].to(device); driver=driver[:8].to(device)
    with torch.no_grad():
        y1=model(thermal,driver,target=None)["pred"]; y2=clone(thermal,driver,target=None)["pred"]
    reload_err=float(torch.max(torch.abs(y1-y2)).cpu())
    arch=architecture_check(base, model, temp, loader, device, cfg)
    if reload_err>1e-6 or not arch["pass"]: raise RuntimeError("Variant checkpoint/architecture verification failed.")

    rec = {
        "seed": int(cfg.seed), "variant_id": cfg.variant_id, "protocol_fingerprint": protocol_fingerprint,
        "full_train_raw_region": [0,int(train_end)], "full_train_window_count": int(len(starts)),
        "scaler_fit_source": "full 55% Train only",
        "thermal_baseline_reused_from_01": True, "thermal_source_checkpoint": str(temp_src),
        "variant_selected_epoch": int(selected["variant_selected_epoch"]), "variant_training_seconds": seconds,
        "auxiliary_q_reused_from_01_full_train": True, "reference_lag_full_train_min": ref_lag,
        "q_crossfit_purge_radius_samples": purge,
        "checkpoint_reload_max_abs_error": reload_err, "architecture_integrity": arch,
        "uses_outer_validation_15pct_for_model_training": False, "uses_test_for_model_training": False, "pass": True,
    }
    json_dump(rec,done); return p,temp,model,rec


def rewrite_eval_for_variant(base_eval: Dict[str,Any], variant_id: str, seed_dir: Path, seed: int) -> Dict[str,Any]:
    name = VARIANT_REGISTRY[variant_id]["name"]
    rows=[]
    for r in base_eval["controlled_rows"]:
        if r["method"]=="DRC_full":
            x=dict(r); x["method"]=variant_id; x["method_name"]=name; rows.append(x)
    pd.DataFrame(rows).to_csv(seed_dir/"controlled_metrics.csv",index=False,encoding="utf-8-sig")

    out = dict(base_eval)
    out["controlled_rows"] = rows
    if "thresholds" in out:
        out["thresholds"] = {variant_id: float(base_eval["thresholds"]["DRC_full"])}
    if "clean_unlabeled_test" in out:
        out["clean_unlabeled_test"] = {
            variant_id+"_flag_rate": float(base_eval["clean_unlabeled_test"]["DRC_full_flag_rate"]),
            "claim": base_eval["clean_unlabeled_test"]["claim"],
        }
    if "normal_response_modeling" in out:
        out["normal_response_modeling"] = {variant_id: base_eval["normal_response_modeling"]["DRC_full"]}
    out["variant_id"] = variant_id; out["variant_name"] = name
    return out


def one_seed(base, VariantDRCNet, df, lock, manifest, audit, fingerprint, t_csv, v_csv, output_root, full_dir, variant_id, seed, device, cpu, force_retrain, force_reevaluate):
    seed_dir=output_root/variant_id/("seed_%d"%int(seed)); seed_dir.mkdir(parents=True,exist_ok=True)
    complete=seed_dir/"COMPLETE.json"; report_path=seed_dir/("seed_%d_report.json"%int(seed))
    if complete.exists() and report_path.exists() and not(force_retrain or force_reevaluate):
        c=json_load(complete)
        if c.get("protocol_fingerprint")!=fingerprint or c.get("variant_id")!=variant_id: raise RuntimeError("Existing COMPLETE mismatch.")
        print("[RESUME] %s seed=%d already COMPLETE; skipping."%(variant_id,seed)); return json_load(report_path)
    if force_retrain:
        backup=seed_dir.with_name(seed_dir.name+"_backup_before_force_retrain")
        if backup.exists(): raise RuntimeError("Backup already exists: %s"%backup)
        shutil.copytree(str(seed_dir),str(backup))
        for p in list(seed_dir.iterdir()): shutil.rmtree(str(p)) if p.is_dir() else p.unlink()

    verify_01_seed_artifacts(full_dir, seed)
    cfg=configure_cfg(base,lock,audit,seed,seed_dir,t_csv,v_csv,cpu,variant_id)
    train_end=int(lock["train_end_exclusive"]); val_end=int(lock["validation_end_exclusive"])
    train_cut=int(audit["future_training_code_contract"]["internal_model_selection"]["selection_raw_region"][0])
    try:
        if force_reevaluate:
            selected=json_load(seed_dir/"selection"/"INTERNAL_SELECTION.json")
            training=json_load(seed_dir/"TRAINING_COMPLETE.json")
            p=base.strict_prepare_data(df,cfg,scaler_fit_end=train_end,logical_train_end=train_end,logical_val_end=val_end)
            temp=base.load_temperature_model(cfg,get_01_seed_dir(full_dir,seed)/"thermal_baseline_final.pt",device)
            model=VariantDRCNet(cfg).to(device); saved=torch.load(seed_dir/"variant_final.pt",map_location=device); model.load_state_dict(saved["model_state"]); model.eval()
        else:
            selected=internal_selection(base,VariantDRCNet,df,cfg,device,seed_dir,full_dir,train_end,train_cut)
            p,temp,model,training=final_train(base,VariantDRCNet,df,cfg,device,seed_dir,full_dir,train_end,val_end,selected,fingerprint)

        raw_eval=base.strict_clean_and_controlled_evaluation(df,cfg,p,temp,model,device,seed_dir,manifest,audit,fingerprint)
        evaluation=rewrite_eval_for_variant(raw_eval,variant_id,seed_dir,seed)
        report={
            "report_type":"03 DRC-Net ablation/variant strict protocol seed report",
            "variant_id":variant_id,"variant_registry":VARIANT_REGISTRY[variant_id],"seed":int(seed),"status":"COMPLETE",
            "protocol_fingerprint":fingerprint,"internal_epoch_selection":selected,"final_training":training,"evaluation":evaluation,
            "model_persistence":{"variant_checkpoint_pt":"variant_final.pt","portable_model_state_npz":"model_state_backup.npz","training_auxiliary_npz":"training_auxiliary_cache.npz","evaluation_cache_npz":"seed_%d_cache.npz"%seed},
            "runtime_environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"pandas":pd.__version__,"device":str(device)},
            "code_sha256":sha256_file(Path(__file__).resolve()),
        }
        json_dump(report,report_path)
        comp={"variant_id":variant_id,"seed":int(seed),"status":"COMPLETE","protocol_fingerprint":fingerprint,
              "report_file":report_path.name,"report_sha256":sha256_file(report_path),"variant_checkpoint_sha256":sha256_file(seed_dir/"variant_final.pt"),
              "model_state_npz_sha256":sha256_file(seed_dir/"model_state_backup.npz"),"evaluation_cache_npz_sha256":sha256_file(seed_dir/("seed_%d_cache.npz"%seed))}
        json_dump(comp,complete); return report
    except Exception as exc:
        json_dump({"variant_id":variant_id,"seed":int(seed),"status":"FAILED","error_type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc()},seed_dir/"FAILED.json")
        raise


def mean_std(vals: Sequence[Any]) -> Dict[str,Any]:
    x=np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))],dtype=float)
    if len(x)==0:return {"mean":None,"std":None,"n":0}
    return {"mean":float(np.mean(x)),"std":float(np.std(x,ddof=1)) if len(x)>1 else 0.0,"n":int(len(x))}


def aggregate_variant_reports(reports: Sequence[Dict[str,Any]]) -> List[Dict[str,Any]]:
    groups={}
    metrics=("WindowPrecision","WindowRecall","WindowF1","WindowFAR","WindowMDR","PRAUC","ROCAUC","EventPrecision","EventRecall","EventF1","FalseAlarmEventsPerDay","MeanDetectionDelay_min","MedianDetectionDelay_min","AnomalyPrevalence")
    for rep in reports:
        for row in rep["evaluation"]["controlled_rows"]:
            key=(rep["variant_id"],row["anomaly_type"],int(row["severity_level"]))
            groups.setdefault(key,[]).append(row)
    out=[]
    for (vid,anom,lev),rows in sorted(groups.items()):
        item={"config_id":vid,"config_name":VARIANT_REGISTRY[vid]["name"],"anomaly_type":anom,"severity_level":lev,"severity_value":float(rows[0]["severity_value"]),"n_seeds":len(rows)}
        for m in metrics:item[m]=mean_std([r[m] for r in rows])
        out.append(item)
    return out


def import_reference_rows(full_summary_path: Path) -> List[Dict[str,Any]]:
    s=json_load(full_summary_path)
    if not bool(s.get("formal_10_seed_complete")) or int(s.get("n_completed_seeds",0))!=10:
        raise RuntimeError("01 FULL reference summary is not formal complete 10-seed output.")
    out=[]
    mapping={"DRC_full":"FULL","Temperature_only":"A1"}
    for row in s["controlled_mean_std"]:
        if row["method"] not in mapping: continue
        vid=mapping[row["method"]]
        x=dict(row); x.pop("method",None); x["config_id"]=vid; x["config_name"]=VARIANT_REGISTRY[vid]["name"]
        out.append(x)
    return out


def write_scenario_tables(summary_rows: List[Dict[str,Any]], tables_dir: Path):
    tables_dir.mkdir(parents=True,exist_ok=True)
    scenarios=[]
    for r in summary_rows:
        key=(r["anomaly_type"],int(r["severity_level"]),float(r["severity_value"]))
        if key not in scenarios: scenarios.append(key)
    order=list(ALL_IDS)
    for i,(anom,lev,val) in enumerate(sorted(scenarios,key=lambda x:(x[0],x[1])),1):
        rows=[]
        for r in summary_rows:
            if r["anomaly_type"]==anom and int(r["severity_level"])==lev:
                q={"Config":r["config_id"],"Method":r["config_name"]}
                for m in ("WindowF1","EventF1","PRAUC","ROCAUC","WindowFAR","MeanDetectionDelay_min","EventRecall"):
                    d=r.get(m,{})
                    q[m+"_mean"]=d.get("mean") if isinstance(d,dict) else None
                    q[m+"_std"]=d.get("std") if isinstance(d,dict) else None
                rows.append(q)
        rows=sorted(rows,key=lambda x:order.index(x["Config"]) if x["Config"] in order else 999)
        name="S%02d_%s_L%d.csv"%(i,anom,lev)
        pd.DataFrame(rows).to_csv(tables_dir/name,index=False,encoding="utf-8-sig")


def startup_audit(base, VariantDRCNet, project_root, full_dir, t_csv, v_csv, lock, manifest, audit, fingerprint, cpu):
    base_audit=base.strict_startup_audit(project_root,t_csv,v_csv,lock,manifest,audit,fingerprint,cpu)
    summary=full_dir/"outputs"/"01_FULL_DRC_10SEED_SUMMARY.json"
    if not summary.exists(): raise FileNotFoundError("Missing 01 formal summary: %s"%summary)
    s=json_load(summary)
    if not bool(s.get("formal_10_seed_complete")) or int(s.get("n_completed_seeds",0))!=10: raise RuntimeError("01 FULL summary is not a complete formal 10-seed run.")
    artifacts={str(seed):verify_01_seed_artifacts(full_dir,seed) for seed in FORMAL_SEEDS}

    # Forward/loss unit audit for every new config; no fitting.
    device=torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    df=base.load_month(str(t_csv),str(v_csv)); train_end=int(lock["train_end_exclusive"]); val_end=int(lock["validation_end_exclusive"])
    checks={}
    for vid in VARIANT_IDS:
        cfg=configure_cfg(base,lock,audit,42,Path("_audit"),t_csv,v_csv,cpu,vid)
        p=base.strict_prepare_data(df,cfg,scaler_fit_end=train_end,logical_train_end=train_end,logical_val_end=val_end)
        starts=base.strict_region_starts(p,cfg,0,train_end)[:max(16,cfg.batch_size)]
        loader=base.make_loader(p,starts,cfg,shuffle=False)
        temp=base.TemperatureOnlyNet(cfg).to(device)
        m=VariantDRCNet(cfg).to(device);m.load_temperature_baseline(temp,freeze=True)
        ch=architecture_check(base,m,temp,loader,device,cfg)
        thermal,driver,target,st=next(iter(loader)); thermal=thermal[:4].to(device);driver=driver[:4].to(device);target=target[:4].to(device)
        out=m(thermal,driver,target)
        q=torch.ones((len(thermal),len(m.lag_values)),device=device)/len(m.lag_values)
        loss,_=variant_loss(base,out,target,cfg,q_target=q)
        ch["finite_training_loss"]=bool(torch.isfinite(loss).item())
        ch["pass"]=bool(ch["pass"] and ch["finite_training_loss"])
        if not ch["pass"]: raise RuntimeError("Variant audit failed: %s"%vid)
        checks[vid]=ch

    return {"status":"PASS","report_type":"03 ablation startup protocol audit","protocol_fingerprint":fingerprint,
            "base_01_startup_audit":base_audit,"full_reference_dir":str(full_dir),"full_reference_summary":str(summary),
            "frozen_01_seed_artifacts":artifacts,"configs":VARIANT_REGISTRY,"variant_forward_loss_checks":checks,
            "leakage_contract":base_audit["leakage_contract"],
            "reuse_contract":{"FULL":"read 01 summary only","A1":"read 01 Temperature-only summary only","new_variants":"reuse exact 01 thermal baseline per seed; select variant epochs on Train-fit/Train-select only; refit variant branch on full Train only"}}


def parse_args():
    p=argparse.ArgumentParser(description="03_ablations: strict DRC-Net ablations and replacement variants")
    p.add_argument("--project-root",default=None)
    p.add_argument("--full-dir",default=None,help="Existing frozen 01_full_drc_V1_3 directory")
    p.add_argument("--protocol-dir",default=None)
    p.add_argument("--outdir",default=None,help="Default: <this 03 folder>/outputs")
    p.add_argument("--configs",nargs="+",default=list(VARIANT_IDS),choices=list(VARIANT_IDS),help="New trainable configs. FULL/A1 are references and never retrained.")
    p.add_argument("--seeds",nargs="+",type=int,default=list(FORMAL_SEEDS))
    p.add_argument("--audit-only",action="store_true")
    p.add_argument("--force-retrain",action="store_true")
    p.add_argument("--force-reevaluate",action="store_true")
    p.add_argument("--cpu",action="store_true")
    return p.parse_args()


def main():
    args=parse_args(); script_path=Path(__file__).resolve(); project_root=resolve_project_root(script_path,args.project_root)
    full_dir=find_full_dir(project_root,args.full_dir); base=load_base_module(full_dir); VariantDRCNet=make_variant_model_class(base)
    t_csv=project_root/"730T.csv";v_csv=project_root/"730V.csv"
    if not t_csv.exists() or not v_csv.exists(): raise FileNotFoundError("Expected 730T.csv and 730V.csv directly under %s"%project_root)
    lock_path,manifest_path,audit_path=base.strict_find_protocol_files(project_root,args.protocol_dir)
    lock,manifest,audit,fingerprint=base.strict_verify_protocol(project_root,t_csv,v_csv,lock_path,manifest_path,audit_path)
    output_root=Path(args.outdir).expanduser().resolve() if args.outdir else script_path.parent/"outputs";output_root.mkdir(parents=True,exist_ok=True)

    start=startup_audit(base,VariantDRCNet,project_root,full_dir,t_csv,v_csv,lock,manifest,audit,fingerprint,bool(args.cpu))
    json_dump(start,output_root/"03_STARTUP_PROTOCOL_AUDIT.json")
    print("="*88);print("03 ABLATIONS / VARIANTS STARTUP AUDIT: PASS");print("="*88)
    print("Project root:",project_root);print("01 FULL reference:",full_dir);print("Output root:",output_root)
    print("Frozen 12 scenarios / 19 events per family: inherited and verified from 00/01")
    print("FULL and Temperature-only will NOT be retrained.")
    if args.audit_only:
        print("Audit-only requested. No ablation/variant training started.");return
    if args.force_retrain and args.force_reevaluate: raise ValueError("Cannot combine --force-retrain and --force-reevaluate")

    seeds=[int(x) for x in args.seeds]; configs=[str(x) for x in args.configs]
    if len(seeds)!=10: print("[NOTE] Formal paper protocol uses 10 seeds; current run has %d."%len(seeds))
    device=torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda");print("Device:",device)
    df=base.load_month(str(t_csv),str(v_csv)); reports=[]
    for vid in configs:
        print("\n"+"="*88);print("03 CONFIG %s | %s"%(vid,VARIANT_REGISTRY[vid]["name"]));print("="*88)
        for seed in seeds:
            print("\n"+"#"*88);print("%s | seed=%d"%(vid,seed));print("#"*88)
            rep=one_seed(base,VariantDRCNet,df,lock,manifest,audit,fingerprint,t_csv,v_csv,output_root,full_dir,vid,seed,device,bool(args.cpu),bool(args.force_retrain),bool(args.force_reevaluate));reports.append(rep)
            partial_rows=import_reference_rows(full_dir/"outputs"/"01_FULL_DRC_10SEED_SUMMARY.json")+aggregate_variant_reports(reports)
            json_dump({"status":"PARTIAL","protocol_fingerprint":fingerprint,"completed_config_seed_pairs":[[r["variant_id"],r["seed"]] for r in reports],"controlled_mean_std":partial_rows,"registry":VARIANT_REGISTRY},output_root/"03_ABLATIONS_PARTIAL_SUMMARY.json")

    rows=import_reference_rows(full_dir/"outputs"/"01_FULL_DRC_10SEED_SUMMARY.json")+aggregate_variant_reports(reports)
    formal=(set(configs)==set(VARIANT_IDS) and len(seeds)==10 and set(seeds)==set(FORMAL_SEEDS))
    summary={"report_type":"03 DRC-Net ablations + replacement variants aggregate","protocol_version":base.STRICT_PROTOCOL_VERSION,
             "protocol_fingerprint":fingerprint,"registry":VARIANT_REGISTRY,"completed_configs":configs,"completed_seeds":seeds,
             "reference_configs_imported_from_01":["FULL","A1"],"controlled_mean_std":rows,
             "paper_main_metrics":["WindowF1","EventF1","PRAUC","ROCAUC","WindowFAR","MeanDetectionDelay_min"],
             "paper_ablation_core_metrics":["WindowF1","EventF1","PRAUC","WindowFAR"],"formal_10seed_all11_new_configs_complete":bool(formal)}
    json_dump(summary,output_root/"03_ABLATIONS_10SEED_SUMMARY.json")
    write_scenario_tables(rows,output_root/"tables")
    print("\n03 complete. Summary:",output_root/"03_ABLATIONS_10SEED_SUMMARY.json")


if __name__ == "__main__":
    main()
