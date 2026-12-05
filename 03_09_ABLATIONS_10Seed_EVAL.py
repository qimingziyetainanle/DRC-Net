#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


默认输出：
  03_ablations_V1_0/outputs_09_trainfit_eval/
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

SCRIPT_VERSION = "03_09_ABLATIONS_10SEED_EVAL_V1_0"
FORMAL_SEEDS = (42, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032)
VARIANT_IDS = ("A2", "A3", "A4", "A5", "A6", "V1", "V2", "V3", "V4", "V5", "V6")
ALL_IDS = ("FULL", "A1") + VARIANT_IDS
TIERS = ("Easy", "Moderate", "Hard")
DEV_SHA = "e03cf3d0887c8188f527c3dfa711db83edfcef045d844b6eff626a888653e29a"


def sha256_file(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def load_json(p: Path): return json.loads(p.read_text(encoding="utf-8"))

def _j(x):
    if isinstance(x,dict):return {str(k):_j(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [_j(v) for v in x]
    if isinstance(x,Path):return str(x)
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.floating):
        y=float(x);return y if np.isfinite(y) else None
    if isinstance(x,float):return x if np.isfinite(x) else None
    return x

def dump_json(obj,p:Path):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(_j(obj),ensure_ascii=False,indent=2),encoding="utf-8");os.replace(str(t),str(p))

def import_module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if spec is None or spec.loader is None:raise ImportError(path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def resolve_root(sp,explicit):
    root=Path(explicit).expanduser().resolve() if explicit else sp.parent.parent.resolve()
    req=[
        root/"730T.csv",root/"730V.csv",
        root/"01_full_drc_V1_3"/"01_full_drc.py",
        root/"01_full_drc_V1_3"/"01_09_DRCNet_TrainFit_10Seed_EVAL.py",
        root/"02_baselines_V1_0"/"02_baselines_V3.py",
        root/"09_baseline_score_diagnostics_V1_0"/"09_05B_baseline_score_development.py",
        root/"03_ablations_V1_0"/"03_ablations_V1_1.py",
        root/"03_ablations_V1_0"/"outputs_09_trainfit_final"/"COMPLETE.json",
    ]
    miss=[str(p) for p in req if not p.exists()]
    if miss:raise FileNotFoundError("缺少项目文件：\n- "+"\n- ".join(miss))
    return root


def infer_temp(base,temp,p,starts,cfg,device):
    dl=base.make_loader(p,np.asarray(starts,np.int64),cfg,shuffle=False)
    return base.infer_temp_only(temp,dl,device)


def aggregate(per: pd.DataFrame, registry: Dict[str,Any]) -> pd.DataFrame:
    metrics=["WindowPrecision","WindowRecall","WindowF1","WindowFAR","WindowMDR","PRAUC","ROCAUC",
             "EventPrecision","EventRecall","EventF1","MeanDetectionDelay_min","MedianDetectionDelay_min",
             "FalseAlarmEvents","FalseAlarmEventsPerDay"]
    rows=[]
    for mid in ALL_IDS:
        for tier in TIERS:
            g=per[(per.Method==mid)&(per.Tier==tier)]
            r={"config_id":mid,"config_name":registry[mid]["name"],"Tier":tier,"n_seeds":int(g.seed.nunique())}
            for k in metrics:
                if k not in g.columns:continue
                v=pd.to_numeric(g[k],errors="coerce").to_numpy(float);v=v[np.isfinite(v)]
                if len(v):
                    r[k+"_mean"]=float(v.mean());r[k+"_std"]=float(v.std(ddof=1)) if len(v)>1 else 0.0
            if "threshold" in g.columns:
                v=pd.to_numeric(g.threshold,errors="coerce").dropna().to_numpy(float)
                if len(v):r["threshold_mean"]=float(v.mean());r["threshold_std"]=float(v.std(ddof=1)) if len(v)>1 else 0.0
            rows.append(r)
    return pd.DataFrame(rows)


def eval_scores(core, metric_cfg, labels, raw, score, threshold, starts, events):
    return core.controlled_metrics(labels,score,raw,float(threshold),starts,events,metric_cfg)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--project-root",default=None);ap.add_argument("--outdir",default=None)
    ap.add_argument("--cpu",action="store_true");ap.add_argument("--seeds",nargs="+",type=int,default=list(FORMAL_SEEDS))
    args=ap.parse_args();t0=time.perf_counter();sp=Path(__file__).resolve();root=resolve_root(sp,args.project_root)

    d01=root/"01_full_drc_V1_3";d02=root/"02_baselines_V1_0";d03=root/"03_ablations_V1_0";d09=root/"09_baseline_score_diagnostics_V1_0"
    p01=d01/"01_full_drc.py";p01eval=d01/"01_09_DRCNet_TrainFit_10Seed_EVAL.py";p02=d02/"02_baselines_V3.py";p03=d03/"03_ablations_V1_1.py";p09=d09/"09_05B_baseline_score_development.py"
    base=import_module("base01_for_03_09_eval",p01);helper01=import_module("helper01eval_for_03_09",p01eval)
    v3=import_module("v3_for_03_09_eval",p02);core=v3._import_core(p02);old03=import_module("old03_for_03_09_eval",p03);devhelper=import_module("devhelper_for_03_09_eval",p09)
    if tuple(old03.VARIANT_IDS)!=VARIANT_IDS:raise RuntimeError("03 variant registry changed")
    VariantDRCNet=old03.make_variant_model_class(base)

    lockp,_,auditp,_=core.find_protocol_files(root);lock=core.json_load(lockp);audit=core.json_load(auditp);b=core.build_boundaries(lock,audit)
    df=core.load_month(str(root/"730T.csv"),str(root/"730V.csv"));gross=core.gross_valid_mask(df)
    L=int(lock["history_guard_samples"]);H=int(lock["response_horizon_samples"])
    manifest,points,events,tiers=helper01.build_09(core,devhelper,df,b,gross,L,H)
    # build_09 has already hard-checked DEV_SHA; repeat for audit readability
    if helper01.DEV_SHA!=DEV_SHA:raise RuntimeError("09 benchmark SHA constant mismatch")
    dev_eval=np.asarray(points["DevEval"],np.int64)
    val_a=core.strict_model_points(gross,int(b["val_a_start"]),int(b["val_a_end"]),L,H)
    val_b=core.strict_model_points(gross,int(b["val_b_start"]),int(b["val_b_end"]),L,H)
    train_cut=int(b["train_fit_end"]);train_end=int(b["train_end"])
    if (train_cut,train_end)!=(13938,17423):raise RuntimeError("Train split changed")
    seeds=tuple(int(s) for s in args.seeds)
    if any(s not in FORMAL_SEEDS for s in seeds):raise ValueError("只允许正式 seeds")

    train_complete=load_json(d03/"outputs_09_trainfit_final"/"COMPLETE.json")
    if not bool(train_complete.get("formal_11variants_x_10seeds_complete")) and set(seeds)==set(FORMAL_SEEDS):
        raise RuntimeError("03 Train-fit 11 variants x 10 seeds 尚未完整训练")

    out=Path(args.outdir).expanduser().resolve() if args.outdir else d03/"outputs_09_trainfit_eval";out.mkdir(parents=True,exist_ok=True)
    registry={"FULL":{"name":"DRC-Net (Full)"},"A1":{"name":"Temperature-only"}}
    for vid in VARIANT_IDS:registry[vid]=old03.VARIANT_REGISTRY[vid]
    startup={
        "status":"PASS","script_version":SCRIPT_VERSION,"development_benchmark_sha256":DEV_SHA,
        "benchmark_fingerprint":helper01.BENCHMARK_FP,"protocol_fingerprint":helper01.PROTOCOL_FP,
        "train_fit_raw_region":[0,train_cut],"seeds":list(seeds),"configs":list(ALL_IDS),"registry":registry,
        "sources":{"01":str(p01),"01_eval_helper":str(p01eval),"03_variant_definitions":str(p03),"09_helper":str(p09)},
        "contract":{"training_performed":False,"checkpoint_modified":False,"benchmark_modified":False,"V8R_accessed":False,
                    "same_09_benchmark_for_all_configs":True,"same_ValA_ValB_threshold_protocol":True,"same_controlled_metrics":True}
    }
    dump_json(startup,out/"03_09_EVAL_STARTUP_AUDIT.json")
    device=torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    metric_cfg=core.Config();metric_cfg.history=L;metric_cfg.response_horizon=H;metric_cfg.anomaly_threshold_quantile=0.99
    rows=[]

    for seed in seeds:
        print("\n"+"="*100);print("03 09 EVAL seed=%d"%seed);print("="*100)
        refsd=d01/"outputs_09_trainfit_final"/("seed_%d"%seed);temp_pt=refsd/"thermal_trainfit_final.pt";full_pt=refsd/"drc_trainfit_final.pt"
        if not temp_pt.exists() or not full_pt.exists():raise FileNotFoundError("01 Train-fit ref missing seed=%d"%seed)
        cfg_full=base.strict_build_cfg_from_protocol(lock,audit,seed,out,root/"730T.csv",root/"730V.csv",bool(args.cpu))
        metric_cfg.controlled_min_overlap_fraction=float(cfg_full.controlled_min_overlap_fraction)
        clean_p=base.strict_prepare_data(df,cfg_full,scaler_fit_end=train_cut,logical_train_end=train_cut,logical_val_end=int(b["val_b_end"]))
        labels=core.window_labels_from_events(dev_eval,events,H,float(metric_cfg.controlled_min_overlap_fraction))

        # FULL
        full=base.load_drc_model(cfg_full,full_pt,device)
        va=helper01.infer_region(base,full,clean_p,val_a,cfg_full,device);vb=helper01.infer_region(base,full,clean_p,val_b,cfg_full,device)
        cal=base.strict_fit_score_calibration(va,vb,clean_p,cfg_full)
        for tier in TIERS:
            p2=helper01.prepared_with_trainfit_stats(base,clean_p,tiers[tier],cfg_full,train_cut,int(b["val_b_end"]))
            rr=helper01.infer_region(base,full,p2,dev_eval,cfg_full,device);raw=base.response_rmse_raw(rr["target"],rr["pred"],p2);score=cal.calibrator.transform(raw)
            met=eval_scores(core,metric_cfg,labels,raw,score,cal.threshold,dev_eval,events)
            row={"status":"PASS","Method":"FULL","MethodName":"DRC-Net (Full)","seed":seed,"Tier":tier,"threshold":float(cal.threshold),"checkpoint_sha256":sha256_file(full_pt)};row.update(met);rows.append(row)
        del full

        # A1 Temperature-only, same newly trained Train-fit thermal baseline
        temp=base.load_temperature_model(cfg_full,temp_pt,device)
        va=infer_temp(base,temp,clean_p,val_a,cfg_full,device);vb=infer_temp(base,temp,clean_p,val_b,cfg_full,device)
        cal=base.strict_fit_score_calibration(va,vb,clean_p,cfg_full)
        for tier in TIERS:
            p2=helper01.prepared_with_trainfit_stats(base,clean_p,tiers[tier],cfg_full,train_cut,int(b["val_b_end"]))
            rr=infer_temp(base,temp,p2,dev_eval,cfg_full,device);raw=base.response_rmse_raw(rr["target"],rr["pred"],p2);score=cal.calibrator.transform(raw)
            met=eval_scores(core,metric_cfg,labels,raw,score,cal.threshold,dev_eval,events)
            row={"status":"PASS","Method":"A1","MethodName":"Temperature-only","seed":seed,"Tier":tier,"threshold":float(cal.threshold),"checkpoint_sha256":sha256_file(temp_pt)};row.update(met);rows.append(row)
        del temp

        # A2-A6, V1-V6
        for vid in VARIANT_IDS:
            sd=d03/"outputs_09_trainfit_final"/vid/("seed_%d"%seed);pt=sd/"variant_trainfit_final.pt";done=sd/"TRAINING_COMPLETE.json"
            if not pt.exists() or not done.exists():raise FileNotFoundError("%s seed=%d Train-fit checkpoint missing"%(vid,seed))
            tr=load_json(done)
            if tr.get("status")!="COMPLETE" or tr.get("Train_select_used_for_weight_fitting") is not False:raise RuntimeError("%s seed=%d training audit failed"%(vid,seed))
            cfg=old03.configure_cfg(base,lock,audit,seed,sd,root/"730T.csv",root/"730V.csv",bool(args.cpu),vid)
            model=VariantDRCNet(cfg).to(device);saved=torch.load(str(pt),map_location=device);model.load_state_dict(saved["model_state"]);model.eval()
            va=helper01.infer_region(base,model,clean_p,val_a,cfg,device);vb=helper01.infer_region(base,model,clean_p,val_b,cfg,device);cal=base.strict_fit_score_calibration(va,vb,clean_p,cfg)
            for tier in TIERS:
                p2=helper01.prepared_with_trainfit_stats(base,clean_p,tiers[tier],cfg,train_cut,int(b["val_b_end"]))
                rr=helper01.infer_region(base,model,p2,dev_eval,cfg,device);raw=base.response_rmse_raw(rr["target"],rr["pred"],p2);score=cal.calibrator.transform(raw)
                met=eval_scores(core,metric_cfg,labels,raw,score,cal.threshold,dev_eval,events)
                row={"status":"PASS","Method":vid,"MethodName":registry[vid]["name"],"seed":seed,"Tier":tier,"threshold":float(cal.threshold),"checkpoint_sha256":sha256_file(pt)};row.update(met);rows.append(row)
                print("  %-4s %-8s F1=%.4f EventF1=%.4f"%(vid,tier,float(met.get("WindowF1",np.nan)),float(met.get("EventF1",np.nan))))
            del model
        if torch.cuda.is_available():torch.cuda.empty_cache()

    per=pd.DataFrame(rows);expected=len(seeds)*len(ALL_IDS)*len(TIERS)
    if len(per)!=expected:raise RuntimeError("eval rows %d != expected %d"%(len(per),expected))
    if per[["Method","seed","Tier"]].duplicated().any():raise RuntimeError("duplicate config-seed-tier rows")
    per_path=out/"03_09_ABLATIONS_PER_SEED_TIER.csv";per.to_csv(per_path,index=False,encoding="utf-8-sig")
    agg=aggregate(per,registry);agg_path=out/"03_09_ABLATIONS_AGGREGATE.csv";agg.to_csv(agg_path,index=False,encoding="utf-8-sig")
    core_ids=("FULL","A1","A2","A3","A4","A5","A6")
    repl_ids=("FULL","V1","V2","V3","V4","V5","V6")
    agg[agg.config_id.isin(core_ids)].to_csv(out/"03_09_CORE_ABLATION_TABLE.csv",index=False,encoding="utf-8-sig")
    agg[agg.config_id.isin(repl_ids)].to_csv(out/"03_09_REPLACEMENT_VARIANT_TABLE.csv",index=False,encoding="utf-8-sig")
    formal=set(seeds)==set(FORMAL_SEEDS)
    summary={"status":"COMPLETE","script_version":SCRIPT_VERSION,"development_benchmark_sha256":DEV_SHA,"train_fit_raw_region":[0,train_cut],
             "configs":list(ALL_IDS),"seeds":list(seeds),"n_rows":len(per),"formal_13configs_x_10seeds_x_3tiers_complete":bool(formal),
             "training_performed":False,"checkpoint_modified":False,"benchmark_modified":False,"V8R_accessed":False,
             "aggregate":agg.to_dict(orient="records"),"outputs":{"per_seed":str(per_path),"aggregate":str(agg_path),"core_table":str(out/"03_09_CORE_ABLATION_TABLE.csv"),"replacement_table":str(out/"03_09_REPLACEMENT_VARIANT_TABLE.csv")},
             "elapsed_seconds":float(time.perf_counter()-t0)}
    dump_json(summary,out/"03_09_ABLATIONS_SUMMARY.json")
    dump_json({"status":"COMPLETE","development_benchmark_sha256":DEV_SHA,"n_rows":len(per),"formal_complete":bool(formal),"training_performed":False,"benchmark_modified":False,"V8R_accessed":False,"summary":str(out/"03_09_ABLATIONS_SUMMARY.json")},out/"COMPLETE.json")
    print("\n03 09-system ablation evaluation COMPLETE")
    print("Output:",out)

if __name__=="__main__":main()
