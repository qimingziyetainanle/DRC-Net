#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_09_SENSITIVITY_10Seed_EVAL.py

评价已经按Train-fit-only重新训练的04敏感性模型。
与当前01/02/03一致：
- BASE读取新01 FULL Train-fit-only checkpoint；
- 8个敏感性配置读取outputs_09_trainfit_final新checkpoint；
- 全部使用同一冻结09 Easy/Moderate/Hard benchmark；
- 同一Val-A empirical-tail -> Val-B Q0.99；
- 同一controlled_metrics；
- 10 seeds；
- 不训练、不修改checkpoint、不访问V8-R。

放到当前04 sensitivity文件夹。默认输出 outputs_09_trainfit_eval/
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

SCRIPT_VERSION="04_09_SENSITIVITY_10SEED_EVAL_V1_0"
FORMAL_SEEDS=(42,2024,2025,2026,2027,2028,2029,2030,2031,2032)
TRAINABLE_CONFIG_IDS=("LMAX30","LMAX45","LSTEP1","LSTEP4","LK025","LK100","BETA020","BETA070")
ALL_CONFIG_IDS=("BASE",)+TRAINABLE_CONFIG_IDS
TIERS=("Easy","Moderate","Hard")
DEV_SHA="e03cf3d0887c8188f527c3dfa711db83edfcef045d844b6eff626a888653e29a"
EXPECTED_GRID={"lag_max":[(30,"LMAX30"),(45,"LMAX45"),(60,"BASE")],"lag_step":[(1,"LSTEP1"),(2,"BASE"),(4,"LSTEP4")],"lambda_kernel_match":[(0.25,"LK025"),(0.50,"BASE"),(1.00,"LK100")],"beta":[(0.20,"BETA020"),(0.35,"BASE"),(0.70,"BETA070")]}

def sha256_file(p:Path)->str:
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
def load_json(p:Path): return json.loads(p.read_text(encoding="utf-8"))
def _j(x):
 if isinstance(x,dict): return {str(k):_j(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [_j(v) for v in x]
 if isinstance(x,Path): return str(x)
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.integer): return int(x)
 if isinstance(x,np.floating):
  y=float(x);return y if np.isfinite(y) else None
 if isinstance(x,float): return x if np.isfinite(x) else None
 return x
def dump_json(obj,p:Path):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(_j(obj),ensure_ascii=False,indent=2),encoding="utf-8");os.replace(str(t),str(p))
def import_module(name,path):
 spec=importlib.util.spec_from_file_location(name,str(path))
 if spec is None or spec.loader is None: raise ImportError(path)
 m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def find_original_04(d04:Path,this_file:Path)->Path:
 preferred=[d04/"04_sensitivity_V1_3.py",d04/"04_sensitivity_V1_2.py",d04/"04_sensitivity_V1_1.py",d04/"04_sensitivity.py"]
 for p in preferred:
  if p.exists() and p.resolve()!=this_file.resolve(): return p
 hits=sorted(p for p in d04.glob("04*sensitivity*.py") if p.resolve()!=this_file.resolve() and "09_SENSITIVITY" not in p.name.upper())
 if len(hits)==1:return hits[0]
 raise FileNotFoundError("找不到原04 sensitivity主代码")

def resolve_root(sp,explicit):
 root=Path(explicit).expanduser().resolve() if explicit else sp.parent.parent.resolve()
 req=[root/"730T.csv",root/"730V.csv",root/"01_full_drc_V1_3"/"01_full_drc.py",root/"01_full_drc_V1_3"/"01_09_DRCNet_TrainFit_10Seed_EVAL.py",root/"02_baselines_V1_0"/"02_baselines_V3.py",root/"09_baseline_score_diagnostics_V1_0"/"09_05B_baseline_score_development.py",sp.parent/"outputs_09_trainfit_final"/"COMPLETE.json"]
 miss=[str(p) for p in req if not p.exists()]
 if miss:raise FileNotFoundError("缺少项目文件：\n- "+"\n- ".join(miss))
 return root

def aggregate(per,old04):
 metrics=["WindowPrecision","WindowRecall","WindowF1","WindowFAR","WindowMDR","PRAUC","ROCAUC","EventPrecision","EventRecall","EventF1","MeanDetectionDelay_min","MedianDetectionDelay_min","FalseAlarmEvents","FalseAlarmEventsPerDay"]
 rows=[]
 for cid in ALL_CONFIG_IDS:
  for tier in TIERS:
   g=per[(per.ConfigID==cid)&(per.Tier==tier)];r={"config_id":cid,"config_name":old04.CONFIG_REGISTRY[cid]["name"],"factor":old04.CONFIG_REGISTRY[cid]["factor"],"factor_value":old04.CONFIG_REGISTRY[cid]["value"],"Tier":tier,"n_seeds":int(g.seed.nunique())}
   for k in metrics:
    if k not in g.columns:continue
    v=pd.to_numeric(g[k],errors="coerce").to_numpy(float);v=v[np.isfinite(v)]
    if len(v):r[k+"_mean"]=float(v.mean());r[k+"_std"]=float(v.std(ddof=1)) if len(v)>1 else 0.0
   if "threshold" in g.columns:
    v=pd.to_numeric(g.threshold,errors="coerce").dropna().to_numpy(float)
    if len(v):r["threshold_mean"]=float(v.mean());r["threshold_std"]=float(v.std(ddof=1)) if len(v)>1 else 0.0
   rows.append(r)
 return pd.DataFrame(rows)

def build_factor_curves(per,old04):
 rows=[]
 for factor,points in EXPECTED_GRID.items():
  for value,cid in points:
   for tier in TIERS:
    g=per[(per.ConfigID==cid)&(per.Tier==tier)]
    if g.empty:continue
    r={"factor":factor,"value":value,"config_id":cid,"config_name":old04.CONFIG_REGISTRY[cid]["name"],"is_central":bool(cid=="BASE"),"Tier":tier,"n_seeds":int(g.seed.nunique())}
    for m in ("WindowF1","PRAUC","EventF1","WindowFAR","ROCAUC"):
     v=pd.to_numeric(g[m],errors="coerce").to_numpy(float);v=v[np.isfinite(v)]
     if len(v):r[m+"_mean"]=float(v.mean());r[m+"_std"]=float(v.std(ddof=1)) if len(v)>1 else 0.0
    rows.append(r)
   g=per[per.ConfigID==cid];seed_means=[]
   for seed,sg in g.groupby("seed"):
    rr={"seed":int(seed)}
    for m in ("WindowF1","PRAUC","EventF1","WindowFAR","ROCAUC"):
     vals=pd.to_numeric(sg[m],errors="coerce").dropna().to_numpy(float);rr[m]=float(vals.mean()) if len(vals) else np.nan
    seed_means.append(rr)
   sdf=pd.DataFrame(seed_means);r={"factor":factor,"value":value,"config_id":cid,"config_name":old04.CONFIG_REGISTRY[cid]["name"],"is_central":bool(cid=="BASE"),"Tier":"All3Mean","n_seeds":int(sdf.seed.nunique())}
   for m in ("WindowF1","PRAUC","EventF1","WindowFAR","ROCAUC"):
    v=pd.to_numeric(sdf[m],errors="coerce").to_numpy(float);v=v[np.isfinite(v)]
    if len(v):r[m+"_mean"]=float(v.mean());r[m+"_std"]=float(v.std(ddof=1)) if len(v)>1 else 0.0
   rows.append(r)
 return pd.DataFrame(rows)

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",default=None);ap.add_argument("--outdir",default=None);ap.add_argument("--cpu",action="store_true");ap.add_argument("--seeds",nargs="+",type=int,default=list(FORMAL_SEEDS));args=ap.parse_args();t0=time.perf_counter();sp=Path(__file__).resolve();root=resolve_root(sp,args.project_root)
 d01=root/"01_full_drc_V1_3";d02=root/"02_baselines_V1_0";d09=root/"09_baseline_score_diagnostics_V1_0";d04=sp.parent;p01=d01/"01_full_drc.py";p01eval=d01/"01_09_DRCNet_TrainFit_10Seed_EVAL.py";p02=d02/"02_baselines_V3.py";p09=d09/"09_05B_baseline_score_development.py";p04=find_original_04(d04,sp)
 base=import_module("base01_for_04_09_eval",p01);helper01=import_module("helper01eval_for_04_09",p01eval);v3=import_module("v3_for_04_09_eval",p02);core=v3._import_core(p02);devhelper=import_module("devhelper_for_04_09_eval",p09);old04=import_module("old04_for_04_09_eval",p04)
 if tuple(old04.TRAINABLE_CONFIG_IDS)!=TRAINABLE_CONFIG_IDS:raise RuntimeError("04 sensitivity grid changed")
 lockp,_,auditp,_=core.find_protocol_files(root);lock=core.json_load(lockp);audit=core.json_load(auditp);b=core.build_boundaries(lock,audit);df=core.load_month(str(root/"730T.csv"),str(root/"730V.csv"));gross=core.gross_valid_mask(df);L=int(lock["history_guard_samples"]);H=int(lock["response_horizon_samples"])
 manifest,points,events,tiers=helper01.build_09(core,devhelper,df,b,gross,L,H)
 if helper01.DEV_SHA!=DEV_SHA:raise RuntimeError("09 benchmark SHA constant mismatch")
 dev_eval=np.asarray(points["DevEval"],np.int64);val_a=core.strict_model_points(gross,int(b["val_a_start"]),int(b["val_a_end"]),L,H);val_b=core.strict_model_points(gross,int(b["val_b_start"]),int(b["val_b_end"]),L,H);train_cut=int(b["train_fit_end"]);train_end=int(b["train_end"])
 if (train_cut,train_end)!=(13938,17423):raise RuntimeError("Train split changed")
 seeds=tuple(int(s) for s in args.seeds)
 if any(s not in FORMAL_SEEDS for s in seeds):raise ValueError("只允许正式seeds")
 trdone=load_json(d04/"outputs_09_trainfit_final"/"COMPLETE.json")
 if set(seeds)==set(FORMAL_SEEDS) and not bool(trdone.get("formal_8configs_x_10seeds_complete")):raise RuntimeError("04 Train-fit 8 configs x 10 seeds尚未完整训练")
 out=Path(args.outdir).expanduser().resolve() if args.outdir else d04/"outputs_09_trainfit_eval";out.mkdir(parents=True,exist_ok=True)
 startup={"status":"PASS","script_version":SCRIPT_VERSION,"development_benchmark_sha256":DEV_SHA,"benchmark_fingerprint":helper01.BENCHMARK_FP,"protocol_fingerprint":helper01.PROTOCOL_FP,"train_fit_raw_region":[0,train_cut],"seeds":list(seeds),"configs":list(ALL_CONFIG_IDS),"central_settings":old04.CENTRAL_SETTINGS,"factor_curves":old04.FACTOR_CURVES,"sources":{"01":str(p01),"01_eval_helper":str(p01eval),"original_04":str(p04),"09_helper":str(p09)},"contract":{"training_performed":False,"checkpoint_modified":False,"benchmark_modified":False,"V8R_accessed":False,"same_09_benchmark_for_all_configs":True,"same_ValA_ValB_threshold_protocol":True,"same_controlled_metrics":True,"BASE_source":"01 outputs_09_trainfit_final","new_configs_source":"04 outputs_09_trainfit_final"}}
 dump_json(startup,out/"04_09_EVAL_STARTUP_AUDIT.json");device=torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda");metric_cfg=core.Config();metric_cfg.history=L;metric_cfg.response_horizon=H;metric_cfg.anomaly_threshold_quantile=0.99;rows=[]
 for seed in seeds:
  print("\n"+"="*100);print("04 09 EVAL seed=%d"%seed);print("="*100)
  for cid in ALL_CONFIG_IDS:
   cfg=old04.configure_cfg(base,lock,audit,seed,out,root/"730T.csv",root/"730V.csv",bool(args.cpu),cid)
   if int(old04.support_history_for_cfg(cfg))!=90:raise RuntimeError("%s support history changed"%cid)
   metric_cfg.controlled_min_overlap_fraction=float(cfg.controlled_min_overlap_fraction);clean_p=base.strict_prepare_data(df,cfg,scaler_fit_end=train_cut,logical_train_end=train_cut,logical_val_end=int(b["val_b_end"]));labels=core.window_labels_from_events(dev_eval,events,H,float(metric_cfg.controlled_min_overlap_fraction))
   if cid=="BASE":
    pt=d01/"outputs_09_trainfit_final"/("seed_%d"%seed)/"drc_trainfit_final.pt"
    if not pt.exists():raise FileNotFoundError("BASE checkpoint missing: %s"%pt)
    model=base.load_drc_model(cfg,pt,device)
   else:
    sd=d04/"outputs_09_trainfit_final"/cid/("seed_%d"%seed);pt=sd/"drc_sensitivity_trainfit_final.pt";done=sd/"TRAINING_COMPLETE.json"
    if not pt.exists() or not done.exists():raise FileNotFoundError("%s seed=%d Train-fit checkpoint missing"%(cid,seed))
    tr=load_json(done)
    if tr.get("status")!="COMPLETE" or tr.get("Train_select_used_for_weight_fitting") is not False:raise RuntimeError("%s seed=%d training audit failed"%(cid,seed))
    model=base.DRCNet(cfg).to(device);saved=torch.load(str(pt),map_location=device);model.load_state_dict(saved["model_state"]);model.eval()
   va=helper01.infer_region(base,model,clean_p,val_a,cfg,device);vb=helper01.infer_region(base,model,clean_p,val_b,cfg,device);cal=base.strict_fit_score_calibration(va,vb,clean_p,cfg)
   for tier in TIERS:
    p2=helper01.prepared_with_trainfit_stats(base,clean_p,tiers[tier],cfg,train_cut,int(b["val_b_end"]));rr=helper01.infer_region(base,model,p2,dev_eval,cfg,device);raw=base.response_rmse_raw(rr["target"],rr["pred"],p2);score=cal.calibrator.transform(raw);met=core.controlled_metrics(labels,score,raw,float(cal.threshold),dev_eval,events,metric_cfg)
    row={"status":"PASS","ConfigID":cid,"ConfigName":old04.CONFIG_REGISTRY[cid]["name"],"factor":old04.CONFIG_REGISTRY[cid]["factor"],"factor_value":old04.CONFIG_REGISTRY[cid]["value"],"seed":seed,"Tier":tier,"threshold":float(cal.threshold),"checkpoint_sha256":sha256_file(pt),"development_benchmark_sha256":DEV_SHA};row.update(met);rows.append(row)
    print("  %-8s %-8s F1=%.4f EventF1=%.4f PRAUC=%.4f"%(cid,tier,float(met.get("WindowF1",np.nan)),float(met.get("EventF1",np.nan)),float(met.get("PRAUC",np.nan))))
   del model
  if torch.cuda.is_available():torch.cuda.empty_cache()
 per=pd.DataFrame(rows);expected=len(seeds)*len(ALL_CONFIG_IDS)*len(TIERS)
 if len(per)!=expected:raise RuntimeError("eval rows %d != expected %d"%(len(per),expected))
 if per[["ConfigID","seed","Tier"]].duplicated().any():raise RuntimeError("duplicate config-seed-tier rows")
 per_path=out/"04_09_SENSITIVITY_PER_SEED_TIER.csv";per.to_csv(per_path,index=False,encoding="utf-8-sig");agg=aggregate(per,old04);agg_path=out/"04_09_SENSITIVITY_AGGREGATE.csv";agg.to_csv(agg_path,index=False,encoding="utf-8-sig");curves=build_factor_curves(per,old04);curve_path=out/"04_09_FACTOR_CURVES.csv";curves.to_csv(curve_path,index=False,encoding="utf-8-sig");formal=set(seeds)==set(FORMAL_SEEDS)
 summary={"status":"COMPLETE","script_version":SCRIPT_VERSION,"development_benchmark_sha256":DEV_SHA,"train_fit_raw_region":[0,train_cut],"configs":list(ALL_CONFIG_IDS),"seeds":list(seeds),"n_rows":len(per),"formal_9configs_x_10seeds_x_3tiers_complete":bool(formal),"training_performed":False,"checkpoint_modified":False,"benchmark_modified":False,"V8R_accessed":False,"central_settings":old04.CENTRAL_SETTINGS,"factor_curves":old04.FACTOR_CURVES,"aggregate":agg.to_dict(orient="records"),"outputs":{"per_seed":str(per_path),"aggregate":str(agg_path),"factor_curves":str(curve_path)},"elapsed_seconds":float(time.perf_counter()-t0)}
 dump_json(summary,out/"04_09_SENSITIVITY_SUMMARY.json");dump_json({"status":"COMPLETE","development_benchmark_sha256":DEV_SHA,"n_rows":len(per),"formal_complete":bool(formal),"training_performed":False,"benchmark_modified":False,"V8R_accessed":False,"summary":str(out/"04_09_SENSITIVITY_SUMMARY.json")},out/"COMPLETE.json");print("\n04 09-system sensitivity evaluation COMPLETE");print("Output:",out)
if __name__=="__main__":main()
