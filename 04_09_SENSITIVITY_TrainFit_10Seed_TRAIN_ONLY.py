#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_09_SENSITIVITY_TrainFit_10Seed_TRAIN_ONLY.py


冻结网格：
lag_max: 30,45,60(default)
lag_step: 1,2(default),4
lambda_kernel_match: 0.25,0.50(default),1.00
beta: 0.20,0.35(default),0.70

放到当前04 sensitivity文件夹。默认输出 outputs_09_trainfit_final/
Python 3.8+
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import torch

SCRIPT_VERSION="04_09_SENSITIVITY_TRAINFIT_10SEED_TRAIN_ONLY_V1_0"
FORMAL_SEEDS=(42,2024,2025,2026,2027,2028,2029,2030,2031,2032)
TRAINABLE_CONFIG_IDS=("LMAX30","LMAX45","LSTEP1","LSTEP4","LK025","LK100","BETA020","BETA070")
DEV_SHA="e03cf3d0887c8188f527c3dfa711db83edfcef045d844b6eff626a888653e29a"
EXPECTED_CENTRAL={"lag_max":60,"lag_step":2,"lambda_kernel_match":0.50,"beta":0.35}
EXPECTED_GRID={
 "LMAX30":("lag_max",30),"LMAX45":("lag_max",45),
 "LSTEP1":("lag_step",1),"LSTEP4":("lag_step",4),
 "LK025":("lambda_kernel_match",0.25),"LK100":("lambda_kernel_match",1.00),
 "BETA020":("beta",0.20),"BETA070":("beta",0.70),
}

def sha256_file(p:Path)->str:
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()

def json_load(p:Path): return json.loads(p.read_text(encoding="utf-8"))
def _j(x):
 if isinstance(x,dict): return {str(k):_j(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [_j(v) for v in x]
 if isinstance(x,Path): return str(x)
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.integer): return int(x)
 if isinstance(x,np.floating):
  y=float(x); return y if np.isfinite(y) else None
 if isinstance(x,float): return x if np.isfinite(x) else None
 return x

def json_dump(obj,p:Path):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+".tmp")
 t.write_text(json.dumps(_j(obj),ensure_ascii=False,indent=2),encoding="utf-8");os.replace(str(t),str(p))

def import_module(name,path):
 spec=importlib.util.spec_from_file_location(name,str(path))
 if spec is None or spec.loader is None: raise ImportError(path)
 m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def find_original_04(d04:Path,this_file:Path)->Path:
 preferred=[d04/"04_sensitivity_V1_3.py",d04/"04_sensitivity_V1_2.py",d04/"04_sensitivity_V1_1.py",d04/"04_sensitivity.py"]
 for p in preferred:
  if p.exists() and p.resolve()!=this_file.resolve(): return p
 hits=sorted(p for p in d04.glob("04*sensitivity*.py") if p.resolve()!=this_file.resolve() and "09_SENSITIVITY" not in p.name.upper())
 if len(hits)==1: return hits[0]
 raise FileNotFoundError("找不到原04 sensitivity主代码，请保留原04_sensitivity_V1_3.py（或原版本）在同一目录。")

def resolve_root(sp:Path,explicit:Optional[str])->Path:
 root=Path(explicit).expanduser().resolve() if explicit else sp.parent.parent.resolve()
 req=[root/"730T.csv",root/"730V.csv",root/"01_full_drc_V1_3"/"01_full_drc.py",root/"01_full_drc_V1_3"/"outputs_09_trainfit_final"/"COMPLETE.json"]
 miss=[str(p) for p in req if not p.exists()]
 if miss: raise FileNotFoundError("缺少项目文件：\n- "+"\n- ".join(miss))
 return root

def verify_original_04(old04):
 for cid,(factor,value) in EXPECTED_GRID.items():
  if cid not in old04.CONFIG_REGISTRY: raise RuntimeError("原04缺少配置 %s"%cid)
  rec=old04.CONFIG_REGISTRY[cid]
  if str(rec.get("factor"))!=factor: raise RuntimeError("%s factor漂移"%cid)
  if abs(float(rec.get("value"))-float(value))>1e-12: raise RuntimeError("%s value漂移"%cid)
 if tuple(old04.TRAINABLE_CONFIG_IDS)!=TRAINABLE_CONFIG_IDS: raise RuntimeError("原04 trainable config集合发生变化")
 if dict(old04.CENTRAL_SETTINGS)!=EXPECTED_CENTRAL: raise RuntimeError("原04 central settings发生变化")

def load_new_01_artifacts(d01:Path,seed:int)->Dict[str,Any]:
 sd=d01/"outputs_09_trainfit_final"/("seed_%d"%seed);temp=sd/"thermal_trainfit_final.pt";drc=sd/"drc_trainfit_final.pt";done=sd/"TRAINING_COMPLETE.json"
 for p in (temp,drc,done):
  if not p.exists(): raise FileNotFoundError("新01 Train-fit artifact缺失: %s"%p)
 rec=json_load(done)
 if rec.get("status")!="COMPLETE" or rec.get("training_scope")!="Train-fit normal only" or rec.get("Train_select_used_for_weight_fitting") is not False:
  raise RuntimeError("新01 seed=%d训练审计不一致"%seed)
 return {"seed_dir":sd,"thermal":temp,"full_drc":drc,"record":rec}

def select_epoch(base,old04,df,cfg,device,seed_dir:Path,thermal_pt:Path,train_cut:int,train_end:int,force:bool)->Dict[str,Any]:
 sdir=seed_dir/"selection";sdir.mkdir(parents=True,exist_ok=True);out=sdir/"INTERNAL_SELECTION.json"
 if out.exists() and not force:
  rec=json_load(out)
  if rec.get("sensitivity_config_id")==cfg.sensitivity_config_id and [int(x) for x in rec.get("train_fit_raw_region",[])]==[0,train_cut] and [int(x) for x in rec.get("train_select_raw_region",[])]==[train_cut,train_end]: return rec
 base.seed_everything(int(cfg.seed))
 p=base.strict_prepare_data(df=df,cfg=cfg,scaler_fit_end=train_cut,logical_train_end=train_cut,logical_val_end=train_end)
 fit_starts=old04.sensitivity_region_starts(p,cfg,0,train_cut);sel_starts=old04.sensitivity_region_starts(p,cfg,train_cut,train_end)
 old04.assert_sensitivity_region_dependencies(fit_starts,0,train_cut,cfg,"Train-fit");old04.assert_sensitivity_region_dependencies(sel_starts,train_cut,train_end,cfg,"Train-select");old04.assert_sensitivity_disjoint(fit_starts,sel_starts,cfg,"Train-fit","Train-select")
 fit_loader=base.make_loader(p,fit_starts,cfg,shuffle=False);sel_loader=base.make_loader(p,sel_starts,cfg,shuffle=False)
 temp=base.load_temperature_model(cfg,thermal_pt,device);fit_temp=base.infer_temp_only(temp,fit_loader,device);sel_temp=base.infer_temp_only(temp,sel_loader,device)
 bank=base.fit_lag_evidence_bank(p,cfg,fit_starts,fit_temp);fit_ev=base.crossfit_train_direct_q(p,cfg,fit_starts,fit_temp,n_folds=5);sel_ev=bank.evaluate(p,sel_starts,sel_temp["pred"],sel_temp["target"],cfg)
 fit_q=base.build_q_lookup(len(p.raw),fit_starts,fit_ev["q_direct"]);sel_q=base.build_q_lookup(len(p.raw),sel_starts,sel_ev["q_direct"])
 model=base.DRCNet(cfg).to(device);model.load_temperature_baseline(temp,freeze=True)
 base.train_drc(model=model,train_loader=fit_loader,val_loader=sel_loader,device=device,cfg=cfg,outdir=sdir,train_q_lookup=fit_q,val_q_lookup=sel_q)
 saved=torch.load(str(sdir/"drc_best_model.pt"),map_location="cpu");epoch=int(saved["epoch"]);best_val=float(saved["best_val"])
 rec={"status":"COMPLETE","seed":int(cfg.seed),"sensitivity_config_id":str(cfg.sensitivity_config_id),"support_history_samples":int(old04.support_history_for_cfg(cfg)),"train_fit_raw_region":[0,train_cut],"train_select_raw_region":[train_cut,train_end],"train_fit_window_count":int(len(fit_starts)),"train_select_window_count":int(len(sel_starts)),"scaler_fit_end_exclusive":int(train_cut),"thermal_baseline_source":str(thermal_pt),"thermal_baseline_sha256":sha256_file(thermal_pt),"drc_selected_epoch":epoch,"drc_best_selection_loss":best_val,"reference_lag_train_fit_min":int(bank.reference_lag),"q_crossfit_purge_radius_samples":int(fit_ev["purge_radius"][0]),"actual_model_history_samples":int(max(cfg.thermal_context,cfg.lag_max+cfg.driver_context)),"Train_select_used_for_weight_fitting":False,"09_anomaly_labels_used":False,"V8R_accessed":False}
 json_dump(rec,out);del model,temp
 if torch.cuda.is_available(): torch.cuda.empty_cache()
 return rec

def final_train_trainfit(base,old04,df,cfg,device,seed_dir:Path,thermal_pt:Path,train_cut:int,train_end:int,selected:Dict[str,Any],source_04_sha:str,force:bool)->Dict[str,Any]:
 done=seed_dir/"TRAINING_COMPLETE.json";ckpt=seed_dir/"drc_sensitivity_trainfit_final.pt"
 if done.exists() and ckpt.exists() and not force:
  rec=json_load(done)
  if rec.get("status")=="COMPLETE" and rec.get("sensitivity_config_id")==cfg.sensitivity_config_id and [int(x) for x in rec.get("train_fit_raw_region",[])]==[0,train_cut] and int(rec.get("drc_selected_epoch",-1))==int(selected["drc_selected_epoch"]) and rec.get("checkpoint_sha256")==sha256_file(ckpt): return rec
 p=base.strict_prepare_data(df=df,cfg=cfg,scaler_fit_end=train_cut,logical_train_end=train_cut,logical_val_end=train_end)
 starts=old04.sensitivity_region_starts(p,cfg,0,train_cut);old04.assert_sensitivity_region_dependencies(starts,0,train_cut,cfg,"Final Train-fit");loader=base.make_loader(p,starts,cfg,shuffle=False)
 temp=base.load_temperature_model(cfg,thermal_pt,device);tr_temp=base.infer_temp_only(temp,loader,device);q_ev=base.crossfit_train_direct_q(p,cfg,starts,tr_temp,n_folds=5);q_lookup=base.build_q_lookup(len(p.raw),starts,q_ev["q_direct"])
 base.seed_everything(int(cfg.seed));model=base.DRCNet(cfg).to(device);model.load_temperature_baseline(temp,freeze=True)
 t0=time.time();hist=base.strict_train_drc_fixed_epochs(model=model,train_loader=loader,device=device,cfg=cfg,epochs=int(selected["drc_selected_epoch"]),train_q_lookup=q_lookup);seconds=float(time.time()-t0)
 hist.to_csv(seed_dir/"drc_sensitivity_trainfit_history.csv",index=False,encoding="utf-8-sig")
 torch.save({"role":"04_09_trainfit_sensitivity","model_state":{k:v.detach().cpu() for k,v in model.state_dict().items()},"sensitivity_config_id":str(cfg.sensitivity_config_id),"seed":int(cfg.seed),"selected_epoch":int(selected["drc_selected_epoch"]),"train_fit_raw_region":[0,train_cut],"source_04_sha256":source_04_sha},str(ckpt))
 clone=base.DRCNet(cfg).to(device);saved=torch.load(str(ckpt),map_location=device);clone.load_state_dict(saved["model_state"]);clone.eval();model.eval();thermal,driver,_,_=next(iter(loader));thermal=thermal[:8].to(device);driver=driver[:8].to(device)
 with torch.no_grad(): y1=model(thermal,driver,target=None)["pred"];y2=clone(thermal,driver,target=None)["pred"]
 reload_err=float(torch.max(torch.abs(y1-y2)).cpu());arch=old04.architecture_check(base,model,temp,loader,device,cfg)
 if reload_err>1e-6 or not bool(arch.get("pass")): raise RuntimeError("%s seed=%d checkpoint/architecture check failed"%(cfg.sensitivity_config_id,cfg.seed))
 rec={"status":"COMPLETE","script_version":SCRIPT_VERSION,"seed":int(cfg.seed),"sensitivity_config_id":str(cfg.sensitivity_config_id),"config_name":old04.CONFIG_REGISTRY[str(cfg.sensitivity_config_id)]["name"],"factor":old04.CONFIG_REGISTRY[str(cfg.sensitivity_config_id)]["factor"],"factor_value":old04.CONFIG_REGISTRY[str(cfg.sensitivity_config_id)]["value"],"settings":{"lag_max":int(cfg.lag_max),"lag_step":int(cfg.lag_step),"lambda_kernel_match":float(cfg.lambda_kernel_match),"beta":float(cfg.beta),"support_history_samples":int(old04.support_history_for_cfg(cfg))},"train_fit_raw_region":[0,train_cut],"train_fit_window_count":int(len(starts)),"scaler_fit_source":"Train-fit normal only","thermal_baseline_source":str(thermal_pt),"thermal_baseline_sha256":sha256_file(thermal_pt),"drc_selected_epoch":int(selected["drc_selected_epoch"]),"drc_training_seconds":seconds,"auxiliary_q_source":"recomputed from Train-fit normal only for this sensitivity config","reference_lag_train_fit_min":int(q_ev["reference_lag"][0]),"q_crossfit_purge_radius_samples":int(q_ev["purge_radius"][0]),"checkpoint":str(ckpt),"checkpoint_sha256":sha256_file(ckpt),"checkpoint_reload_max_abs_error":reload_err,"architecture_integrity":arch,"Train_select_used_for_weight_fitting":False,"ValA_used_for_weight_fitting":False,"ValB_used_for_weight_fitting":False,"09_anomaly_labels_used_for_training":False,"V8R_accessed":False}
 json_dump(rec,done);del model,clone,temp
 if torch.cuda.is_available(): torch.cuda.empty_cache()
 return rec

def parse_args():
 p=argparse.ArgumentParser();p.add_argument("--project-root",default=None);p.add_argument("--outdir",default=None);p.add_argument("--configs",nargs="+",default=list(TRAINABLE_CONFIG_IDS),choices=list(TRAINABLE_CONFIG_IDS));p.add_argument("--seeds",nargs="+",type=int,default=list(FORMAL_SEEDS));p.add_argument("--cpu",action="store_true");p.add_argument("--audit-only",action="store_true");p.add_argument("--force-retrain",action="store_true");return p.parse_args()

def main():
 args=parse_args();t_all=time.perf_counter();sp=Path(__file__).resolve();root=resolve_root(sp,args.project_root);d01=root/"01_full_drc_V1_3";d04=sp.parent;p01=d01/"01_full_drc.py";p04=find_original_04(d04,sp)
 base=import_module("drc01_for_04_09_train",p01);old04=import_module("old04_for_04_09_train",p04);verify_original_04(old04)
 t_csv=root/"730T.csv";v_csv=root/"730V.csv";lockp,manifestp,auditp=base.strict_find_protocol_files(root,None);lock,manifest,audit,fingerprint=base.strict_verify_protocol(root,t_csv,v_csv,lockp,manifestp,auditp)
 train_end=int(lock["train_end_exclusive"]);train_cut=int(audit["future_training_code_contract"]["internal_model_selection"]["selection_raw_region"][0])
 if (train_cut,train_end)!=(13938,17423): raise RuntimeError("Train-fit/Train-select boundary changed")
 seeds=tuple(int(x) for x in args.seeds);configs=tuple(str(x) for x in args.configs)
 if any(s not in FORMAL_SEEDS for s in seeds): raise ValueError("只允许正式10 seeds")
 outroot=Path(args.outdir).expanduser().resolve() if args.outdir else d04/"outputs_09_trainfit_final";outroot.mkdir(parents=True,exist_ok=True);source_04_sha=sha256_file(p04);src01={str(seed):load_new_01_artifacts(d01,seed) for seed in seeds}
 central_cfg=old04.configure_cfg(base,lock,audit,42,outroot/"_audit",t_csv,v_csv,bool(args.cpu),"BASE");actual={"lag_max":int(central_cfg.lag_max),"lag_step":int(central_cfg.lag_step),"lambda_kernel_match":float(central_cfg.lambda_kernel_match),"beta":float(central_cfg.beta)}
 if actual!=EXPECTED_CENTRAL: raise RuntimeError("当前FULL默认点与冻结04 central不一致: %r"%actual)
 audit_rec={"status":"PASS","script_version":SCRIPT_VERSION,"development_benchmark_sha256_for_later_evaluation":DEV_SHA,"source_01":str(p01),"source_01_sha256":sha256_file(p01),"source_original_04":str(p04),"source_original_04_sha256":source_04_sha,"train_fit_raw_region":[0,train_cut],"train_select_raw_region":[train_cut,train_end],"seeds":list(seeds),"configs":list(configs),"central_settings":EXPECTED_CENTRAL,"factor_curves":old04.FACTOR_CURVES,"config_registry":{k:old04.CONFIG_REGISTRY[k] for k in ("BASE",)+TRAINABLE_CONFIG_IDS},"contract":{"sensitivity_grid_reused_from_original_04":True,"only_one_factor_changes_at_a_time":True,"BASE_retrained_here":False,"BASE_source":"01 outputs_09_trainfit_final","final_sensitivity_weights_fit_on_Train_fit_only":True,"final_scaler_fit_on_Train_fit_only":True,"thermal_baseline_source":"01 Train-fit-only thermal baseline","auxiliary_q_recomputed_on_Train_fit_only_per_config":True,"Train_select_used_only_for_epoch_selection":True,"09_anomaly_labels_used_for_training":False,"V8R_accessed":False}}
 json_dump(audit_rec,outroot/"04_09_TRAINING_STARTUP_AUDIT.json");print("04 09-system sensitivity training audit: PASS");print("Original 04 definitions:",p04);print("Train-fit: [0,%d) | Train-select: [%d,%d)"%(train_cut,train_cut,train_end));print("Configs:",configs)
 if args.audit_only:return
 device=torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda");df=base.load_month(str(t_csv),str(v_csv));completed=[]
 for cid in configs:
  print("\n"+"="*96);print("CONFIG %s | %s"%(cid,old04.CONFIG_REGISTRY[cid]["name"]));print("="*96)
  for seed in seeds:
   print("\n[%s] seed=%d"%(cid,seed),flush=True);sd=outroot/cid/("seed_%d"%seed);sd.mkdir(parents=True,exist_ok=True);cfg=old04.configure_cfg(base,lock,audit,seed,sd,t_csv,v_csv,bool(args.cpu),cid)
   if int(old04.support_history_for_cfg(cfg))!=90: raise RuntimeError("%s support history不再是固定90"%cid)
   thermal_pt=Path(src01[str(seed)]["thermal"]);selected=select_epoch(base,old04,df,cfg,device,sd,thermal_pt,train_cut,train_end,bool(args.force_retrain));rec=final_train_trainfit(base,old04,df,cfg,device,sd,thermal_pt,train_cut,train_end,selected,source_04_sha,bool(args.force_retrain))
   completed.append({"config_id":cid,"seed":seed,"selected_epoch":int(selected["drc_selected_epoch"]),"checkpoint":rec["checkpoint"],"checkpoint_sha256":rec["checkpoint_sha256"]});json_dump({"status":"PARTIAL","script_version":SCRIPT_VERSION,"completed":completed},outroot/"04_09_TRAINING_PARTIAL.json")
 formal=set(configs)==set(TRAINABLE_CONFIG_IDS) and set(seeds)==set(FORMAL_SEEDS);manifest_out={"status":"COMPLETE","script_version":SCRIPT_VERSION,"development_benchmark_sha256_for_later_evaluation":DEV_SHA,"train_fit_raw_region":[0,train_cut],"train_select_raw_region":[train_cut,train_end],"configs":list(configs),"seeds":list(seeds),"n_config_seed_pairs":len(completed),"formal_8configs_x_10seeds_complete":bool(formal),"training_scope":"Train-fit normal only","V8R_accessed":False,"completed":completed,"elapsed_seconds":float(time.perf_counter()-t_all)}
 json_dump(manifest_out,outroot/"TRAINING_MANIFEST.json");json_dump({"status":"COMPLETE","formal_8configs_x_10seeds_complete":bool(formal),"n_config_seed_pairs":len(completed),"training_scope":"Train-fit normal only","V8R_accessed":False,"manifest":str(outroot/"TRAINING_MANIFEST.json")},outroot/"COMPLETE.json");print("\n04 Train-fit-only sensitivity training COMPLETE");print("Output:",outroot)

if __name__=="__main__": main()
