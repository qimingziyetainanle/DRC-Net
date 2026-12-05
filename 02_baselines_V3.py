#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_baselines_V3.py

Train-only third-generation baseline suite for the frozen V8-R benchmark.

This file trains NEW baselines into ./outputs. It never evaluates V8-R and it
never reads Test. Formal V8-R evaluation must be done later by a separate
02_V8 inference-only V3 script.

Methods:
  AE, LSTM-AE, InterFusion, AnomalyTransformer, GANF,
  MTGFlow, MEMTO, SARAD, CATCH, MSHTrans

Frozen V8-R identity (checked against completed 01 V8 only):
  benchmark: 0553ed4c091a08f63264d49484f1c54f049724c288e9f3d67821e398691fffe2
  protocol : 8cf622f765d81badfb985b9cf7aec64e7bf074935a4745d5fddd36e61314ce37

ALL 10 baseline checkpoints are trained from scratch. Old baseline checkpoints are never loaded, and old baseline model classes are not reused. The original 02_baselines.py is imported only for the already-audited data/protocol/split helper functions.

No expected V8 metric/rank is embedded. Score-health checks use only normal
Validation-A/B and only reject NaN/Inf or constant score implementations.
"""
from __future__ import annotations

import argparse, importlib.util, json, math, os, random, shutil, sys, time, hashlib
from pathlib import Path
from typing import Any, Dict, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True

SCRIPT_VERSION="02_BASELINES_V3_V8R_TRAIN_ONLY_V1_0"
V8R_BENCHMARK_FINGERPRINT="0553ed4c091a08f63264d49484f1c54f049724c288e9f3d67821e398691fffe2"
V8R_PROTOCOL_FINGERPRINT="8cf622f765d81badfb985b9cf7aec64e7bf074935a4745d5fddd36e61314ce37"
SEEDS=(42,2024,2025,2026,2027,2028,2029,2030,2031,2032)
METHODS=("AE","LSTM-AE","InterFusion","AnomalyTransformer","GANF","MTGFlow","MEMTO","SARAD","CATCH","MSHTrans")
METHOD_REGISTRY={
 "AE":{"year":None,"category":"Reconstruction","architecture_version":"AE_V3_CONV","fidelity":"fresh temporal-convolutional autoencoder baseline"},
 "LSTM-AE":{"year":None,"category":"Reconstruction/recurrent","architecture_version":"LSTMAE_V3_SEQ","fidelity":"fresh sequence LSTM/GRU autoencoder baseline"},
 "InterFusion":{"year":2021,"category":"Hierarchical probabilistic","architecture_version":"INTERFUSION_V3_HVAE","fidelity":"fresh hierarchical inter-metric/temporal VAE; old InterFusion model/checkpoint not reused"},
 "AnomalyTransformer":{"year":2022,"category":"Association discrepancy","architecture_version":"ANOMALY_TRANSFORMER_V3","fidelity":"fresh anomaly-attention Transformer"},
 "GANF":{"year":2022,"category":"Graph/flow","architecture_version":"GANF_V3_STATIC_GRAPH_FLOW","fidelity":"fresh static graph-conditioned RealNVP"},
 "MTGFlow":{"year":2023,"category":"Dynamic graph/flow","architecture_version":"MTGFLOW_V3_DYNAMIC_GRAPH_FLOW","fidelity":"fresh dynamic graph-conditioned RealNVP"},
 "MEMTO":{"year":2023,"category":"Memory Transformer","architecture_version":"MEMTO_V3_MEMORY_BANK","fidelity":"fresh memory-guided Transformer with TRAIN-only KMeans memory"},
 "SARAD":{"year":2024,"category":"Spatial association","architecture_version":"SARAD_V3_SPATIAL_ASSOC","fidelity":"fresh spatial-association Transformer with TRAIN-only relation prototype"},
 "CATCH":{"year":2025,"category":"Frequency/channel-aware","architecture_version":"CATCH_V3_FREQ_CHANNEL","fidelity":"fresh frequency-patch/channel-fusion network; old CATCH model/checkpoint not reused"},
 "MSHTrans":{"year":2025,"category":"Multi-scale hypergraph","architecture_version":"MSHTRANS_V3_MULTI_SCALE_HG","fidelity":"fresh decomposition + multi-scale hypergraph Transformer"},
}

def _import_core(script_path:Path):
    p=script_path.parent/"02_baselines.py"
    if not p.exists(): raise FileNotFoundError("Keep original 02_baselines.py beside V3: %s"%p)
    spec=importlib.util.spec_from_file_location("_v1core",str(p)); m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m; spec.loader.exec_module(m); return m

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    try: torch.use_deterministic_algorithms(True,warn_only=True)
    except Exception: pass

def loader(arrs,batch,shuffle,seed):
    ds=TensorDataset(*[torch.from_numpy(np.asarray(a,np.float32)) for a in arrs]); g=torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,drop_last=False,generator=g if shuffle else None)

def safe_json(x):
    if isinstance(x,dict): return {str(k):safe_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [safe_json(v) for v in x]
    if isinstance(x,Path): return str(x)
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.integer): return int(x)
    if isinstance(x,np.floating):
        v=float(x); return v if np.isfinite(v) else None
    if isinstance(x,float): return x if np.isfinite(x) else None
    return x

def dump(x,p):
    p.parent.mkdir(parents=True,exist_ok=True); q=p.with_suffix(p.suffix+".tmp")
    q.write_text(json.dumps(safe_json(x),ensure_ascii=False,indent=2),encoding="utf-8"); os.replace(str(q),str(p))

def loadj(p): return json.loads(p.read_text(encoding="utf-8"))
def sha256_file(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def nparams(m): return int(sum(p.numel() for p in m.parameters()))
def state_copy(m): return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def robust_stats(x):
    x=np.asarray(x,float); c=np.median(x,0); q1,q3=np.quantile(x,[.25,.75],axis=0); s=q3-q1
    mad=1.4826*np.median(np.abs(x-c[None]),0); s=np.where((np.isfinite(s))&(s>1e-8),s,mad)
    sd=np.std(x,0); s=np.where((np.isfinite(s))&(s>1e-8),s,sd); s=np.where((np.isfinite(s))&(s>1e-8),s,1.0)
    return c.astype(np.float32),s.astype(np.float32)

def robust_topk(err,c,s,k=3):
    z=torch.relu((err-c[None])/(torch.abs(s[None])+1e-6)); kk=min(k,z.shape[-1])
    return .75*torch.topk(z,kk,dim=-1).values.mean(-1)+.25*z.mean(-1)

class PosEnc(nn.Module):
    def __init__(self,d,maxlen=512):
        super().__init__(); pe=torch.zeros(maxlen,d); pos=torch.arange(maxlen).float()[:,None]
        div=torch.exp(torch.arange(0,d,2).float()*(-math.log(10000.0)/d)); pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        self.register_buffer("pe",pe[None],persistent=False)
    def forward(self,x): return x+self.pe[:,:x.size(1)]

class Base:
    name="Base"
    def __init__(self,seed,device,epochs,patience,batch,max_stats=12000):
        self.seed=seed; self.device=device; self.epochs=epochs; self.patience=patience; self.batch=batch; self.max_stats=max_stats
        self.fixed_epochs_mode=False; self.model=None; self.extra={}
    def early(self,train,val):
        if self.fixed_epochs_mode:
            t=time.perf_counter(); last=float("nan")
            for ep in range(1,self.epochs+1): train(ep); last=float(val())
            self.model.eval(); return {"training_seconds":time.perf_counter()-t,"best_epoch":self.epochs,"selected_epoch_fixed_refit":self.epochs,"best_validation_loss":last,"total_parameters":nparams(self.model),"epochs_ran":self.epochs,"stop_reason":"fixed_selected_epoch_refit"}
        best=float("inf"); state=None; be=-1; bad=0; t=time.perf_counter(); last_ep=0
        for ep in range(1,self.epochs+1):
            last_ep=ep; train(ep); v=float(val())
            if np.isfinite(v) and v<best-1e-8: best=v; state=state_copy(self.model); be=ep; bad=0
            else: bad+=1
            if bad>=self.patience: break
        if state is None: raise RuntimeError(self.name+": no valid selected checkpoint")
        self.model.load_state_dict(state); self.model.eval()
        return {"training_seconds":time.perf_counter()-t,"best_epoch":be,"best_validation_loss":best,"total_parameters":nparams(self.model),"epochs_ran":last_ep,"stop_reason":"early_stopping" if last_ep<self.epochs else "epoch_cap"}
    def fit(self,*x): raise NotImplementedError
    def score(self,*x): raise NotImplementedError
    def export_extra(self): return safe_json(self.extra)
    def import_extra(self,x): self.extra=dict(x or {})

# -----------------------------------------------------------------------------
# AE / LSTM-AE
# -----------------------------------------------------------------------------
class AENet(nn.Module):
    """Fresh V3 temporal-convolutional autoencoder; not the old 02 AE."""
    def __init__(self,L,C):
        super().__init__(); self.L=L; self.C=C
        self.enc=nn.Sequential(
            nn.Conv1d(C,32,5,padding=2),nn.GELU(),
            nn.Conv1d(32,48,5,padding=2),nn.GELU(),
            nn.Conv1d(48,64,3,padding=1),nn.GELU(),
        )
        self.bottleneck=nn.Sequential(nn.Conv1d(64,32,1),nn.GELU(),nn.Conv1d(32,64,1),nn.GELU())
        self.dec=nn.Sequential(
            nn.Conv1d(64,48,3,padding=1),nn.GELU(),
            nn.Conv1d(48,32,5,padding=2),nn.GELU(),
            nn.Conv1d(32,C,5,padding=2),nn.Sigmoid(),
        )
    def forward(self,x):
        z=self.enc(x.transpose(1,2)); z=self.bottleneck(z); return self.dec(z).transpose(1,2)

class AE(Base):
    name="AE"
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=AENet(tr.shape[1],tr.shape[2]).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=6e-4,weight_decay=1e-5)
        dl=loader([tr],self.batch,True,self.seed); vl=loader([va],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for (x,) in dl:
                x=x.to(self.device); opt.zero_grad(); r=self.model(x)
                loss=F.smooth_l1_loss(r,x)+.05*F.smooth_l1_loss(r[:,1:]-r[:,:-1],x[:,1:]-x[:,:-1])
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in vl:
                    x=x.to(self.device); z.append(float(F.smooth_l1_loss(self.model(x),x).item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(tr)
        info["implementation"]="V3 temporal-convolutional autoencoder + TRAIN-only robust top-k residual score"
        return info
    def _stats(self,tr):
        n=min(len(tr),self.max_stats); idx=np.linspace(0,len(tr)-1,n,dtype=int); dl=loader([tr[idx]],self.batch,False,self.seed); e=[]
        self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); e.append(torch.abs(self.model(x)[:,-1]-x[:,-1]).cpu().numpy())
        c,s=robust_stats(np.concatenate(e)); self.extra={"center":c.tolist(),"scale":s.tolist()}
    def score(self,rec,hist,y):
        c=torch.tensor(self.extra["center"],device=self.device); s=torch.tensor(self.extra["scale"],device=self.device)
        dl=loader([rec],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); o.append(robust_topk(torch.abs(self.model(x)[:,-1]-x[:,-1]),c,s).cpu().numpy())
        return np.concatenate(o)

class LSTMAENet(nn.Module):
    """Fresh V3 stacked LSTM encoder + GRU decoder."""
    def __init__(self,C,h=72,z=48):
        super().__init__(); self.enc=nn.LSTM(C,h,num_layers=2,batch_first=True,dropout=.1)
        self.z=nn.Sequential(nn.Linear(h,z),nn.GELU()); self.dec=nn.GRU(z,h,num_layers=2,batch_first=True,dropout=.1)
        self.out=nn.Sequential(nn.Linear(h,C),nn.Sigmoid())
    def forward(self,x):
        h,_=self.enc(x); z=self.z(h[:,-1]); q=z[:,None].expand(-1,x.size(1),-1); d,_=self.dec(q); return self.out(d)

class LSTMAE(AE):
    name="LSTM-AE"
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=LSTMAENet(tr.shape[2]).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=6e-4,weight_decay=1e-5)
        dl=loader([tr],self.batch,True,self.seed); vl=loader([va],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for (x,) in dl:
                x=x.to(self.device); opt.zero_grad(); r=self.model(x); l=F.smooth_l1_loss(r,x); l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in vl:
                    x=x.to(self.device); z.append(float(F.smooth_l1_loss(self.model(x),x).item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(tr)
        info["implementation"]="V3 stacked LSTM encoder + GRU decoder + TRAIN-only robust top-k residual score"
        return info


# -----------------------------------------------------------------------------
# InterFusion V3: fresh hierarchical latent architecture.
# No old InterFusion model class/checkpoint is imported or reused.
# -----------------------------------------------------------------------------
class IFusionNetV3(nn.Module):
    def __init__(self,C,zi=18,zt=18,h=72):
        super().__init__(); self.feat=nn.Sequential(nn.Linear(C,48),nn.GELU(),nn.Linear(48,36),nn.GELU())
        self.im=nn.Linear(36,zi); self.iv=nn.Linear(36,zi); self.gru=nn.GRU(zi,h,batch_first=True)
        self.tm=nn.Linear(h,zt); self.tv=nn.Linear(h,zt); self.cross=nn.Sequential(nn.Linear(zi+zt,64),nn.GELU(),nn.Linear(64,48),nn.GELU())
        self.dec=nn.Sequential(nn.Linear(48,C),nn.Sigmoid())
    @staticmethod
    def sample(m,lv,stochastic): return m+torch.randn_like(m)*torch.exp(.5*lv) if stochastic else m
    def forward(self,x,stochastic=True):
        a=self.feat(x); im=self.im(a); iv=torch.clamp(self.iv(a),-8,5); zi=self.sample(im,iv,stochastic)
        h,_=self.gru(zi); tm=self.tm(h); tv=torch.clamp(self.tv(h),-8,5); zt=self.sample(tm,tv,stochastic)
        r=self.dec(self.cross(torch.cat([zi,zt],-1))); return r,im,iv,tm,tv

class InterFusionV3(Base):
    name="InterFusion"
    @staticmethod
    def _kl(m,lv): return .5*(torch.exp(lv)+m.pow(2)-1-lv).mean(-1)
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=IFusionNetV3(tr.shape[2]).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=7e-4,weight_decay=1e-5)
        dl=loader([tr],self.batch,True,self.seed); vl=loader([va],self.batch,False,self.seed)
        def objective(x,stochastic):
            r,im,iv,tm,tv=self.model(x,stochastic); rec=F.mse_loss(r,x); ki=self._kl(im,iv).mean(); kt=self._kl(tm,tv).mean(); return rec+.004*(ki+kt)
        def train(ep):
            self.model.train()
            for (x,) in dl:
                x=x.to(self.device); opt.zero_grad(); l=objective(x,True); l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in vl: z.append(float(objective(x.to(self.device),False).item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(tr); info["implementation"]="V3 fresh hierarchical inter-metric/temporal VAE; robust reconstruction + latent surprise"
        return info
    def _branches(self,x):
        r,im,iv,tm,tv=self.model(x,False); err=torch.abs(r[:,-1]-x[:,-1]); kl=self._kl(im[:,-1],iv[:,-1])+self._kl(tm[:,-1],tv[:,-1]); return err,kl
    def _stats(self,tr):
        n=min(len(tr),self.max_stats); idx=np.linspace(0,len(tr)-1,n,dtype=int); dl=loader([tr[idx]],self.batch,False,self.seed); ee=[]; kk=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); e,k=self._branches(x); ee.append(e.cpu().numpy()); kk.append(k.cpu().numpy()[:,None])
        c,s=robust_stats(np.concatenate(ee)); kc,ks=robust_stats(np.concatenate(kk)); self.extra={"center":c.tolist(),"scale":s.tolist(),"kc":float(kc[0]),"ks":float(ks[0])}
    def score(self,rec,hist,y):
        c=torch.tensor(self.extra["center"],device=self.device); s=torch.tensor(self.extra["scale"],device=self.device); dl=loader([rec],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); e,k=self._branches(x); rs=robust_topk(e,c,s); kz=torch.relu((k-self.extra["kc"])/(abs(self.extra["ks"])+1e-6)); o.append((.8*rs+.2*kz).cpu().numpy())
        return np.concatenate(o)

# -----------------------------------------------------------------------------
# CATCH V3: fresh frequency-patch / channel-fusion architecture.
# No old CATCH model class/checkpoint is imported or reused.
# -----------------------------------------------------------------------------
class CATCHNetV3(nn.Module):
    def __init__(self,C,L,patch=4,d=64):
        super().__init__(); self.C=C; self.L=L; self.patch=patch; self.d=d; self.nf=L//2+1; self.npatch=int(math.ceil(self.nf/patch)); self.pad=self.npatch*patch
        self.embed=nn.Linear(2*patch,d); self.mask_q=nn.Linear(d,d,bias=False); self.mask_k=nn.Linear(d,d,bias=False)
        self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False); self.v=nn.Linear(d,d,bias=False)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d)); self.out=nn.Linear(d,2*patch)
    def _tokens(self,x):
        B,L,C=x.shape; s=torch.fft.rfft(x,dim=1); ri=torch.stack([s.real,s.imag],-1)
        if self.pad>self.nf: ri=torch.cat([ri,torch.zeros(B,self.pad-self.nf,C,2,device=x.device,dtype=x.dtype)],1)
        tok=ri.reshape(B,self.npatch,self.patch,C,2).permute(0,1,3,2,4).reshape(B,self.npatch,C,2*self.patch); return self.embed(tok)
    def forward(self,x,detach_mask=False,return_aux=False):
        B,L,C=x.shape; tok=self._tokens(x); mq=F.normalize(self.mask_q(tok),dim=-1); mk=F.normalize(self.mask_k(tok),dim=-1)
        mask=torch.sigmoid(4*(mq@mk.transpose(-1,-2))/math.sqrt(self.d)); eye=torch.eye(C,device=x.device,dtype=x.dtype)[None,None]; mask=torch.maximum(mask,eye)
        um=mask.detach() if detach_mask else mask; q=self.q(tok); k=self.k(tok); v=self.v(tok)
        att=torch.softmax((q@k.transpose(-1,-2))/math.sqrt(self.d)+torch.log(um+1e-6),-1); fused=tok+att@v; fused=fused+self.ff(fused)
        z=self.out(fused).reshape(B,self.npatch,C,self.patch,2).permute(0,1,3,2,4).reshape(B,self.pad,C,2)[:,:self.nf]
        spec=torch.complex(z[...,0],z[...,1]); rec=torch.fft.irfft(spec,n=L,dim=1)
        if not return_aux: return rec
        sim=F.normalize(tok,dim=-1)@F.normalize(tok,dim=-1).transpose(-1,-2); target=((sim.detach()+1)/2).clamp(0,1)
        aux=F.binary_cross_entropy(mask.clamp(1e-5,1-1e-5),target)+.01*mask.mean(); return rec,aux,mask
    def mask_parameters(self): return list(self.mask_q.parameters())+list(self.mask_k.parameters())
    def main_parameters(self):
        ids={id(p) for p in self.mask_parameters()}; return [p for p in self.parameters() if id(p) not in ids]

class CATCHV3(Base):
    name="CATCH"
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=CATCHNetV3(tr.shape[2],tr.shape[1],4,64).to(self.device)
        opt_main=torch.optim.AdamW(self.model.main_parameters(),lr=6e-4,weight_decay=1e-5); opt_mask=torch.optim.Adam(self.model.mask_parameters(),lr=1e-4)
        dl=loader([tr],self.batch,True,self.seed); vl=loader([va],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for (x,) in dl:
                x=x.to(self.device); opt_main.zero_grad(); r=self.model(x,detach_mask=True); l=F.mse_loss(r,x); l.backward(); opt_main.step()
                opt_mask.zero_grad(); r,aux,_=self.model(x,return_aux=True); ml=F.mse_loss(r,x)+.01*aux; ml.backward(); opt_mask.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in vl:
                    x=x.to(self.device); z.append(float(F.mse_loss(self.model(x),x).item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(tr); info["implementation"]="V3 fresh frequency patching + learned channel mask/fusion; point + spectral residual score"; return info
    def _stats(self,tr):
        n=min(len(tr),self.max_stats); idx=np.linspace(0,len(tr)-1,n,dtype=int); dl=loader([tr[idx]],self.batch,False,self.seed); ee=[]; ff=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); r=self.model(x); ee.append(torch.abs(r[:,-1]-x[:,-1]).cpu().numpy()); ff.append(torch.mean(torch.abs(torch.fft.rfft(x,dim=1)-torch.fft.rfft(r,dim=1)),dim=(1,2)).cpu().numpy()[:,None])
        c,s=robust_stats(np.concatenate(ee)); fc,fs=robust_stats(np.concatenate(ff)); self.extra={"center":c.tolist(),"scale":s.tolist(),"fc":float(fc[0]),"fs":float(fs[0])}
    def score(self,rec,hist,y):
        c=torch.tensor(self.extra["center"],device=self.device); s=torch.tensor(self.extra["scale"],device=self.device); dl=loader([rec],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); r=self.model(x); rs=robust_topk(torch.abs(r[:,-1]-x[:,-1]),c,s); fe=torch.mean(torch.abs(torch.fft.rfft(x,dim=1)-torch.fft.rfft(r,dim=1)),dim=(1,2)); fz=torch.relu((fe-self.extra["fc"])/(abs(self.extra["fs"])+1e-6)); o.append((.75*rs+.25*fz).cpu().numpy())
        return np.concatenate(o)


# -----------------------------------------------------------------------------
# Anomaly Transformer (mechanism-aligned clean-room)
# -----------------------------------------------------------------------------
class AssocBlock(nn.Module):
    def __init__(self,d,heads,L):
        super().__init__(); self.h=heads; self.dk=d//heads
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d); self.v=nn.Linear(d,d); self.o=nn.Linear(d,d); self.sig=nn.Linear(d,heads)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d)); self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        dist=torch.abs(torch.arange(L)[:,None]-torch.arange(L)[None,:]).float(); self.register_buffer("dist",dist[None,None],persistent=False)
    def forward(self,x):
        B,L,D=x.shape; q=self.q(x).reshape(B,L,self.h,self.dk).transpose(1,2); k=self.k(x).reshape(B,L,self.h,self.dk).transpose(1,2); v=self.v(x).reshape(B,L,self.h,self.dk).transpose(1,2)
        series=torch.softmax((q@k.transpose(-1,-2))/math.sqrt(self.dk),-1)
        sig=F.softplus(self.sig(x)).transpose(1,2)[...,None]+1e-3; prior=torch.softmax(-.5*(self.dist[:,:,:L,:L]/sig).pow(2),-1)
        z=(series@v).transpose(1,2).reshape(B,L,D); x=self.n1(x+self.o(z)); x=self.n2(x+self.ff(x)); return x,series,prior

def symkl(p,q):
    p=p.clamp_min(1e-6); q=q.clamp_min(1e-6); return .5*((p*(p.log()-q.log())).sum(-1)+(q*(q.log()-p.log())).sum(-1))

class AnomTNet(nn.Module):
    def __init__(self,C,L,d=64):
        super().__init__(); self.inp=nn.Linear(C,d); self.pos=PosEnc(d,max(128,L+4)); self.blocks=nn.ModuleList([AssocBlock(d,4,L),AssocBlock(d,4,L)]); self.out=nn.Sequential(nn.Linear(d,C),nn.Sigmoid())
    def forward(self,x):
        h=self.pos(self.inp(x)); ds=[]
        for b in self.blocks:
            h,s,p=b(h); ds.append(symkl(s,p).mean(1))
        return self.out(h),torch.stack(ds).mean(0)

class AnomalyTransformer(Base):
    name="AnomalyTransformer"
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=AnomTNet(tr.shape[2],tr.shape[1]).to(self.device); opt=torch.optim.AdamW(self.model.parameters(),lr=3e-4,weight_decay=1e-5)
        dl=loader([tr],self.batch,True,self.seed); vl=loader([va],self.batch,False,self.seed)
        def losses(x):
            r,d=self.model(x); rec=F.mse_loss(r,x); return rec-1e-3*d.mean(),rec
        def train(ep):
            self.model.train()
            for (x,) in dl:
                x=x.to(self.device); opt.zero_grad(); l,_=losses(x); l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in vl: _,r=losses(x.to(self.device)); z.append(float(r.item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(tr); info["implementation"]="association-prior Transformer; anomaly energy = reconstruction error weighted by inverse association discrepancy"; return info
    def _energy(self,x):
        r,d=self.model(x); e=((r-x)**2).mean(-1); w=torch.softmax(-d,dim=1)*x.size(1); return (e*w)[:,-1]
    def _stats(self,tr):
        n=min(len(tr),self.max_stats); idx=np.linspace(0,len(tr)-1,n,dtype=int); dl=loader([tr[idx]],self.batch,False,self.seed); a=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl: a.append(self._energy(x.to(self.device)).cpu().numpy()[:,None])
        c,s=robust_stats(np.concatenate(a)); self.extra={"c":float(c[0]),"s":float(s[0])}
    def score(self,rec,hist,y):
        dl=loader([rec],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                e=self._energy(x.to(self.device)); o.append(torch.relu((e-self.extra["c"])/(abs(self.extra["s"])+1e-6)).cpu().numpy())
        return np.concatenate(o)

# -----------------------------------------------------------------------------
# GANF / MTGFlow: graph-conditioned RealNVP likelihood models
# -----------------------------------------------------------------------------
class Coupling(nn.Module):
    def __init__(self,C,ctx,mask):
        super().__init__(); self.register_buffer("mask",torch.tensor(mask,dtype=torch.float32)); self.net=nn.Sequential(nn.Linear(C+ctx,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,2*C))
    def forward(self,x,c):
        m=self.mask[None]; xm=x*m; s,t=self.net(torch.cat([xm,c],-1)).chunk(2,-1); inv=1-m; s=.8*torch.tanh(s)*inv; t=t*inv; return xm+inv*(x*torch.exp(s)+t),s.sum(-1)

class RealNVP(nn.Module):
    def __init__(self,C,ctx):
        super().__init__(); self.layers=nn.ModuleList([Coupling(C,ctx,np.asarray([(j+i)%2 for j in range(C)],np.float32)) for i in range(6)])
    def nll(self,x,c):
        z=x; ld=torch.zeros(len(x),device=x.device)
        for l in self.layers: z,q=l(z,c); ld+=q
        return .5*(z*z+math.log(2*math.pi)).sum(-1)-ld

class GraphContext(nn.Module):
    def __init__(self,C,L,d=32,dynamic=False):
        super().__init__(); self.dynamic=dynamic; self.C=C; self.d=d; self.hp=nn.Linear(L,d); self.emb=nn.Parameter(torch.randn(C,d)*.05); self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False); self.v=nn.Linear(d,d,bias=False); self.out=nn.Linear(C*d,96)
    def forward(self,hist):
        n=self.hp(hist.transpose(1,2))+self.emb[None]
        if self.dynamic: a=torch.softmax((self.q(n)@self.k(n).transpose(-1,-2))/math.sqrt(self.d),-1)
        else:
            e=F.normalize(self.emb,dim=-1); a=torch.softmax((e@e.T)*4,-1)[None].expand(len(hist),-1,-1)
        g=a@self.v(n); return self.out((n+g).reshape(len(hist),-1)),a

class GraphFlowNet(nn.Module):
    def __init__(self,C,L,dynamic):
        super().__init__(); self.ctx=GraphContext(C,L,dynamic=dynamic); self.flow=RealNVP(C,96)
    def nll(self,h,y): c,a=self.ctx(h); return self.flow.nll(y,c),a

class GraphFlow(Base):
    dynamic=False; name="GraphFlow"
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=GraphFlowNet(th.shape[2],th.shape[1],self.dynamic).to(self.device); opt=torch.optim.AdamW(self.model.parameters(),lr=5e-4,weight_decay=1e-5)
        dl=loader([th,ty],self.batch,True,self.seed); vl=loader([vh,vy],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for h,y in dl:
                h=h.to(self.device); y=y.to(self.device); opt.zero_grad(); nll,a=self.model.nll(h,y); ent=-(a.clamp_min(1e-6)*a.clamp_min(1e-6).log()).sum(-1).mean(); l=nll.mean()+1e-4*ent; l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for h,y in vl: nll,_=self.model.nll(h.to(self.device),y.to(self.device)); z.append(float(nll.mean().item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(th,ty); info["implementation"]=("dynamic" if self.dynamic else "static")+" graph-conditioned RealNVP negative log likelihood"; return info
    def _stats(self,h,y):
        n=min(len(h),self.max_stats); idx=np.linspace(0,len(h)-1,n,dtype=int); dl=loader([h[idx],y[idx]],self.batch,False,self.seed); a=[]; self.model.eval()
        with torch.no_grad():
            for hh,yy in dl: q,_=self.model.nll(hh.to(self.device),yy.to(self.device)); a.append(q.cpu().numpy()[:,None])
        c,s=robust_stats(np.concatenate(a)); self.extra={"c":float(c[0]),"s":float(s[0])}
    def score(self,rec,hist,y):
        dl=loader([hist,y],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for h,yy in dl:
                q,_=self.model.nll(h.to(self.device),yy.to(self.device)); o.append(torch.relu((q-self.extra["c"])/(abs(self.extra["s"])+1e-6)).cpu().numpy())
        return np.concatenate(o)
class GANF(GraphFlow): name="GANF"; dynamic=False
class MTGFlow(GraphFlow): name="MTGFlow"; dynamic=True

# -----------------------------------------------------------------------------
# SARAD: spatial association + prediction residual
# -----------------------------------------------------------------------------
class SARADNet(nn.Module):
    def __init__(self,C,L,d=48):
        super().__init__(); self.C=C; self.hp=nn.Linear(L,d); self.emb=nn.Parameter(torch.randn(C,d)*.05)
        lay=nn.TransformerEncoderLayer(d,4,128,.1,batch_first=True,activation="gelu"); self.enc=nn.TransformerEncoder(lay,2)
        self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False); self.pred=nn.Sequential(nn.Linear(d,32),nn.GELU(),nn.Linear(32,1),nn.Sigmoid())
    def forward(self,h):
        z=self.enc(self.hp(h.transpose(1,2))+self.emb[None]); q=F.normalize(self.q(z),dim=-1); k=F.normalize(self.k(z),dim=-1); a=torch.softmax((q@k.transpose(-1,-2))*4,-1); return self.pred(z).squeeze(-1),a

class SARAD(Base):
    name="SARAD"
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=SARADNet(th.shape[2],th.shape[1]).to(self.device); opt=torch.optim.AdamW(self.model.parameters(),lr=5e-4,weight_decay=1e-5)
        dl=loader([th,ty],self.batch,True,self.seed); vl=loader([vh,vy],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for h,y in dl:
                h=h.to(self.device); y=y.to(self.device); opt.zero_grad(); p,a=self.model(h); ent=-(a.clamp_min(1e-6)*a.clamp_min(1e-6).log()).sum(-1).mean(); l=F.smooth_l1_loss(p,y)+1e-4*ent; l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for h,y in vl: p,_=self.model(h.to(self.device)); z.append(float(F.smooth_l1_loss(p,y.to(self.device)).item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(th,ty); info["implementation"]="sensor-spatial Transformer + TRAIN association prototype; 0.65 prediction residual + 0.35 association deviation"; return info
    def _stats(self,h,y):
        n=min(len(h),self.max_stats); idx=np.linspace(0,len(h)-1,n,dtype=int); dl=loader([h[idx],y[idx]],self.batch,False,self.seed); ee=[]; aa=[]; self.model.eval()
        with torch.no_grad():
            for hh,yy in dl:
                p,a=self.model(hh.to(self.device)); ee.append(torch.abs(p-yy.to(self.device)).cpu().numpy()); aa.append(a.cpu().numpy())
        c,s=robust_stats(np.concatenate(ee)); A=np.concatenate(aa); proto=A.mean(0); dev=np.mean(np.abs(A-proto[None]),axis=(1,2))[:,None]; dc,ds=robust_stats(dev)
        self.extra={"center":c.tolist(),"scale":s.tolist(),"proto":proto.tolist(),"dc":float(dc[0]),"ds":float(ds[0])}
    def score(self,rec,hist,y):
        c=torch.tensor(self.extra["center"],device=self.device); s=torch.tensor(self.extra["scale"],device=self.device); proto=torch.tensor(self.extra["proto"],device=self.device); dl=loader([hist,y],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for h,yy in dl:
                h=h.to(self.device); yy=yy.to(self.device); p,a=self.model(h); rs=robust_topk(torch.abs(p-yy),c,s); dev=torch.mean(torch.abs(a-proto[None]),dim=(1,2)); dz=torch.relu((dev-self.extra["dc"])/(abs(self.extra["ds"])+1e-6)); o.append((.65*rs+.35*dz).cpu().numpy())
        return np.concatenate(o)

# -----------------------------------------------------------------------------
# MSHTrans: decomposition + dual hypergraph branches
# -----------------------------------------------------------------------------
class HyperMix(nn.Module):
    def __init__(self,C,d,E):
        super().__init__(); self.emb=nn.Parameter(torch.randn(C,d)*.05); self.edge=nn.Parameter(torch.randn(E,d)*.05); self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False); self.msg=nn.Linear(d,d)
    def forward(self,x):
        n=x+self.emb[None]; H=torch.softmax((F.normalize(self.q(n),dim=-1)@F.normalize(self.k(self.edge),dim=-1).T)*4,-1); e=torch.einsum('bce,bcd->bed',H,n)/(H.sum(1)[...,None]+1e-6); return n+self.msg(torch.einsum('bce,bed->bcd',H,e))

class MSHNet(nn.Module):
    def __init__(self,C,L,d=48):
        super().__init__(); self.C=C; self.L=L; self.tp=nn.Linear(L,d); self.sp=nn.Linear(L,d); self.h1=HyperMix(C,d,4); self.h2=HyperMix(C,d,6)
        lay=nn.TransformerEncoderLayer(d,4,128,.1,batch_first=True,activation="gelu"); self.t1=nn.TransformerEncoder(lay,1); self.t2=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,128,.1,batch_first=True,activation="gelu"),1)
        self.out=nn.Sequential(nn.Linear(2*d,64),nn.GELU(),nn.Linear(64,1),nn.Sigmoid())
    def forward(self,h):
        x=h.transpose(1,2); trend=F.avg_pool1d(x.reshape(-1,1,self.L),15,1,7).reshape(len(h),self.C,self.L); seas=x-trend
        a=self.t1(self.h1(self.tp(trend))); b=self.t2(self.h2(self.sp(seas))); return self.out(torch.cat([a,b],-1)).squeeze(-1)

class MSHTrans(Base):
    name="MSHTrans"
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=MSHNet(th.shape[2],th.shape[1]).to(self.device); opt=torch.optim.AdamW(self.model.parameters(),lr=5e-4,weight_decay=1e-5)
        dl=loader([th,ty],self.batch,True,self.seed); vl=loader([vh,vy],self.batch,False,self.seed)
        def train(ep):
            self.model.train()
            for h,y in dl:
                h=h.to(self.device); y=y.to(self.device); opt.zero_grad(); p=self.model(h); l=F.smooth_l1_loss(p,y); l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for h,y in vl: z.append(float(F.smooth_l1_loss(self.model(h.to(self.device)),y.to(self.device)).item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(th,ty); info["implementation"]="trend/seasonal decomposition + dual multi-scale hypergraph mixing + Transformer prediction"; return info
    def _stats(self,h,y):
        n=min(len(h),self.max_stats); idx=np.linspace(0,len(h)-1,n,dtype=int); dl=loader([h[idx],y[idx]],self.batch,False,self.seed); ee=[]; self.model.eval()
        with torch.no_grad():
            for hh,yy in dl: ee.append(torch.abs(self.model(hh.to(self.device))-yy.to(self.device)).cpu().numpy())
        c,s=robust_stats(np.concatenate(ee)); self.extra={"center":c.tolist(),"scale":s.tolist()}
    def score(self,rec,hist,y):
        c=torch.tensor(self.extra["center"],device=self.device); s=torch.tensor(self.extra["scale"],device=self.device); dl=loader([hist,y],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for h,yy in dl:
                h=h.to(self.device); yy=yy.to(self.device); o.append(robust_topk(torch.abs(self.model(h)-yy),c,s).cpu().numpy())
        return np.concatenate(o)


# -----------------------------------------------------------------------------
# MEMTO V3 (explicit dim=-1 normalization; TRAIN-only two-phase memory initialization)
# -----------------------------------------------------------------------------
class MemNet2(nn.Module):
    def __init__(self,C,d=64,M=24):
        super().__init__(); self.inp=nn.Linear(C,d); self.pos=PosEnc(d)
        lay=nn.TransformerEncoderLayer(d,4,128,.1,batch_first=True,activation="gelu"); self.enc=nn.TransformerEncoder(lay,2)
        self.mem=nn.Parameter(torch.randn(M,d)*.05); self.dec=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,C),nn.Sigmoid())
    def encode(self,x): return self.enc(self.pos(self.inp(x)))
    def forward(self,x):
        h=self.encode(x); hn=F.normalize(h,dim=-1); mn=F.normalize(self.mem,dim=-1); a=torch.softmax((hn@mn.T)*5,-1); mr=a@self.mem
        r=self.dec(torch.cat([h,mr],-1)); d=torch.cdist(h,self.mem[None].expand(h.size(0),-1,-1)).min(-1).values; return r,d

class MEMTO2(Base):
    name="MEMTO"
    def fit(self,tr,th,ty,va,vh,vy):
        seed_all(self.seed); self.model=MemNet2(tr.shape[2]).to(self.device)
        with torch.no_grad():
            n=min(5000,len(tr)); idx=np.linspace(0,len(tr)-1,n,dtype=int); h=self.model.encode(torch.from_numpy(tr[idx]).to(self.device))[:,-1].cpu().numpy()
        km=KMeans(n_clusters=self.model.mem.shape[0],random_state=self.seed,n_init=10).fit(h)
        with torch.no_grad(): self.model.mem.copy_(torch.from_numpy(km.cluster_centers_.astype(np.float32)).to(self.device))
        opt=torch.optim.AdamW(self.model.parameters(),lr=3e-4,weight_decay=1e-5); dl=loader([tr],self.batch,True,self.seed); vl=loader([va],self.batch,False,self.seed)
        def loss(x): r,d=self.model(x); return F.mse_loss(r,x)+.01*d.mean()
        def train(ep):
            self.model.train()
            for (x,) in dl:
                x=x.to(self.device); opt.zero_grad(); l=loss(x); l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2); opt.step()
        def val():
            self.model.eval(); z=[]
            with torch.no_grad():
                for (x,) in vl: z.append(float(loss(x.to(self.device)).item()))
            return np.mean(z)
        info=self.early(train,val); self._stats(tr); info["implementation"]="corrected memory-guided Transformer + KMeans memory; 0.7 input residual + 0.3 latent distance"; return info
    def _stats(self,tr):
        n=min(len(tr),self.max_stats); idx=np.linspace(0,len(tr)-1,n,dtype=int); dl=loader([tr[idx]],self.batch,False,self.seed); ee=[]; dd=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); r,d=self.model(x); ee.append(torch.abs(r[:,-1]-x[:,-1]).cpu().numpy()); dd.append(d[:,-1].cpu().numpy()[:,None])
        c,s=robust_stats(np.concatenate(ee)); dc,ds=robust_stats(np.concatenate(dd)); self.extra={"center":c.tolist(),"scale":s.tolist(),"dc":float(dc[0]),"ds":float(ds[0])}
    def score(self,rec,hist,y):
        c=torch.tensor(self.extra["center"],device=self.device); s=torch.tensor(self.extra["scale"],device=self.device); dl=loader([rec],self.batch,False,self.seed); o=[]; self.model.eval()
        with torch.no_grad():
            for (x,) in dl:
                x=x.to(self.device); r,d=self.model(x); rs=robust_topk(torch.abs(r[:,-1]-x[:,-1]),c,s); dz=torch.relu((d[:,-1]-self.extra["dc"])/(abs(self.extra["ds"])+1e-6)); o.append((.7*rs+.3*dz).cpu().numpy())
        return np.concatenate(o)

# -----------------------------------------------------------------------------
# Factory / inference construction / artifact I/O
# -----------------------------------------------------------------------------
def strict_factory(name,seed,device,epochs,patience,batch,max_stats=12000):
    common=(seed,device,epochs,patience,batch,max_stats)
    if name=="AE": return AE(*common)
    if name=="LSTM-AE": return LSTMAE(*common)
    if name=="InterFusion": return InterFusionV3(*common)
    if name=="AnomalyTransformer": return AnomalyTransformer(*common)
    if name=="GANF": return GANF(*common)
    if name=="MTGFlow": return MTGFlow(*common)
    if name=="MEMTO": return MEMTO2(*common)
    if name=="SARAD": return SARAD(*common)
    if name=="CATCH": return CATCHV3(*common)
    if name=="MSHTrans": return MSHTrans(*common)
    raise ValueError(name)

def build_for_inference(name,seed,device,L=90,C=8,batch=256):
    """Construct exact V3 architecture without fitting; used by later 02_V8_V3."""
    obj=strict_factory(name,seed,device,1,1,batch,12000)
    if name=="AE": obj.model=AENet(L,C).to(device)
    elif name=="LSTM-AE": obj.model=LSTMAENet(C).to(device)
    elif name=="InterFusion": obj.model=IFusionNetV3(C).to(device)
    elif name=="AnomalyTransformer": obj.model=AnomTNet(C,L).to(device)
    elif name in ("GANF","MTGFlow"): obj.model=GraphFlowNet(C,L,name=="MTGFlow").to(device)
    elif name=="MEMTO": obj.model=MemNet2(C).to(device)
    elif name=="SARAD": obj.model=SARADNet(C,L).to(device)
    elif name=="CATCH": obj.model=CATCHNetV3(C,L,4,64).to(device)
    elif name=="MSHTrans": obj.model=MSHNet(C,L).to(device)
    else: raise ValueError(name)
    obj.model.eval(); return obj

def architecture_signature(model):
    spec=[(k,tuple(v.shape),str(v.dtype)) for k,v in model.state_dict().items()]
    raw=json.dumps(spec,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def save_model(obj,seed_dir,method,meta):
    pt=seed_dir/"model_final.pt"
    payload={"method":method,"script_version":SCRIPT_VERSION,"architecture_version":METHOD_REGISTRY[method]["architecture_version"],"architecture_signature":architecture_signature(obj.model),"model_state":obj.model.state_dict(),"extra_state":obj.export_extra(),"meta":safe_json(meta)}
    torch.save(payload,pt)
    arr={k.replace('.', '__'):v.detach().cpu().numpy() for k,v in obj.model.state_dict().items()}
    npz=seed_dir/"model_state_backup.npz"; np.savez_compressed(npz,**arr)
    return {"model_final_pt":sha256_file(pt),"model_state_backup_npz":sha256_file(npz)}

def load_frozen_v3(name,seed,seed_dir,device,L=90,C=8,batch=256):
    obj=build_for_inference(name,seed,device,L,C,batch); p=seed_dir/"model_final.pt"; q=torch.load(str(p),map_location=device)
    if q.get("method")!=name or q.get("script_version")!=SCRIPT_VERSION: raise RuntimeError("V3 checkpoint identity mismatch: %s"%p)
    if q.get("architecture_version")!=METHOD_REGISTRY[name]["architecture_version"]: raise RuntimeError("V3 architecture_version mismatch: %s"%p)
    expected_sig=architecture_signature(obj.model)
    if q.get("architecture_signature")!=expected_sig: raise RuntimeError("V3 architecture_signature mismatch: %s"%p)
    obj.model.load_state_dict(q["model_state"],strict=True); obj.import_extra(q.get("extra_state",{})); obj.model.eval(); return obj

# -----------------------------------------------------------------------------
# Normal-only score-health gate
# -----------------------------------------------------------------------------
def score_region(core,obj,pp,df,starts,L,H):
    X=pp.transform(df); pts=core.score_points_for_starts(starts,H); rec,hist,y=core.arrays(X,pts,L); ps=obj.score(rec,hist,y)
    if len(ps)!=len(pts): raise RuntimeError("%s wrong point-score length"%obj.name)
    return core.aggregate(pts,ps,starts,H,len(df))

def score_health(core,a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)): raise RuntimeError("normal score has NaN/Inf")
    sa=float(np.std(a)); sb=float(np.std(b)); qa=np.quantile(a,[.01,.5,.95,.99]); qb=np.quantile(b,[.01,.5,.95,.99])
    if sa<=1e-12 or sb<=1e-12 or qa[-1]-qa[1]<=1e-12 or qb[-1]-qb[1]<=1e-12: raise RuntimeError("normal score collapsed to near-constant")
    cal=core.EmpiricalTailCalibrator.fit(a); z=cal.transform(b); thr=float(np.quantile(z,.99))
    return {"status":"PASS","uses_anomaly_labels":False,"uses_test":False,"validation_A_std":sa,"validation_B_std":sb,
            "validation_A_q01_q50_q95_q99":qa.tolist(),"validation_B_q01_q50_q95_q99":qb.tolist(),
            "diagnostic_Q0p99_after_empirical_tail":thr,"purpose":"implementation health only; not V8 tuning"}

# -----------------------------------------------------------------------------
# Frozen protocol audit
# -----------------------------------------------------------------------------
def verify_01_v8(project_root):
    p=project_root/"01_full_drc_V1_3"/"outputs_V8_final_frozen"/"V8_FINAL_DRC_SUMMARY.json"
    if not p.exists(): raise FileNotFoundError(p)
    x=loadj(p); err=[]
    if x.get("status")!="COMPLETE": err.append("01 V8 not COMPLETE")
    if not bool(x.get("formal_10_seed_complete",False)): err.append("01 V8 10-seed incomplete")
    if x.get("benchmark_fingerprint")!=V8R_BENCHMARK_FINGERPRINT: err.append("benchmark fingerprint mismatch")
    if x.get("protocol_fingerprint")!=V8R_PROTOCOL_FINGERPRINT: err.append("protocol fingerprint mismatch")
    if err: raise RuntimeError("01 V8 identity check failed: "+"; ".join(err))
    return {"status":"PASS","summary":str(p.resolve()),"sha256":sha256_file(p),"benchmark_fingerprint":V8R_BENCHMARK_FINGERPRINT,"protocol_fingerprint":V8R_PROTOCOL_FINGERPRINT}

def startup(core,project_root,out_root,methods,cfg):
    lock_path,manifest_path,audit_path,semantic=core.find_protocol_files(project_root); lock=core.json_load(lock_path); audit=core.json_load(audit_path)
    t=project_root/"730T.csv"; v=project_root/"730V.csv"
    if core.sha256_file(t)!=str(lock["temperature_csv_sha256"]): raise RuntimeError("730T hash mismatch")
    if core.sha256_file(v)!=str(lock["electrical_csv_sha256"]): raise RuntimeError("730V hash mismatch")
    df=core.load_month(str(t),str(v)); gross=core.gross_valid_mask(df); b=core.build_boundaries(lock,audit)
    cfg.history=int(lock["history_guard_samples"]); cfg.response_horizon=int(lock["response_horizon_samples"])
    counts={}
    for name,a,z in (("train_fit",b["train_fit_start"],b["train_fit_end"]),("train_select",b["train_select_start"],b["train_end"]),("final_train",0,b["train_end"]),("validation_reference",b["val_a_start"],b["val_a_end"]),("validation_threshold",b["val_b_start"],b["val_b_end"]),("test",b["test_start"],b["test_end"])):
        counts[name]=int(len(core.strict_model_points(gross,a,z,cfg.history,cfg.response_horizon)))
    expected={"train_fit":13839,"train_select":3386,"final_train":17324,"validation_reference":2277,"validation_threshold":2277,"test":9405}
    if counts!=expected: raise RuntimeError("strict window counts changed: %r"%counts)
    v8=verify_01_v8(project_root)
    report={"status":"PASS","script_version":SCRIPT_VERSION,"methods":list(methods),"formal_seeds":list(SEEDS),"window_counts":counts,"01_V8_identity":v8,
            "leakage_contract":{"epoch_selection":"Train-fit/Train-select only","final_fit":"full 55% Train only","Validation_A_B":"normal score-health only","Test_accessed":False,"V8R_data_accessed":False,"V8R_labels_accessed":False,"expected_V8_metric_embedded":False},
            "method_registry":{m:METHOD_REGISTRY[m] for m in methods},"original_02_protocol_core":str((Path(__file__).parent/"02_baselines.py").resolve()),"old_baseline_model_classes_reused":False,"old_baseline_checkpoints_reused":False}
    dump(report,out_root/"02_V3_STARTUP_AUDIT.json"); return df,gross,lock,audit,b

# -----------------------------------------------------------------------------
# Train one method/seed. No Test or V8-R access.
# -----------------------------------------------------------------------------
def run_seed(core,method,seed,df,gross,cfg,b,out_root,device,force):
    sd=out_root/method.replace('/','_')/("seed_%d"%seed); rp=sd/("seed_%d_report.json"%seed); cp=sd/"COMPLETE.json"
    if cp.exists() and rp.exists() and not force:
        c=loadj(cp)
        if c.get("status")=="COMPLETE" and c.get("script_version")==SCRIPT_VERSION:
            print("[RESUME] %s seed=%d COMPLETE"%(method,seed)); return loadj(rp)
        raise RuntimeError("Incompatible old result in %s; move/delete it or use --force-retrain"%sd)
    if sd.exists() and force: shutil.move(str(sd),str(sd.with_name(sd.name+"_backup_%d"%int(time.time()))))
    sd.mkdir(parents=True,exist_ok=True)
    pfit=core.strict_model_points(gross,0,b["train_fit_end"],cfg.history,cfg.response_horizon)
    psel=core.strict_model_points(gross,b["train_fit_end"],b["train_end"],cfg.history,cfg.response_horizon)
    pfull=core.strict_model_points(gross,0,b["train_end"],cfg.history,cfg.response_horizon)
    sa=core.strict_model_points(gross,b["val_a_start"],b["val_a_end"],cfg.history,cfg.response_horizon)
    sb=core.strict_model_points(gross,b["val_b_start"],b["val_b_end"],cfg.history,cfg.response_horizon)

    # Internal Train-only selection.
    pp0=core.StrictPreproc.fit(df,b["train_fit_end"],gross); X0=pp0.transform(df); fr,fh,fy=core.arrays(X0,pfit,cfg.history); sr,sh,sy=core.arrays(X0,psel,cfg.history)
    seed_all(seed); sel=strict_factory(method,seed,device,cfg.deep_epochs,cfg.patience,cfg.batch_size,cfg.score_stat_max_samples)
    sinfo=sel.fit(fr,fh,fy,sr,sh,sy); ep=int(sinfo.get("best_epoch",cfg.deep_epochs))
    idir=sd/"selection"; idir.mkdir(parents=True,exist_ok=True)
    dump({"status":"PASS","script_version":SCRIPT_VERSION,"method":method,"seed":seed,"selected_epoch":ep,"selection_info":sinfo,"uses_outer_validation_15pct":False,"uses_test":False,"uses_V8R_labels":False},idir/"INTERNAL_SELECTION.json")
    del sel
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # From-scratch full Train refit at fixed selected epoch.
    pp=core.StrictPreproc.fit(df,b["train_end"],gross); X=pp.transform(df); tr,th,ty=core.arrays(X,pfull,cfg.history)
    seed_all(seed); obj=strict_factory(method,seed,device,ep,ep+1,cfg.batch_size,cfg.score_stat_max_samples); obj.fixed_epochs_mode=True
    n=min(256,len(tr)); finfo=obj.fit(tr,th,ty,tr[:n],th[:n],ty[:n])
    hashes=save_model(obj,sd,method,{"seed":seed,"selected_epoch":ep,"selection_info":sinfo,"final_fit":finfo,"registry":METHOD_REGISTRY[method]})
    dump({"status":"COMPLETE","pass":True,"script_version":SCRIPT_VERSION,"method":method,"seed":seed,"selected_epoch":ep,"final_training_source":"full 55% Train only","uses_outer_validation_15pct_for_model_training":False,"uses_test_for_model_training":False,"uses_V8R_labels_for_model_training":False,"architecture_version":METHOD_REGISTRY[method]["architecture_version"],"architecture_signature":architecture_signature(obj.model),"model_artifacts":hashes},sd/"TRAINING_COMPLETE.json")

    # NORMAL-only implementation health; does not affect training/epoch selection.
    ra=score_region(core,obj,pp,df,sa,cfg.history,cfg.response_horizon); rb=score_region(core,obj,pp,df,sb,cfg.history,cfg.response_horizon); health=score_health(core,ra,rb)
    dump(health,sd/"NORMAL_SCORE_HEALTH.json"); np.savez_compressed(sd/"normal_validation_scores.npz",validation_A_starts=sa,validation_B_starts=sb,validation_A_raw=ra.astype(np.float32),validation_B_raw=rb.astype(np.float32))
    rep={"report_type":"02 V3 train-only baseline seed report","status":"COMPLETE","script_version":SCRIPT_VERSION,"method":method,"method_registry":METHOD_REGISTRY[method],"architecture_version":METHOD_REGISTRY[method]["architecture_version"],"architecture_signature":architecture_signature(obj.model),"seed":seed,"selected_epoch":ep,"selection_info":sinfo,"final_fit_info":finfo,"normal_score_health":health,
         "preprocessing":{"selection_scaler":"Train-fit only","final_scaler":"full Train only","raw_zero_rows_removed":False},
         "leakage_contract":{"V8R_benchmark_read":False,"V8R_labels_read":False,"Test_read":False,"outer_validation_used_for_training":False,"Validation_A_B":"normal score health only"},"artifacts":hashes}
    dump(rep,rp); dump({"status":"COMPLETE","script_version":SCRIPT_VERSION,"method":method,"seed":seed,"report_sha256":sha256_file(rp),"model_final_pt_sha256":hashes["model_final_pt"],"model_state_backup_npz_sha256":hashes["model_state_backup_npz"],"score_health_pass":True},cp)
    return rep

def load_reports(out_root):
    z=[]
    for m in METHODS:
        md=out_root/m.replace('/','_')
        if not md.exists(): continue
        for sd in sorted(md.glob('seed_*')):
            rp=sd/(sd.name+"_report.json"); cp=sd/"COMPLETE.json"
            if rp.exists() and cp.exists():
                try:
                    a=loadj(rp); c=loadj(cp)
                    if a.get("script_version")==SCRIPT_VERSION and c.get("status")=="COMPLETE": z.append(a)
                except Exception: pass
    return z

def mean_std(v):
    a=np.asarray(v,float); a=a[np.isfinite(a)]
    return {"mean":float(a.mean()) if len(a) else None,"std":float(a.std(ddof=1)) if len(a)>1 else 0.0 if len(a)==1 else None,"n":int(len(a))}

def write_summary(out_root,requested):
    r=load_reports(out_root); comp={}; eps={}; health={}
    for m in METHODS:
        mr=[x for x in r if x["method"]==m]; comp[m]=sorted(set(int(x["seed"]) for x in mr)); eps[m]=mean_std([x["selected_epoch"] for x in mr])
        hh=[x["normal_score_health"] for x in mr]; health[m]={"n":len(hh),"all_pass":len(hh)==10 and all(x.get("status")=="PASS" for x in hh),"Validation_A_std":mean_std([x["validation_A_std"] for x in hh]) if hh else None,"Validation_B_std":mean_std([x["validation_B_std"] for x in hh]) if hh else None}
    complete=all(comp[m]==list(SEEDS) for m in METHODS)
    q={"report_type":"02 V3 baseline TRAIN-ONLY aggregate","status":"COMPLETE" if complete else "PARTIAL","script_version":SCRIPT_VERSION,"formal_all10_10seed_complete":complete,"methods":list(METHODS),"requested_methods":list(requested),"formal_seeds":list(SEEDS),"completed_seeds_by_method":comp,"selected_epoch_summary":eps,"normal_score_health_summary":health,"V8R_training_leakage":False,"test_training_leakage":False,"next_step":"freeze outputs/ and run NEW 02 V8 inference-only V3 on unchanged V8-R"}
    dump(q,out_root/"02_BASELINES_V3_10SEED_SUMMARY.json"); return q

class Cfg:
    def __init__(self,epochs=60,patience=10,batch=256,max_stats=12000): self.history=90; self.response_horizon=10; self.deep_epochs=epochs; self.patience=patience; self.batch_size=batch; self.score_stat_max_samples=max_stats

def parse_args():
    p=argparse.ArgumentParser(description="Train new 10-method V3 baselines; never evaluates V8-R")
    p.add_argument('--project-root',default=None); p.add_argument('--outdir',default=None); p.add_argument('--methods',nargs='+',choices=list(METHODS),default=list(METHODS)); p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS)); p.add_argument('--deep-epochs',type=int,default=60); p.add_argument('--patience',type=int,default=10); p.add_argument('--batch-size',type=int,default=256); p.add_argument('--score-stat-max-samples',type=int,default=12000); p.add_argument('--audit-only',action='store_true'); p.add_argument('--force-retrain',action='store_true'); p.add_argument('--cpu',action='store_true'); return p.parse_args()

def main():
    args=parse_args(); sp=Path(__file__).resolve(); project=Path(args.project_root).expanduser().resolve() if args.project_root else sp.parent.parent.resolve(); out=Path(args.outdir).expanduser().resolve() if args.outdir else sp.parent/'outputs'; out.mkdir(parents=True,exist_ok=True)
    core=_import_core(sp); cfg=Cfg(args.deep_epochs,args.patience,args.batch_size,args.score_stat_max_samples); device=torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    df,gross,lock,audit,b=startup(core,project,out,args.methods,cfg)
    print('='*104); print('02 BASELINES V3 | TRAIN-ONLY STARTUP AUDIT: PASS'); print('='*104); print('Project:',project); print('Output :',out); print('Device :',device); print('Methods:',', '.join(args.methods)); print('V8-R anomaly data read: NO'); print('Test read: NO'); print('Normal-only score health gate: ENABLED'); print('Old baseline model classes reused: NO'); print('Old baseline checkpoints reused: NO'); print('='*104)
    if args.audit_only: print('Audit-only requested. No training started.'); return
    for m in args.methods:
        for s in args.seeds:
            print('\n'+'#'*104); print('02 V3 | method=%s | seed=%d'%(m,s)); print('#'*104); run_seed(core,m,int(s),df,gross,cfg,b,out,device,bool(args.force_retrain)); write_summary(out,args.methods)
    q=write_summary(out,args.methods); print('\n'+'='*104); print('02 BASELINES V3 FINISHED'); print('Formal 10 methods x 10 seeds complete:',q['formal_all10_10seed_complete']); print('V8-R used in training: NO'); print('Test used in training: NO'); print('Summary:',out/'02_BASELINES_V3_10SEED_SUMMARY.json'); print('='*104)

if __name__=='__main__': main()
