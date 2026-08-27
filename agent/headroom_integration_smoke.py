"""Integration smoke test for the reviewed headroom update paths."""
import json, os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KIT = os.path.join(ROOT, "kuairand-starter-kit")
sys.path.insert(0, KIT); sys.path.insert(0, os.path.dirname(__file__))
from baseline import FM, sigmoid
from data import encode
from evaluate import evaluate
from validation_only import load_train_valid
from rich_data import load_rich, encode_rich
from formal_trainer import GradientFM
from experiments.bpr_fm import BPRFM
from modules import (BPRLossModule, ListwiseLossModule, HistoryFeaturesModule,
                     MultiTaskModule, CensoredWatchTimeModule)
from modules.base import ExperimentContext
from modules.loss_adapter import normalize_watch_time
from data_path import resolve_data_dir

DATA = resolve_data_dir()
NAMES = ["bpr_loss", "listwise_loss", "history_features", "multitask", "censored_watch_time"]

def state(m): return m.V.copy(), m.W.copy(), np.float32(m.b)
def delta(before, m): return float(np.sqrt(sum(np.sum((a-b)**2) for a,b in zip(before, state(m)))))
def require_update(before, grad_l2, m):
    d = delta(before, m)
    if grad_l2 <= 0 or d <= 0: raise AssertionError("module produced no effective gradient/update")
    return d
def stats(x):
    x=np.asarray(x,dtype=float); return {"min":float(x.min()),"max":float(x.max()),"mean":float(x.mean()),"l2":float(np.linalg.norm(x))}

def result(name, metrics, grad_l2, param_delta, losses, feature_count=None, cwm=None):
    out={"status":"success","module":name,"metrics":{k:float(v) for k,v in metrics.items()},
         "gradient_l2":float(grad_l2),"parameter_delta_l2":param_delta,
         "split":"validation_only","test_access":False}
    if losses: out["raw_loss"]=float(losses[0])
    if name=="censored_watch_time":
        out["normalized_loss"]=float(losses[1]); p,d,g=cwm
        out["cwm_scale"]={"play_time_ms":stats(p),"duration_ms":stats(d),"gradient":stats(g)}
    if feature_count is not None: out["feature_count"]=feature_count
    return out

def run_one(name, limit=12000, seed=0):
    modules={"bpr_loss":BPRLossModule(),"listwise_loss":ListwiseLossModule(),
             "history_features":HistoryFeaturesModule(),"multitask":MultiTaskModule(),
             "censored_watch_time":CensoredWatchTimeModule()}
    module=modules[name]; module.validate(ExperimentContext(seed=seed))
    losses=[]; rng=np.random.default_rng(seed)
    if name=="history_features":
        tr,va=load_rich(DATA); tr,va=tr[:limit],va[:4000]
        et,ev,dim=encode_rich(tr,va,include_history=True); X,y,_,_,_,_=et; XV,YV,U,_,_,_=ev
        if X.shape[1] <= 5: raise AssertionError("history features were not encoded")
        m=FM(dim,k=8,lr=.001,seed=seed); ix=rng.permutation(len(y))[:2048]; before=state(m)
        g=sigmoid(m.predict(X[ix]))-y[ix]; m.step(X[ix],y[ix]); d=require_update(before,float(np.linalg.norm(g)),m)
        return result(name,evaluate(U,YV,m.predict(XV)),float(np.linalg.norm(g)),d,losses,X.shape[1])
    splits=load_train_valid(DATA); tr,va=splits["train"][:limit],splits["valid"][:4000]
    if name in {"multitask","censored_watch_time"}:
        trr,var=load_rich(DATA); trr,var=trr[:limit],var[:4000]; et,ev,dim=encode_rich(trr,var,include_history=False)
        X,y,train_users,aux,play,dur=et; XV,YV,U,_,_,_=ev
    else:
        enc,dim=encode({"train":tr,"valid":va,"test":[]}); X,y,train_users=enc["train"]; XV,YV,U=enc["valid"]
    ix=rng.permutation(len(y))[:2048]
    if name=="bpr_loss":
        pos,neg=np.flatnonzero(y>0),np.flatnonzero(y<=0); n=min(len(pos),len(neg),2048); m=BPRFM(dim,k=8,lr=.001,seed=seed); before=state(m)
        zp,zn=m.predict(X[pos[:n]]),m.predict(X[neg[:n]]); g=sigmoid(zn-zp); gl=float(np.sqrt(2*np.sum(g*g))); losses.append(module.loss(zp,zn)); m.step_bpr(X[pos[:n]],X[neg[:n]])
    else:
        m=GradientFM(dim,k=8,lr=.001,seed=seed); s=m.predict(X[ix])
        if name=="listwise_loss":
            ub=np.asarray([train_users[j] for j in ix],dtype=object); grad=sigmoid(s)-y[ix]
            for u in np.unique(ub):
                j=np.flatnonzero(ub==u); grad[j]=module.gradient(y[ix][j],s[j])
            losses.append(module.loss(y[ix],s))
        elif name=="multitask":
            w={"is_click":.10,"is_like":.10,"is_follow":.05,"is_comment":.05,"is_forward":.05}; target=sum(v*aux[k][ix] for k,v in w.items())/sum(w.values()); grad=.7*(sigmoid(s)-y[ix])+.3*(sigmoid(s)-target)
            losses.append(module.weighted_loss(float(np.mean((s-y[ix])**2)),{k:float(np.mean((s-aux[k][ix])**2)) for k in w}))
        else:
            target=normalize_watch_time(play[ix],dur[ix]); pred=sigmoid(s); cens=y[ix]<1; grad=.8*(pred-y[ix])+.2*np.where(cens,np.minimum(0,pred-target),pred-target)
            losses += [module.one_sided_loss(s,play[ix],cens),module.normalized_one_sided_loss(s,play[ix],dur[ix],cens)]
        gl=float(np.linalg.norm(grad)); before=state(m); m.apply_logit_gradient(X[ix],grad)
    d=require_update(before,gl,m); cwm=(play[ix],dur[ix],grad) if name=="censored_watch_time" else None
    return result(name,evaluate(U,YV,m.predict(XV)),gl,d,losses,cwm=cwm)

if __name__=="__main__": print(json.dumps([run_one(n) for n in NAMES],ensure_ascii=False,indent=2))
