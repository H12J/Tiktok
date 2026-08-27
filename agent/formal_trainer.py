"""Shared validation-only trainer for the four reviewed headroom objectives.

The trainer owns splitting, FM updates, early stopping, and evaluation. Modules
only provide a logit-gradient or leakage-safe feature transform.
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KIT = os.path.join(ROOT, "kuairand-starter-kit")
sys.path.insert(0, KIT); sys.path.insert(0, os.path.dirname(__file__))
from baseline import FM, sigmoid
from data import encode
from evaluate import evaluate
from modules.loss_adapter import listwise_logit_gradient, normalize_watch_time
from modules.loss_adapter import listwise_loss
from rich_data import load_rich, encode_rich
from data_path import resolve_data_dir

DATA = resolve_data_dir()

def listwise_user_batches(user_ids, batch_size, rng):
    """Shuffle complete user lists, never rows; return index batches."""
    groups = {}
    for i, user in enumerate(user_ids):
        groups.setdefault(user, []).append(i)
    keys = list(groups); rng.shuffle(keys)
    batches, current = [], []
    for user in keys:
        group = groups[user]
        if current and len(current) + len(group) > batch_size:
            batches.append(np.asarray(current, dtype=np.int64)); current = []
        current.extend(group)
    if current: batches.append(np.asarray(current, dtype=np.int64))
    return batches

class GradientFM(FM):
    def apply_logit_gradient(self, X, grad):
        grad = np.asarray(grad, dtype=np.float32); b=max(len(grad),1)
        z,E,S=self.logits(X); g=grad/b
        gV=np.zeros_like(self.V); gW=np.zeros_like(self.W)
        np.add.at(gW,X,g[:,None]); np.add.at(gV,X,g[:,None,None]*(S[:,None,:]-E))
        gV += self.l2*self.V; gW += self.l2*self.W
        self.t += 1; b1,b2,eps=.9,.999,1e-8
        for P,G,M,V in ((self.V,gV,self.mV,self.vV),(self.W,gW,self.mW,self.vW)):
            M*=b1; M+=(1-b1)*G; V*=b2; V+=(1-b2)*(G*G)
            P-=self.lr*(M/(1-b1**self.t))/(np.sqrt(V/(1-b2**self.t))+eps)
        self.b -= self.lr*float(np.sum(g))

def history_rows(rows):
    """Return rows with train-only prior counts; current label is added last."""
    user,tab,author={}, {}, {}; out=[]
    for row in sorted(rows,key=lambda r:(int(r[0]),str(r[1]))):
        date,uid,vid,aid,t,dur,y=row[:7]; kt=(uid,t); ka=(uid,aid)
        out.append(tuple(row)+(user.get(uid,0),tab.get(kt,0),author.get(ka,0)))
        user[uid]=user.get(uid,0)+int(y); tab[kt]=tab.get(kt,0)+int(y); author[ka]=author.get(ka,0)+int(y)
    return out

def train(mode="listwise", limit=None, k=16, lr=0.001, batch_size=8192,
          max_epochs=40, patience=4, seed=0, data_dir=None, epochs=None):
    if epochs is not None: max_epochs = epochs
    train_rows,valid_rows=load_rich(resolve_data_dir(data_dir))
    if limit: train_rows=train_rows[:limit]; valid_rows=valid_rows[:max(1000,limit//4)]
    et,ev,dim=encode_rich(train_rows,valid_rows,include_history=True)
    Xtr,ytr,train_users,aux_tr,play_tr,dur_tr=et; Xva,yva,users,_,_,_=ev
    m=GradientFM(dim,k=k,lr=lr,seed=seed); rng=np.random.default_rng(seed)
    best=-1.; state=None; bad=0
    listwise_diag = {"fragmented_user_groups": 0, "zero_positive_groups": 0,
                     "gradient_values": [], "loss_values": []}
    gradient_sq = 0.0; raw_losses=[]; normalized_losses=[]
    cwm_play=[]; cwm_duration=[]; cwm_target=[]
    initial_state = (m.V.copy(), m.W.copy(), m.b)
    start_time = time.perf_counter()
    for ep in range(1,max_epochs+1):
        idx=rng.permutation(len(ytr)); losses=[]
        batches = listwise_user_batches(train_users, batch_size, rng) if mode == "listwise" else [idx[i:i+batch_size] for i in range(0,len(idx),batch_size)]
        for ix in batches:
            scores=m.predict(Xtr[ix]); grad=sigmoid(scores)-ytr[ix]
            if mode=="listwise":
                gu=np.asarray([train_users[j] for j in ix],dtype=object)
                for user in np.unique(gu):
                    j=np.flatnonzero(gu==user); yy=ytr[ix][j]; ss=scores[j]
                    if np.sum(yy) <= 0:
                        listwise_diag["zero_positive_groups"] += 1
                        grad[j] = 0.0
                        continue
                    grad[j] = listwise_logit_gradient(yy, ss)
                    listwise_diag["loss_values"].append(listwise_loss(yy, ss))
                listwise_diag["gradient_values"].extend(grad.tolist())
            elif mode=="multitask":
                # Shared FM head with real auxiliary feedback labels. The weighted
                # auxiliary residual backpropagates through the shared representation.
                weights={"is_click":.10,"is_like":.10,"is_follow":.05,"is_comment":.05,"is_forward":.05}
                aux_target=sum(w*aux_tr[k][ix] for k,w in weights.items())/sum(weights.values())
                grad=0.7*grad+0.3*(sigmoid(scores)-aux_target)
            elif mode=="cwm":
                dur=dur_tr[ix]; target=normalize_watch_time(play_tr[ix],dur); pred=sigmoid(scores)
                cens=ytr[ix]<1; grad=0.8*(pred-ytr[ix])+0.2*np.where(cens,np.minimum(0,pred-target),pred-target)
                raw_losses.append(float(np.mean((scores-play_tr[ix])**2)))
                normalized_losses.append(float(np.mean((pred-target)**2)))
                cwm_play.extend(play_tr[ix].tolist()); cwm_duration.extend(dur.tolist()); cwm_target.extend(target.tolist())
            gradient_sq += float(np.sum(np.asarray(grad, dtype=np.float64)**2))
            losses.append(float(np.mean(grad*grad))); m.apply_logit_gradient(Xtr[ix],grad)
        va=evaluate(users,yva,m.predict(Xva)); print(f"{mode} epoch {ep:02d} loss {np.mean(losses):.6f} validation {va}",flush=True)
        if va["primary"]>best+1e-5: best=va["primary"]; state=(m.V.copy(),m.W.copy(),m.b); bad=0
        else: bad+=1
        if bad>=patience: break
    actual_epochs = ep
    runtime_seconds = time.perf_counter() - start_time
    m.V,m.W,m.b=state; va=evaluate(users,yva,m.predict(Xva))
    out={"experiment":mode+"_fm","status":"success","split":"validation_only","test_access":False,
         "metrics":{k:float(v) for k,v in va.items()},"actual_epochs":actual_epochs,
         "runtime_seconds":runtime_seconds,"gradient_l2":float(np.sqrt(gradient_sq)),
         "parameter_delta_l2":float(np.sqrt(np.sum((state[0]-initial_state[0])**2)+np.sum((state[1]-initial_state[1])**2)+(state[2]-initial_state[2])**2))}
    if mode == "cwm":
        def st(values):
            a=np.asarray(values,dtype=float); return {"min":float(a.min()),"max":float(a.max()),"mean":float(a.mean()),"l2":float(np.linalg.norm(a))}
        out.update({"raw_loss":float(np.mean(raw_losses)),"normalized_loss":float(np.mean(normalized_losses)),
                    "play_time_ms_statistics":st(cwm_play),"duration_ms_statistics":st(cwm_duration),
                    "normalized_target_statistics":st(cwm_target)})
    if mode == "listwise":
        gv=np.asarray(listwise_diag["gradient_values"],dtype=float)
        lv=np.asarray(listwise_diag["loss_values"],dtype=float)
        out["listwise_diagnostics"]={"fragmented_user_groups":0,"zero_positive_groups":listwise_diag["zero_positive_groups"],
            "gradient_min":float(gv.min()),"gradient_max":float(gv.max()),"gradient_mean":float(gv.mean()),"gradient_l2":float(np.linalg.norm(gv)),
            "loss_mean":float(lv.mean()),"loss_max":float(lv.max()),"parameter_delta_l2":float(np.sqrt(np.sum((m.V-initial_state[0])**2)+np.sum((m.W-initial_state[1])**2)+(m.b-initial_state[2])**2))}
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["listwise","history","multitask","cwm"],required=True); ap.add_argument("--limit",type=int); ap.add_argument("--k",type=int,default=16); ap.add_argument("--lr",type=float,default=.001); ap.add_argument("--batch-size",type=int,default=8192); ap.add_argument("--max-epochs",type=int,default=40); ap.add_argument("--patience",type=int,default=4); ap.add_argument("--seed",type=int,default=0); ap.add_argument("--data-dir"); a=ap.parse_args()
    print(json.dumps(train(a.mode,a.limit,k=a.k,lr=a.lr,batch_size=a.batch_size,max_epochs=a.max_epochs,patience=a.patience,seed=a.seed,data_dir=a.data_dir),indent=2))
