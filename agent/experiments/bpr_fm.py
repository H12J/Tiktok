"""Official-data BPR FM experiment; validation-only development entrypoint."""
import json, os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KIT = os.path.join(ROOT, "kuairand-starter-kit")
sys.path.insert(0, KIT)
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from baseline import FM, sigmoid
from evaluate import evaluate
from validation_only import load_train_valid
from modules.loss_adapter import bpr_loss
from data_path import resolve_data_dir

DATA = resolve_data_dir()

class BPRFM(FM):
    def step_bpr(self, Xp, Xn):
        zp, Ep, Sp = self.logits(Xp); zn, En, Sn = self.logits(Xn)
        b = len(zp)
        g = (sigmoid(zn - zp) / max(b, 1)).astype(np.float32)
        gVp = np.zeros_like(self.V); gVn = np.zeros_like(self.V)
        gWp = np.zeros_like(self.W); gWn = np.zeros_like(self.W)
        np.add.at(gWp, Xp, -g[:, None]); np.add.at(gWn, Xn, g[:, None])
        np.add.at(gVp, Xp, -g[:, None, None] * (Sp[:, None, :] - Ep))
        np.add.at(gVn, Xn,  g[:, None, None] * (Sn[:, None, :] - En))
        gV, gW = gVp + gVn + self.l2 * self.V, gWp + gWn + self.l2 * self.W
        self.t += 1; b1, b2, eps = .9, .999, 1e-8
        for P, G, M, VV in ((self.V,gV,self.mV,self.vV),(self.W,gW,self.mW,self.vW)):
            M *= b1; M += (1-b1)*G; VV *= b2; VV += (1-b2)*(G*G)
            P -= self.lr*(M/(1-b1**self.t))/(np.sqrt(VV/(1-b2**self.t))+eps)
        self.b -= self.lr * (g.sum() - g.sum())
        return bpr_loss(zp, zn)

def run(epochs=40, bs=8192, patience=4, seed=0, data_dir=None,
        max_epochs=None, k=16, lr=0.001, batch_size=None):
    if max_epochs is not None: epochs = max_epochs
    if batch_size is not None: bs = batch_size
    splits = load_train_valid(resolve_data_dir(data_dir))
    sys.path.insert(0, KIT)
    from data import encode
    enc, dim = encode({**splits, "test": []})
    Xtr, ytr, _ = enc["train"]; Xva, yva, users = enc["valid"]
    model = BPRFM(dim, k=k, lr=lr, seed=seed); rng=np.random.default_rng(seed)
    best=-1.; best_state=None; bad=0; gradient_sq=0.0
    initial_state=(model.V.copy(),model.W.copy(),np.float32(model.b)); start_time=time.perf_counter()
    for ep in range(1, epochs+1):
        pos=np.flatnonzero(ytr>0); neg=np.flatnonzero(ytr<=0)
        n=min(len(pos),len(neg)); rng.shuffle(pos); rng.shuffle(neg); losses=[]
        for i in range(0,n,bs):
            end = min(i + bs, n)
            zp=model.predict(Xtr[pos[i:end]]); zn=model.predict(Xtr[neg[i:end]])
            gradient_sq += float(2*np.sum(sigmoid(zn-zp)**2))
            losses.append(model.step_bpr(Xtr[pos[i:end]], Xtr[neg[i:end]]))
        va=evaluate(users,yva,model.predict(Xva)); print(f"epoch {ep:02d} | bpr_loss {np.mean(losses):.5f} | validation {va}",flush=True)
        if va['primary'] > best+1e-5: best=va['primary']; best_state=(model.V.copy(),model.W.copy(),model.b); bad=0
        else: bad+=1
        if bad>=patience: break
    model.V,model.W,model.b=best_state; va=evaluate(users,yva,model.predict(Xva))
    runtime_seconds=time.perf_counter()-start_time
    parameter_delta=float(np.sqrt(np.sum((best_state[0]-initial_state[0])**2)+np.sum((best_state[1]-initial_state[1])**2)+(best_state[2]-initial_state[2])**2))
    result={"experiment":"bpr_fm","status":"success","split":"validation_only","test_access":False,
            "metrics":{k:float(v) for k,v in va.items()},"baseline_primary":0.6015,
            "delta_primary":float(va['primary']-.6015),"actual_epochs":ep,
            "runtime_seconds":runtime_seconds,"gradient_l2":float(np.sqrt(gradient_sq)),
            "parameter_delta_l2":parameter_delta}
    os.makedirs(os.path.join(ROOT,"runs"),exist_ok=True)
    with open(os.path.join(ROOT,"runs","bpr_fm_result.json"),"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2)); return result

if __name__ == "__main__":
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--k",type=int,default=16); ap.add_argument("--lr",type=float,default=.001); ap.add_argument("--batch-size",type=int,default=8192); ap.add_argument("--max-epochs",type=int,default=40); ap.add_argument("--patience",type=int,default=4); ap.add_argument("--seed",type=int,default=0); a=ap.parse_args(); run(max_epochs=a.max_epochs,k=a.k,lr=a.lr,batch_size=a.batch_size,patience=a.patience,seed=a.seed,data_dir=a.data_dir)
