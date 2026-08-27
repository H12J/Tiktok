"""安全的 validation-only runner for KuaiRand-Pure.

只保留 train/valid rows；test split 不建立、不評估、不輸出。
官方 evaluate.py 與 baseline.py 均不修改。
"""
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KIT = os.path.join(ROOT, "kuairand-starter-kit")
DATA = os.path.join(KIT, "KuaiRand-Pure", "data")
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "outputs")
sys.path.insert(0, KIT)
from baseline import FM
from data import encode
from evaluate import evaluate
from data_path import resolve_data_dir


def load_train_valid(data_dir):
    vid2author = {}
    with open(os.path.join(data_dir, "video_features_basic_pure.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            vid2author[r["video_id"]] = r["author_id"]
    # Keep only development partitions. No test container is created.
    splits = {"train": [], "valid": []}
    for filename in ("log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv"):
        with open(os.path.join(data_dir, filename), encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                date = int(r["date"])
                name = "train" if 20220408 <= date <= 20220421 else "valid" if 20220422 <= date <= 20220428 else None
                if name is None:
                    continue
                splits[name].append((date, r["user_id"], r["video_id"], vid2author.get(r["video_id"], "UNK"),
                                     r["tab"], float(r["duration_ms"]), 1 if r["long_view"] != "0" else 0))
    return splits


def run(seed=0, epochs=40, patience=4, data_dir=None, k=16, lr=0.001,
        batch_size=8192, max_epochs=None):
    if max_epochs is not None: epochs = max_epochs
    splits = load_train_valid(resolve_data_dir(data_dir))
    enc, dim = encode({**splits, "test": []})
    Xtr, ytr, _ = enc["train"]
    Xva, yva, uva = enc["valid"]
    model = FM(dim, k=k, lr=lr, seed=seed)
    rng = np.random.default_rng(seed)
    best = -1.0
    best_state = None
    bad = 0
    history = []; gradient_sq=0.0; initial_state=(model.V.copy(),model.W.copy(),np.float32(model.b)); start_time=time.perf_counter()
    for epoch in range(1, epochs + 1):
        idx = rng.permutation(len(ytr))
        losses = []
        for i in range(0, len(idx), batch_size):
            bx,by=Xtr[idx[i:i+batch_size]],ytr[idx[i:i+batch_size]]
            z=model.predict(bx); gradient_sq += float(np.sum((1/(1+np.exp(-np.clip(z,-30,30)))-by)**2)); losses.append(model.step(bx,by))
        metrics = evaluate(uva, yva, model.predict(Xva))
        history.append(metrics)
        print(f"epoch {epoch:02d} | loss {np.mean(losses):.4f} | validation {metrics}", flush=True)
        if metrics["primary"] > best + 1e-5:
            best = metrics["primary"]
            best_state = (model.V.copy(), model.W.copy(), np.float32(model.b))
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.V, model.W, model.b = best_state
    final = {key: float(value) for key, value in
             evaluate(uva, yva, model.predict(Xva)).items()}
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "validation_best_fm.npz"), V=model.V, W=model.W, b=model.b)
    runtime_seconds=time.perf_counter()-start_time
    parameter_delta=float(np.sqrt(np.sum((best_state[0]-initial_state[0])**2)+np.sum((best_state[1]-initial_state[1])**2)+(best_state[2]-initial_state[2])**2))
    record = {"iteration": 0, "split": "validation_only", "seed": seed, "metrics": final,
              "actual_epochs": len(history), "test_access": False, "timestamp": time.time(),
              "k":k,"lr":lr,"batch_size":batch_size,"max_epochs":epochs,"patience":patience,
              "runtime_seconds":runtime_seconds,"gradient_l2":float(np.sqrt(gradient_sq)),"parameter_delta_l2":parameter_delta}
    with open(os.path.join(RUNS, "validation_only_iteration_000.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return record


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--k",type=int,default=16); ap.add_argument("--lr",type=float,default=.001); ap.add_argument("--batch-size",type=int,default=8192); ap.add_argument("--max-epochs",type=int,default=40); ap.add_argument("--patience",type=int,default=4); ap.add_argument("--seed",type=int,default=0)
    a = ap.parse_args(); run(data_dir=a.data_dir,k=a.k,lr=a.lr,batch_size=a.batch_size,max_epochs=a.max_epochs,patience=a.patience,seed=a.seed)
