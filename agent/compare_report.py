"""Run the independent validation-only models and write a comparison report."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = os.environ.get("KUAIRAND_DATA_DIR", str(ROOT / "kuairand-starter-kit/KuaiRand-Pure/data"))
CONFIG = {
    "baseline": ("agent/validation_only.py", "pointwise log loss", 40, 4, 5),
    "BPR": ("agent/experiments/bpr_fm.py", "BPR pairwise loss", 12, 3, 5),
    "Listwise": ("agent/formal_trainer.py --mode listwise", "listwise softmax gradient", 8, 3, 8),
    "History": ("agent/formal_trainer.py --mode history", "pointwise log loss + history features", 8, 3, 8),
    "Multi-task": ("agent/formal_trainer.py --mode multitask", "weighted main + auxiliary gradient", 8, 3, 8),
    "CWM": ("agent/formal_trainer.py --mode cwm", "normalized censored watch-time gradient", 8, 3, 8),
}

def metrics(text):
    objs = re.findall(r"\{\s*\"(?:iteration|experiment)\".*?\n\}", text, re.S)
    for raw in reversed(objs):
        try:
            obj=json.loads(raw)
            if "metrics" in obj: return obj
        except json.JSONDecodeError: pass
    raise RuntimeError("could not parse validation metrics")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--output", default="runs/comparison_report.json"); a=ap.parse_args()
    env=os.environ.copy(); env["KUAIRAND_DATA_DIR"]=DATA
    rows=[]
    for name,(command,loss,epochs,patience,features) in CONFIG.items():
        start=time.time(); proc=subprocess.run([sys.executable,"-u",*command.split(),"--data-dir",DATA],cwd=ROOT,text=True,capture_output=True,env=env)
        if proc.returncode: raise RuntimeError(f"{name} failed:\n{proc.stdout}\n{proc.stderr}")
        obj=metrics(proc.stdout+proc.stderr); m=obj["metrics"]
        row={"model":name,"split":"train/valid (validation-only)","data_path":DATA,"seed":0,"k":16,"learning_rate":0.001,"batch_size":8192,"epochs_configured":epochs,"epochs_run":obj.get("epochs",epochs),"patience":patience,"optimizer":"Adam-style bias-corrected updates","loss":loss,"feature_dimension":features,"training_rows":"full train","validation_rows":"full valid","GAUC":m.get("GAUC"),"nDCG@5":m.get("nDCG@5"),"primary":m.get("primary"),"runtime_seconds":round(time.time()-start,2),"gradient_l2":"N/A (runner does not expose it)","parameter_delta_l2":"N/A (runner does not expose it)","test_access":obj.get("test_access",False)}
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    md=out.with_suffix(".md"); cols=["model","split","seed","k","learning_rate","batch_size","epochs_run","patience","loss","feature_dimension","GAUC","nDCG@5","primary","runtime_seconds","gradient_l2","parameter_delta_l2"]
    md.write_text("# Validation-only comparison\n\n"+"| "+" | ".join(cols)+" |\n|"+"---|"*len(cols)+"\n"+"\n".join("| "+" | ".join(str(r[c]) for c in cols)+" |" for r in rows)+"\n",encoding="utf-8")
    print(f"wrote {out} and {md}")
if __name__=="__main__": main()
