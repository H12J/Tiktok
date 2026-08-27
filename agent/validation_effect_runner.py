"""Validation-only orchestration for the six formal experiments.

This runner owns configuration and artifact logging only.  Training remains in
the existing formal trainers; no loss or training loop is reimplemented here.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from agent.data_path import resolve_data_dir
from agent.validation_only import run as run_baseline
from agent.experiments.bpr_fm import run as run_bpr
from agent.formal_trainer import train as run_formal

SETTINGS = {
    "seed": 0,
    "k": 16,
    "lr": 0.001,
    "batch_size": 8192,
    "max_epochs": 40,
    "patience": 4,
    "split": "validation_only",
    "selection_metric": "primary",
}
EXPERIMENTS = ["baseline_fm", "bpr_fm", "listwise_fm", "history_fm",
               "multitask_fm", "cwm_fm"]


def _invoke(name, data_dir):
    if name == "baseline_fm":
        return run_baseline(seed=SETTINGS["seed"], k=SETTINGS["k"],
                            lr=SETTINGS["lr"], batch_size=SETTINGS["batch_size"],
                            max_epochs=SETTINGS["max_epochs"], patience=SETTINGS["patience"],
                            data_dir=data_dir)
    if name == "bpr_fm":
        return run_bpr(max_epochs=SETTINGS["max_epochs"], k=SETTINGS["k"],
                       lr=SETTINGS["lr"], batch_size=SETTINGS["batch_size"],
                       patience=SETTINGS["patience"], seed=SETTINGS["seed"],
                       data_dir=data_dir)
    mode = name[:-3]
    return run_formal(mode=mode, k=SETTINGS["k"], lr=SETTINGS["lr"],
                      batch_size=SETTINGS["batch_size"],
                      max_epochs=SETTINGS["max_epochs"], patience=SETTINGS["patience"],
                      seed=SETTINGS["seed"], data_dir=data_dir)


def _record(name, returned, status="success", error=None):
    metrics = returned.get("metrics", {}) if isinstance(returned, dict) else {}
    record = {"experiment": name, "status": status,
              "split": SETTINGS["split"], "test_access": False,
              "seed": SETTINGS["seed"], "k": SETTINGS["k"],
              "learning_rate": SETTINGS["lr"], "batch_size": SETTINGS["batch_size"],
              "max_epochs": SETTINGS["max_epochs"], "patience": SETTINGS["patience"],
              "actual_epochs": returned.get("actual_epochs", "N/A"),
              "GAUC": metrics.get("GAUC", "N/A"),
              "nDCG@5": metrics.get("nDCG@5", "N/A"),
              "primary": metrics.get("primary", "N/A"),
              "gradient_l2": returned.get("gradient_l2", "N/A"),
              "parameter_delta_l2": returned.get("parameter_delta_l2", "N/A"),
              "runtime_seconds": returned.get("runtime_seconds", "N/A")}
    if name == "cwm_fm":
        for key in ("raw_loss", "normalized_loss", "play_time_ms_statistics",
                    "duration_ms_statistics", "normalized_target_statistics"):
            record[key] = returned.get(key, "N/A")
    if error is not None:
        record["error"] = error
    return record


def run(data_dir=None):
    data_dir = resolve_data_dir(data_dir)
    runs_dir = os.path.join(ROOT, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    total_log = os.path.join(runs_dir, "validation_effect.log")
    records = []
    with open(total_log, "w", encoding="utf-8") as combined:
        combined.write(json.dumps({"settings": {**SETTINGS, "data_dir": data_dir}}, ensure_ascii=False) + "\n")
        for name in EXPERIMENTS:
            buffer = io.StringIO()
            started = time.perf_counter()
            try:
                with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                    returned = _invoke(name, data_dir)
                record = _record(name, returned)
            except Exception as exc:
                record = _record(name, {}, status="failed", error=f"{type(exc).__name__}: {exc}")
            text = buffer.getvalue()
            elapsed = time.perf_counter() - started
            if record["runtime_seconds"] == "N/A":
                record["runtime_seconds"] = elapsed
            header = f"\n=== {name} ===\n"
            combined.write(header + text + json.dumps(record, ensure_ascii=False) + "\n")
            with open(os.path.join(runs_dir, f"validation_effect_{name}.log"), "w", encoding="utf-8") as fh:
                fh.write(header + text + json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            records.append(record)
            print(json.dumps(record, ensure_ascii=False))
    output = {"settings": {**SETTINGS, "data_dir": data_dir}, "experiments": records}
    with open(os.path.join(runs_dir, "validation_effect_results.json"), "w", encoding="utf-8") as fh:
        json.dump(output, fh, ensure_ascii=False, indent=2)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    run(args.data_dir)
