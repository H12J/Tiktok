import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agent"))

from agent.data_path import resolve_data_dir
from agent.headroom_module_registry import MODULES, build
from agent.formal_trainer import listwise_user_batches
from agent.modules.loss_adapter import listwise_loss, listwise_logit_gradient
import numpy as np


def test_data_path_precedence(monkeypatch, tmp_path):
    env_path = tmp_path / "env-data"
    env_path.mkdir()
    monkeypatch.setenv("KUAIRAND_DATA_DIR", str(env_path))
    assert resolve_data_dir() == str(env_path)
    cli_path = tmp_path / "cli-data"
    assert resolve_data_dir(str(cli_path)) == str(cli_path)


def test_all_headroom_modules_load():
    assert set(MODULES) == {"bpr_loss", "listwise_loss", "history_features",
                            "multitask", "censored_watch_time"}
    for name in MODULES:
        assert build(name).name == name


def test_validation_loader_has_no_test_split():
    source = (ROOT / "agent" / "validation_only.py").read_text(encoding="utf-8")
    assert 'splits = {"train": [], "valid": []}' in source
    assert 'splits["test"]' not in source


def test_smoke_is_validation_only_and_uses_configurable_data_path():
    source = (ROOT / "agent" / "headroom_integration_smoke.py").read_text(encoding="utf-8")
    assert 'resolve_data_dir()' in source
    assert 'load_train_valid' in source
    assert 'load_rich' in source
    assert 'test_access' in source

def test_listwise_batches_keep_users_intact():
    users = ["a", "a", "b", "b", "b", "c"]
    batches = listwise_user_batches(users, 5, np.random.default_rng(0))
    assert {users[i] for b in batches for i in b} == set(users)
    for user in set(users):
        assert sum(user in {users[i] for i in b} for b in batches) == 1

def test_zero_positive_list_has_no_gradient():
    assert np.all(listwise_logit_gradient(np.array([0., 0.]), np.array([.1, .2])) == 0)

def test_listwise_gradient_matches_finite_difference():
    y=np.array([1.,0.,0.]); s=np.array([.2,-.1,.3]); eps=1e-5
    analytic=listwise_logit_gradient(y,s); finite=[]
    for i in range(3):
        a=s.copy(); b=s.copy(); a[i]+=eps; b[i]-=eps
        finite.append((listwise_loss(y,a)-listwise_loss(y,b))/(2*eps))
    assert np.allclose(analytic, finite, atol=1e-5)
