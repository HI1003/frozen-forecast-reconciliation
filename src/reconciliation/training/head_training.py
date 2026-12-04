"""Train coherent BU/TD corrections with validation-only checkpoint selection."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.reconciliation.strategies.common import ReconciliationHead
from src.data.hierarchy import Hierarchy
from src.reconciliation.training.losses import _dataset_l1
from src.support.runtime.environment import set_seed


@dataclass
class HeadTrainConfig:
    lr: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 200
    patience: int = 30
    weight_decay: float = 0.0         # decoupled (AdamW); regularizes trainable parameters
    hidden: tuple = (256, 128)
    dropout: float = 0.1
    device: str = "cpu"
    seed: int = 42


def train_head(
    head_name: str,
    hier: Hierarchy,
    yhat_train: np.ndarray, ytrue_train: np.ndarray,   # (N, n) one step, original scale
    yhat_val: np.ndarray, ytrue_val: np.ndarray,
    nonneg: bool,
    cfg: HeadTrainConfig,
    *, head_factory=None, record_history: bool = False,
) -> tuple[ReconciliationHead, dict]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    x_mean, x_std = yhat_train.mean(axis=0), yhat_train.std(axis=0)
    if head_factory is None:
        from src.reconciliation.strategies.registry import _construct
        if not nonneg:
            raise ValueError('Final paper strategies require nonnegative reconciled outputs')
        head = _construct(head_name, hier, x_mean, x_std, yhat_train,
                          cfg.hidden, cfg.dropout).to(device)
    else:
        # A supplied factory lets direct/residual controls share the same loop.
        head = head_factory(x_mean, x_std).to(device)

    params = [p for p in head.parameters() if p.requires_grad]
    if not params:  # direct heads: nothing to train
        selected_train_l1 = _dataset_l1(
            head, yhat_train, ytrue_train, device, cfg.batch_size
        )
        selected_val_l1 = _dataset_l1(
            head, yhat_val, ytrue_val, device, cfg.batch_size
        )
        return head.eval(), {
            "epochs": 0,
            "best_val": selected_val_l1,
            "best_epoch": 0,
            "epochs_run": 0,
            "selected_train_l1": selected_train_l1,
            "selected_val_l1": selected_val_l1,
            "feasible": True,
        }

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    Xtr = torch.tensor(yhat_train, dtype=torch.float32)
    Ttr = torch.tensor(ytrue_train, dtype=torch.float32)
    Xva = torch.tensor(yhat_val, dtype=torch.float32, device=device)
    Tva = torch.tensor(ytrue_val, dtype=torch.float32, device=device)

    best = {"val": float("inf"), "state": None, "epoch": 0}
    bad = 0
    N = Xtr.shape[0]
    epochs_run = 0
    history = []

    for epoch in range(cfg.max_epochs):
        epoch_started = time.perf_counter()
        pred_sum = 0.0
        epochs_run = epoch + 1
        head.train()
        perm = torch.randperm(N)
        for i in range(0, N, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            xb, tb = Xtr[idx].to(device), Ttr[idx].to(device)
            ytilde = head(xb)
            loss = (ytilde - tb).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if record_history:
                pred_sum += float(loss.detach()) * len(idx)

        head.eval()
        with torch.no_grad():
            ytilde_v = head(Xva)
            val_pred = (ytilde_v - Tva).abs().mean().item()

        if record_history:
            if not np.isfinite([pred_sum, val_pred]).all():
                raise ValueError('Non-finite training trajectory')
            history.append(dict(epoch=epoch+1, online_train_l1=pred_sum/N,
                                val_l1=val_pred, val_coherence_fraction=0.0,
                                epoch_s=time.perf_counter()-epoch_started))
        if best['state'] is None or val_pred < best['val']:
            best = dict(val=val_pred, state=copy.deepcopy(head.state_dict()), epoch=epoch)
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best["state"] is not None:
        head.load_state_dict(best["state"])
    head.eval()

    selected_train_l1 = _dataset_l1(
        head, yhat_train, ytrue_train, device, cfg.batch_size
    )
    selected_val_l1 = _dataset_l1(
        head, yhat_val, ytrue_val, device, cfg.batch_size
    )

    best_epoch = best["epoch"] + 1
    info = {
        "epochs": best_epoch,
        "best_val": best["val"],
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "selected_train_l1": selected_train_l1,
        "selected_val_l1": selected_val_l1,
        "feasible": True,
    }
    if record_history:
        info['history'] = history
    return head, info
