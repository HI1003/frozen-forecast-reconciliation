"""Fit the manuscript's fixed HYB architecture and residual heads."""

import numpy as np
import torch

from src.data.hierarchy import Hierarchy
from src.strategies.hybrid_allocation import LEVELS
from src.evaluation.metrics import coherence_scale
from src.strategies.hybrid_weighting import combine
from src.strategies.registry import build_strategy
from src.support.runtime.environment import set_seed
from src.training.hybrid_weighting import EarlyStop
from src.training.losses import _epsilon_lagrangian, _normalized_constraint, _pred_and_coh
from src.training.model_selection import selection_key


def hierarchy(batch):
    return Hierarchy(batch['node_names'].tolist(), batch['S'], {
        level: (batch['bottom_idx'] if level == 'bottom' else np.flatnonzero(batch['level_codes'] == i))
        for i, level in enumerate(LEVELS)
    })


def apply_residual(head, raw, bottom):
    """Reuse the paper's mapping, scaling, links and summing matrix."""
    correction = head.mapping(head._norm(raw))
    if head.coherent_by_construction:
        return head._reconstruct(head._clip(bottom + correction * head.x_std[head.bottom_idx]))
    return head._clip(head._reconstruct(bottom) + correction * head.x_std)


def fit_anchor(model_factory, arrays, seed, decay, config, threads, expected_parameters):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = model_factory(arrays)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != expected_parameters:
        raise ValueError(f'Unexpected HYB parameter count: {parameters}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=decay)

    def tensor(name):
        return torch.as_tensor(arrays[name], dtype=torch.float32)

    summing = tensor('S')
    train_x, train_parts, train_y = (tensor(name) for name in ('x_train', 'p_train', 'y_train'))
    val_x, val_parts, val_y = (tensor(name) for name in ('x_val', 'p_val', 'y_val'))
    track = EarlyStop(config['patience'])
    history = []
    for epoch in range(1, config['max_epochs'] + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=shuffle)
        for index in order.split(config['batch_size']):
            prediction = combine(model(train_x[index]), train_parts[index], summing)
            loss = (prediction - train_y[index]).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            mae = float((combine(model(val_x), val_parts, summing) - val_y).abs().mean(dtype=torch.float64))
        history.append(dict(epoch=epoch, val_mae=mae))
        track.observe(epoch, mae, model)
        if track.stop_epoch is not None:
            break
    return track.state, dict(epoch=track.best_epoch, epochs=epoch, val_mae=track.best, parameters=parameters,
                             val_coherence_pct=0.0, feasible=None, history=history)


def budget_target(unit):
    return float(unit['value']) / 100 if unit['mode'] == 'budget' else None


def rank(unit, mae, coherence_pct):
    target = budget_target(unit)
    if target is None:
        return (mae,)
    return selection_key(coherence_pct / 100 <= target, mae, coherence_pct)


def residual_model(arrays, unit, config, hidden, device):
    tree = hierarchy(arrays)
    model = build_strategy(unit['head'], tree, arrays['raw_train'],
                           hidden=hidden, dropout=config['dropout']).to(device)
    del model.anchor
    widths = [layer.out_features for layer in model.mapping.modules() if isinstance(layer, torch.nn.Linear)]
    expected = [*hidden, tree.n] if unit['head'] == 'HYBN' else [tree.m]
    if widths != expected:
        raise ValueError(f'Unexpected {unit["head"]} layer widths: {widths}')
    return model


def fit_residual(arrays, anchor, unit, config, hidden, controller, *, device='cuda'):
    set_seed(unit['seed'])
    model = residual_model(arrays, unit, config, hidden, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=unit['decay'])
    scale = coherence_scale(arrays['y_train'], hierarchy(arrays))
    target = budget_target(unit)
    lam = float(unit['value']) if unit['mode'] == 'fixed' else 0.0

    def tensors(split):
        return tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in (
            arrays[f'raw_{split}'], anchor[split], arrays[f'y_{split}']))

    train_x, train_anchor, train_y = tensors('train')
    val_x, val_anchor, val_y = tensors('val')
    best, best_key, history = None, None, []
    for epoch in range(1, config['max_epochs'] + 1):
        model.train()
        order = torch.randperm(len(train_x)).to(device)
        coherence_sum = torch.zeros((), dtype=torch.float64, device=device)
        epoch_lambda = lam
        for index in order.split(config['batch_size']):
            prediction = apply_residual(model, train_x[index], train_anchor[index])
            if target is None and epoch_lambda == 0:
                loss = (prediction - train_y[index]).abs().mean()
            else:
                pred_loss, coherence = _pred_and_coh(model, prediction, train_y[index])
                if target is None:
                    loss = pred_loss + epoch_lambda * coherence
                else:
                    loss = _epsilon_lagrangian(pred_loss, coherence, epoch_lambda, scale, target)
                    coherence_sum.add_(coherence.detach() * len(index))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if target is not None:
            violation = _normalized_constraint(float(coherence_sum / len(train_x)), scale, target)
            lam = min(controller['lambda_max'], max(0.0, epoch_lambda + controller['rho'] * violation))

        model.eval()
        with torch.no_grad():
            prediction = apply_residual(model, val_x, val_anchor)
            pred_loss, coherence = _pred_and_coh(model, prediction, val_y)
            mae = float(pred_loss)
            coherence_pct = float(coherence) / scale * 100
        if not np.isfinite([mae, coherence_pct, lam]).all():
            raise ValueError(f'Nonfinite full-validation fit at epoch {epoch}')
        feasible = None if target is None else coherence_pct / 100 <= target
        point = dict(epoch=epoch, val_mae=mae, val_coherence_pct=coherence_pct,
                     feasible=feasible, lambda_used=epoch_lambda, next_lambda=lam)
        history.append(point)
        key = rank(unit, mae, coherence_pct)
        if best_key is None or key < best_key:
            best, best_key = point, key
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch - best['epoch'] >= config['patience']:
            break
    return state, dict(best, epochs=epoch, coherence_scale=scale, history=history,
                       parameters=sum(p.numel() for p in model.parameters()))
