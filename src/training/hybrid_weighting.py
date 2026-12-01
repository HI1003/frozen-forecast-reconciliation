"""Fit one HYB weighting candidate without using test forecasts or targets."""
from dataclasses import dataclass

import numpy as np
import torch

from src.strategies.hybrid_weighting import WeightNetwork, combine


def validation_halves(origins, train_end, val_end, horizon):
    boundary = train_end + (val_end - train_end) // 2
    front = origins + horizon < boundary
    back = origins + 1 >= boundary
    if not front.any() or not back.any():
        raise ValueError('both validation halves must contain complete forecast windows')
    return front, back, boundary


def origin_losses(errors, level_codes):
    """Original-scale absolute error by origin, first all nodes then four levels."""
    return np.column_stack([errors.mean(axis=1), *(
        errors[:, level_codes == level].mean(axis=1) for level in range(4)
    )])


def summarize_weights(weights, *, n_bottom):
    weights = np.broadcast_to(weights, (len(weights), n_bottom, 4))
    return {
        'mean': weights.mean(axis=(0, 1)).tolist(),
        'std': weights.std(axis=(0, 1)).tolist(),
        'q05_q50_q95': np.quantile(weights, [0.05, 0.5, 0.95], axis=(0, 1)).tolist(),
        'series_mean': weights.mean(axis=0).tolist(),
        'series_std_over_origins': weights.std(axis=0).tolist(),
    }


@dataclass
class EarlyStop:
    patience: int
    best: float = float('inf')
    best_epoch: int = 0
    stop_epoch: int | None = None
    state: dict | None = None

    def observe(self, epoch, loss, model):
        if self.stop_epoch is not None:
            return
        if not np.isfinite(loss):
            raise ValueError(f'nonfinite validation loss at epoch {epoch}')
        if loss < self.best:
            self.best = loss
            self.best_epoch = epoch
            self.state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        if epoch - self.best_epoch >= self.patience:
            self.stop_epoch = epoch


def fit_dynamic(batch, candidate, seed, weight_decay, cfg, device):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    dev = torch.device(device)

    def tensor(key, dtype=torch.float32):
        return torch.as_tensor(batch[key], dtype=dtype, device=dev)

    summing = tensor('S')
    train_x, train_p, train_y = (tensor(key) for key in ('x_train', 'p_train', 'y_train'))
    val_x, val_p, val_y = (tensor(key) for key in ('x_val', 'p_val', 'y_val'))
    front = tensor('front', torch.bool)
    model = WeightNetwork(train_x.shape[1], summing.shape[1],
                          candidate['structure'], candidate['width']).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
                                  weight_decay=weight_decay)
    tracks = {name: EarlyStop(cfg['patience']) for name in ('main', 'forward')}
    history = []
    for epoch in range(1, cfg['max_epochs'] + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=shuffle).to(dev)
        running = torch.zeros((), dtype=torch.float64, device=dev)
        for idx in order.split(cfg['batch_size']):
            prediction = combine(model(train_x[idx]), train_p[idx], summing)
            loss = (prediction - train_y[idx]).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += loss.detach() * len(idx)

        model.eval()
        with torch.no_grad():
            errors = (combine(model(val_x), val_p, summing) - val_y).abs()
            scores = torch.stack((running / len(train_x), errors.mean(dtype=torch.float64),
                                  errors[front].mean(dtype=torch.float64))).cpu().tolist()
        if not np.isfinite(scores).all():
            raise ValueError(f'nonfinite training or validation loss at epoch {epoch}')
        history.append(dict(epoch=epoch, online_train_mae=scores[0],
                            full_val_mae=scores[1], front_val_mae=scores[2]))
        tracks['main'].observe(epoch, scores[1], model)
        tracks['forward'].observe(epoch, scores[2], model)
        if all(track.stop_epoch is not None for track in tracks.values()):
            break

    records = {}
    for name, track in tracks.items():
        model.load_state_dict(track.state)
        with torch.no_grad():
            weights = model(val_x)
            errors = (combine(weights, val_p, summing) - val_y).abs().cpu().numpy()
            train_total = torch.zeros((), dtype=torch.float64, device=dev)
            for start in range(0, len(train_x), cfg['batch_size']):
                block = slice(start, start + cfg['batch_size'])
                pred = combine(model(train_x[block]), train_p[block], summing)
                train_total += (pred - train_y[block]).abs().sum(dtype=torch.float64)
        losses = origin_losses(errors.astype(np.float64), batch['level_codes'])
        mask = batch['back'] if name == 'forward' else slice(None)
        records[name] = {
            'selection_mae': track.best, 'best_epoch': track.best_epoch,
            'stop_epoch': track.stop_epoch or epoch,
            'train_mae': float(train_total / train_y.numel()),
            'state': track.state, 'losses': losses,
            'weight_distribution': summarize_weights(weights.cpu().numpy()[mask],
                                                     n_bottom=summing.shape[1]),
        }
    return dict(tracks=records, history=history, epochs_run=epoch,
                parameters=sum(p.numel() for p in model.parameters()))
