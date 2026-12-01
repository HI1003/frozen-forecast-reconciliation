"""Frozen inputs and receipts for the HYB reader run."""

from contextlib import contextmanager
import csv
import io
import os
from pathlib import Path
import tempfile

from scripts.experiments.experiment_storage import read, sha, write


ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def locked(path):
    from src.support.storage.locking import lock_file, unlock_file

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', encoding='utf-8') as stream:
        lock_file(stream, blocking=False)
        try:
            yield
        finally:
            unlock_file(stream)


def cells(protocol):
    return [dict(dataset=dataset, base=base, lead=lead)
            for dataset, cfg in protocol['datasets'].items()
            for base in protocol['bases'] for lead in cfg['leads']]


def cell_id(cell):
    return f"{cell['dataset']}/{cell['base']}/h{cell['lead']:02d}"


def load_data(dataset, protocol):
    from src.data.datasets import load_config, load_dataset

    data = load_dataset(load_config(ROOT / 'configs/data' / f'{dataset}.yaml'), ROOT)
    shape = protocol['datasets'][dataset]
    origins = data.origins()
    expected = (shape['horizon'], shape['nodes'], shape['bottom'],
                shape['train_origins'], shape['val_origins'])
    observed = (data.predict_len, data.hierarchy.n, data.hierarchy.m,
                len(origins.train), len(origins.val))
    if (observed != expected or data.eval_steps != shape['leads']
            or data.cfg['train_frac'] != 0.8 or data.cfg['val_frac'] != 0.1
            or data.cfg['origin_stride'] != dict(train=1, val=1, test=1)):
        raise ValueError(f'{dataset}: split, lead or hierarchy drift: {observed} != {expected}')
    return data


def load_pair(path, data, base, leads):
    from src.base_forecasts.registry import get_base
    from src.support.storage.forecasts import load_base_forecasts

    meta_path = path.with_suffix('.meta.json')
    meta = read(meta_path)
    expected = dict(values_fingerprint=data.values_fingerprint,
                    checkpoint_revision=get_base(base).revision, n_nodes=data.hierarchy.n,
                    origin_stride=data.cfg['origin_stride'])
    for field, value in expected.items():
        if meta.get(field) != value:
            raise ValueError(f'{meta_path}: {field} is {meta.get(field)!r}, expected {value!r}')
    if not meta.get('fingerprint'):
        raise ValueError(f'{meta_path}: missing cache fingerprint')
    arrays = load_base_forecasts(path, data, base, segments=('train', 'val'), leads=tuple(leads))
    return meta, arrays


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with atomic_file(path) as stream:
        text = io.StringIO()
        writer = csv.DictWriter(text, fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.write(text.getvalue().encode('utf-8'))


def write_torch(path, obj):
    import torch

    with atomic_file(path) as stream:
        torch.save(obj, stream)


def result_record(path):
    receipt = read(path / 'result.json')
    for name, digest in receipt['files'].items():
        if sha(path / name) != digest:
            raise ValueError(f'Artifact changed: {path / name}')
    return receipt
