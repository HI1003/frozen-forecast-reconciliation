"""Time the learned HYB family on the same frozen inputs used for scoring."""

import argparse
from pathlib import Path

import torch

from scripts.reconciliation.freeze_selections import require_joint
from scripts.reconciliation.hyb_family import train as training
from scripts.reconciliation.hyb_family.evaluate import feature_transform, row_key
from scripts.reconciliation.hyb_family.fit import hierarchy, residual_model
from scripts.reconciliation.hyb_family.model import make_model
from scripts.reconciliation.storage import read, sha, write
from src.reconciliation.evaluation.timing import time_passes, verify_timing
from src.reconciliation.strategies.hybrid_allocation import LayerAllocation
from src.support.storage.forecasts import read_frozen_inputs


def predictor(arrays, anchor, row, device):
    tree = hierarchy(arrays)
    features = feature_transform(arrays, tree)
    allocation = LayerAllocation(tree.S, tree.level_index)
    model = make_model(arrays)
    model.load_state_dict(training.load_checkpoint(anchor), strict=True)
    model.eval().to(device)
    head = None
    unit = row['unit']
    if unit['head'] != 'HYB':
        head = residual_model(arrays, unit, training.CONFIG,
                              training.PLAN['residual_widths'][unit['dataset']], device)
        head.load_state_dict(training.load_checkpoint(row), strict=True)
        head.eval()

    @torch.inference_mode()
    def predict(raw):
        parts = torch.as_tensor(allocation.components(raw), dtype=torch.float32, device=device)
        converted = torch.as_tensor(features.transform(raw), dtype=torch.float32, device=device)
        bottom = (model(converted) * parts).sum(-1)
        if head is None:
            return bottom.cpu().numpy().astype('float64') @ tree.S.T
        raw_tensor = torch.as_tensor(raw, dtype=torch.float32, device=device)
        return head(raw_tensor, bottom).cpu().numpy()

    return predict


def measure(run, device):
    require_joint(run.parent)
    training.RUN = run
    manifest = read(run/'test/manifest.json')
    if (manifest['selection_sha256'] != sha(run/'selection.json')
            or manifest['test_started_sha256'] != sha(run/'test.started.json')
            or manifest['preflight_sha256'] != sha(run/'test.preflight.json')):
        raise ValueError('Learned HYB timing requires completed frozen scoring')
    inputs = read(run/'inputs.json')
    if inputs['source_hashes'] != training.source_hashes():
        raise ValueError('Learned HYB fit sources changed')
    if inputs['torch'] != str(torch.__version__):
        raise ValueError('Learned HYB timing requires the fitting PyTorch version')
    for name, digest in manifest['files'].items():
        if sha(run/'test'/name) != digest:
            raise ValueError(f'Changed test output: {name}')
    for archive in inputs['archives'].values():
        path = Path(archive['path'])
        if sha(path) != archive['sha256'] or sha(path.with_suffix('.meta.json')) != archive['metadata_sha256']:
            raise ValueError('Frozen forecasts changed')
    selection = read(run/'selection.json')
    index = {row_key(row['unit']): row for row in selection['rows']}
    output = run/'timing'
    output.mkdir(exist_ok=True)
    for key, cell in training.CELLS.items():
        arrays = training.load_cell(key, inputs)
        dataset, base, lead = cell['dataset'], cell['base'], cell['lead']
        digest = manifest['windows'][dataset]['origin_indices_sha256']
        raw = read_frozen_inputs(inputs['archives'][f'{dataset}/{base}']['path'], digest, lead=lead)
        for seed in training.PLAN['seeds']:
            anchor = index[key, seed, 'HYB', 'standard', '0']
            for head, mode in (('HYB', 'standard'), ('HYBL', 'standard'), ('HYBN', 'fixed')):
                path = output/f"{dataset}-{base}-h{lead}-{seed}-{head}.json"
                row = index[key, seed, head, mode, '0']
                if path.exists():
                    verify_timing(read(path), row['unit'], device)
                    continue
                results = time_passes(predictor(arrays, anchor, row, device), raw, device)
                write(path, dict(unit=row['unit'], **results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run = args.run.resolve()
    if run.name != 'learned_hyb' or not run.is_relative_to(training.ROOT/'runs'):
        parser.error('--run must be a learned_hyb subdirectory under runs')
    with training.locked(run/'run.lock'):
        measure(run, args.device)


if __name__ == '__main__':
    main()
