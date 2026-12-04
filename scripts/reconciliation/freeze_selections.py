"""Bind both validation selections to the same four frozen forecast archives."""

import argparse
from pathlib import Path

from scripts.reconciliation import storage
from scripts.reconciliation.protocol import ROOT


def binding(root):
    names = ('batch/run.json', 'batch/selection.json', 'learned_hyb/inputs.json',
             'learned_hyb/selection.json', 'learned_hyb/test.preflight.json')
    return {name: storage.sha(root / name) for name in names}


def freeze(root):
    from scripts.reconciliation.hyb_family.support import locked

    batch, hybrid = root / 'batch', root / 'learned_hyb'
    with storage.run_lock(batch), locked(hybrid / 'run.lock'):
        if any((run / 'test.started.json').exists() for run in (batch, hybrid)):
            raise ValueError('Test access has already started')
        record = storage.verify_run(batch)
        selection = storage.selection(batch)
        review = storage.read(hybrid / 'test.preflight.json')
        inputs = storage.read(hybrid / 'inputs.json')
        if selection['test_used'] is not False or review['test_used'] is not False:
            raise ValueError('Expected validation-only decisions')
        for name in ('selection.json', 'inputs.json', 'validation.csv', 'anchors.json'):
            if storage.sha(hybrid / name) != review['seal'][name]:
                raise ValueError(f'Learned HYB preflight no longer binds {name}')
        archives = {}
        for key, archive in record['inputs'].items():
            metadata = str(Path(archive).with_suffix('.meta.json'))
            archives[key] = dict(path=archive, sha256=record['input_hashes'][archive],
                                 metadata_sha256=record['input_hashes'][metadata])
        if archives != inputs['archives'] or archives != review['archives']:
            raise ValueError('Both workflows must share the same frozen forecasts')
        storage.write(root / 'validation_frozen.json', dict(files=binding(root), test_used=False))


def require_joint(root):
    seal = storage.read(root / 'validation_frozen.json')
    if seal['test_used'] is not False or seal['files'] != binding(root):
        raise ValueError('Joint validation freeze changed')
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'runs/paper')
    args = parser.parse_args()
    runs = ROOT/'runs'
    run = args.run.resolve()
    if run == runs or not run.is_relative_to(runs):
        parser.error('--run must be a paper run directory under runs')
    freeze(run)
    print(f'Frozen validation selections: {run / "validation_frozen.json"}')


if __name__ == '__main__':
    main()
