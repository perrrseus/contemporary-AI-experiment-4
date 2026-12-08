"""Derive ONE next experiment configuration from validation results; never runs it."""
import argparse
import copy
from pathlib import Path
import yaml
from checkpoint import load_checkpoint
from utils import atomic_text, project_path


def select_config(runs, purpose):
    if len({str(Path(run).resolve()) for run in runs}) != len(runs):
        raise ValueError('Candidate runs must be distinct')
    checkpoints = [load_checkpoint(Path(run) / 'latest.pt') for run in runs]
    expected = {'dropout': 2, 'attention': 3, 'repeat': 1}[purpose]
    if len(checkpoints) != expected:
        raise ValueError(f'{purpose} requires {expected} completed candidate run(s)')
    if any(c['kind'] != 'latest' or c['status'] not in ('completed', 'early_stopped') or c['best_metric']['bleu4'] is None for c in checkpoints):
        raise ValueError('Only completed runs with validation metrics may select configurations')
    if len({c['data_fingerprint'] for c in checkpoints}) != 1:
        raise ValueError('Candidate data fingerprints differ')
    if len({c['config']['model']['type'] for c in checkpoints}) != 1:
        raise ValueError('Candidate model types differ')
    if any(c['config']['training']['seed'] != 42 for c in checkpoints):
        raise ValueError('Selection must use the prespecified seed 42 runs')
    normalized = []
    for c in checkpoints:
        value = copy.deepcopy(c['config'])
        value.pop('selection', None)
        value['training'].pop('lr', None)
        value['model'].pop('dropout', None)
        normalized.append(value)
    if any(value != normalized[0] for value in normalized[1:]):
        raise ValueError('Candidate settings other than learning rate/dropout must match')
    winner = max(checkpoints, key=lambda c: (c['best_metric']['bleu4'], -c['best_metric']['loss'], -c['best_epoch']))
    result = copy.deepcopy(winner['config'])
    if purpose == 'dropout':
        kind = result['model']['type']
        allowed_lrs = {'gru': {1e-3, 3e-4}, 'transformer': {3e-4, 1e-4}}
        if kind not in allowed_lrs:
            raise ValueError('Dropout search is restricted to the two base models')
        if any(c['config']['model']['dropout'] != .2 for c in checkpoints):
            raise ValueError('First compare two learning rates at dropout 0.2')
        if len({c['config']['training']['lr'] for c in checkpoints}) != 2:
            raise ValueError('Learning-rate candidates must differ')
        if {c['config']['training']['lr'] for c in checkpoints} != allowed_lrs[kind]:
            raise ValueError('Learning-rate candidates differ from the frozen search budget')
        result['model']['dropout'] = .3
    elif purpose == 'attention':
        if result['model']['type'] != 'gru':
            raise ValueError('Attention inherits the best of three GRU configurations')
        first = [c for c in checkpoints if c['config']['model']['dropout'] == .2]
        third = [c for c in checkpoints if c['config']['model']['dropout'] == .3]
        if len(first) != 2 or len(third) != 1 or {c['config']['training']['lr'] for c in first} != {1e-3, 3e-4}:
            raise ValueError('Attention requires two specified learning-rate runs and one dropout=0.3 run')
        lr_winner = max(first, key=lambda c: (c['best_metric']['bleu4'], -c['best_metric']['loss'], -c['best_epoch']))
        if third[0]['config']['training']['lr'] != lr_winner['config']['training']['lr']:
            raise ValueError('Dropout trial must inherit the winning learning rate')
        result['model']['type'] = 'gru_attention'
    else:
        result['training']['seed'] = 2026
    result['selection'] = {'purpose': purpose, 'validation_only': True,
                           'candidate_runs': [str(Path(p).resolve()) for p in runs],
                           'selected_best_metric': winner['best_metric']}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--purpose', choices=['dropout','attention','repeat'], required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    output = project_path(args.output)
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing experiment configuration')
    config = select_config([project_path(p) for p in args.runs], args.purpose)
    atomic_text(output, yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    print(f'Configuration prepared: {output}. No training was started.')


if __name__ == '__main__':
    main()
