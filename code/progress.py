"""Inspect the last successfully committed training state, without resuming."""
import argparse
import json
from checkpoint import load_checkpoint
from utils import project_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    args = p.parse_args()
    state = load_checkpoint(project_path(args.run) / 'latest.pt')
    summary = {k: state[k] for k in ('status', 'epoch', 'next_batch', 'global_step', 'best_epoch', 'best_metric', 'early_stopping_count')}
    summary['next_batch_display_1_based'] = state['next_batch'] + 1
    summary['model'] = state['config']['model']['type']
    summary['seed'] = state['config']['training']['seed']
    summary['data_revision'] = state['data_revision']
    summary['note'] = 'Last committed checkpoint, not necessarily current in-memory progress. Internal next_batch is zero-based.'
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
