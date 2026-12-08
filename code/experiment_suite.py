"""Sequential orchestration; training and validation remain in the existing Trainer."""
import argparse
import copy
import csv
import gc
import io
import json
import math
import os
import time
import traceback
import shutil
from pathlib import Path

import torch
from filelock import FileLock
from checkpoint import load_checkpoint, validate_compatibility, StopController, CheckpointError, verify_checkpoint_file
from data import load_prepared
from models import build_model
from preflight import count_models
from select_config import select_config
from train import Trainer
from utils import ROOT, read_config, write_json, atomic_text, file_sha256

DONE = ('completed', 'early_stopped')


def recover_latest(path, config, fingerprint):
    """Explicit, audited fallback only for unreadable full-state checkpoints."""
    latest = path / 'latest.pt'
    previous = path / 'latest.prev.pt'
    if not latest.exists() and not previous.exists():
        return None
    try:
        value = load_checkpoint(latest)
        del value
        return None
    except CheckpointError as exc:
        reason = str(exc)
    value = load_checkpoint(previous)
    if value['kind'] != 'latest' or not value.get('optimizer_state', {}).get('state'):
        raise ValueError('Fallback requires full training state with Adam moments')
    validate_compatibility(value['config'], config, value['data_fingerprint'], fingerprint)
    if value['runtime']['torch'] != torch.__version__:
        raise ValueError('Fallback runtime mismatch')
    weights = value['model_state']
    model = build_model(config['model'], weights['src_embedding.weight'].shape[0], weights['tgt_embedding.weight'].shape[0])
    model.load_state_dict(weights, strict=True)
    optimizer = torch.optim.Adam(model.parameters())
    optimizer.load_state_dict(value['optimizer_state'])
    for param, state in optimizer.state.items():
        if state['exp_avg'].shape != param.shape or state['exp_avg_sq'].shape != param.shape:
            raise ValueError('Fallback Adam shape mismatch')
    def finite(v):
        if isinstance(v, torch.Tensor): return bool(torch.isfinite(v).all())
        if isinstance(v, dict): return all(finite(x) for x in v.values())
        if isinstance(v, (list, tuple)): return all(finite(x) for x in v)
        return True
    if not finite(value) or not {'python','numpy','torch_cpu','torch_cuda'} <= value['rng_state'].keys():
        raise ValueError('Invalid fallback tensors/RNG')
    event = {'reason': reason, 'restored_from': str(previous), 'sha256': file_sha256(previous), 'global_step': value['global_step']}
    del value, weights, model, optimizer
    gc.collect()
    archive = path / ('recovery_' + str(time.time_ns()))
    archive.mkdir()
    if latest.exists(): shutil.copy2(latest, archive / 'unreadable_latest.pt')
    staging = archive / 'verified_latest.pt'
    shutil.copy2(previous, staging)
    verify_checkpoint_file(staging)
    write_json(archive / 'event.json', event)
    os.replace(staging, latest)
    return event


def inspect_run(path, config, fingerprint):
    """Check authoritative state AND derived artifacts before accepting completion."""
    path = Path(path)
    if not (path / 'latest.pt').exists():
        if path.exists() and any(path.iterdir()):
            raise ValueError(f'Nonempty run without latest.pt: {path}')
        return None
    saved = load_checkpoint(path / 'latest.pt')
    if saved['kind'] != 'latest':
        raise ValueError('Expected full latest checkpoint')
    validate_compatibility(saved['config'], config, saved['data_fingerprint'], fingerprint)
    if saved['runtime']['torch'] != torch.__version__:
        raise ValueError('Checkpoint PyTorch version differs')
    if read_config(path / 'config.yaml') != config:
        raise ValueError('config.yaml disagrees with expected configuration')
    if saved['status'] not in (*DONE, 'running', 'paused'):
        raise ValueError('Unknown training status')
    if saved['status'] in DONE:
        history = saved['history']
        if not history or [r['epoch'] for r in history] != list(range(1, len(history) + 1)):
            raise ValueError('Incomplete epoch history')
        if any(not math.isfinite(float(r[k])) for r in history for k in ('validation_bleu4', 'validation_loss')):
            raise ValueError('Nonfinite validation history')
        winner = max(history, key=lambda r: (r['validation_bleu4'], -r['validation_loss'], -r['epoch']))
        if saved['best_epoch'] != winner['epoch'] or saved['best_metric'] != {'bleu4': winner['validation_bleu4'], 'loss': winner['validation_loss']}:
            raise ValueError('Best metric disagrees with validation history')
        t = config['training']
        if saved['epoch'] != len(history) + 1 or saved['next_batch'] != 0:
            raise ValueError('Terminal checkpoint cursor is inconsistent')
        if saved['status'] == 'completed' and len(history) != t['max_epochs']:
            raise ValueError('Completed before max_epochs')
        if saved['status'] == 'early_stopped' and (len(history) < t['min_epochs'] or saved['early_stopping_count'] < t['patience'] or saved['early_stopping_count'] != len(history) - saved['best_epoch']):
            raise ValueError('Invalid early stopping state')
        with (path / 'metrics.csv').open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        if rows != [{k: str(v) for k, v in r.items()} for r in history]:
            raise ValueError('metrics.csv disagrees with checkpoint history')
        best = load_checkpoint(path / 'best.pt')
        if best['kind'] != 'best' or any(best[k] != saved[k] for k in ('config', 'data_fingerprint', 'best_epoch', 'best_metric')):
            raise ValueError('best.pt metadata disagrees with latest.pt')
        weights = saved['best_model_state']
        if best['model_state'].keys() != weights.keys() or any(not torch.equal(best['model_state'][k], v) or not torch.isfinite(v).all() for k, v in weights.items()):
            raise ValueError('Best weights are inconsistent or nonfinite')
        # Strict tensor shapes against actual vocabulary sizes, not just metadata.
        model = build_model(config['model'], weights['src_embedding.weight'].shape[0], weights['tgt_embedding.weight'].shape[0])
        model.load_state_dict(weights, strict=True)
        model.load_state_dict(saved['model_state'], strict=True)
        if not math.isfinite(saved['active_seconds']) or saved['active_seconds'] < 0:
            raise ValueError('Invalid training duration')
    return saved


def rank_run(path):
    c = load_checkpoint(Path(path) / 'latest.pt')
    return c['best_metric']['bleu4'], -c['best_metric']['loss'], -c['best_epoch']


class Suite:
    def __init__(self, root=ROOT, trainer_factory=Trainer):
        self.root = Path(root)
        self.trainer_factory = trainer_factory
        self.out = self.root / 'outputs/suite'
        self.out.mkdir(parents=True, exist_ok=True)
        self.matrix = read_config(self.root / 'code/configs/experiments.yaml')['runs']
        if [s['id'] for s in self.matrix] != ['G1','G2','G3','T1','T2','T3','A1','G4','T4','A2']:
            raise ValueError('The frozen ten-run matrix changed')
        self.paths = {s['id']: self.root / 'runs' / s['model'] / s['run_name'] for s in self.matrix}
        self.state_path = self.out / 'suite_summary.json'
        self.state = json.loads(self.state_path.read_text(encoding='utf-8')) if self.state_path.exists() else {'runs': [], 'errors': []}
        self.records = {r['id']: r for r in self.state['runs']}
        for s in self.matrix:
            self.records.setdefault(s['id'], {'id': s['id'], 'run_name': s['run_name'], 'model': s['model'], 'status': 'pending'})

    def save(self):
        self.state['runs'] = [self.records[s['id']] for s in self.matrix]
        self.state['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        write_json(self.state_path, self.state)
        fields = ['id','run_name','model','learning_rate','dropout','seed','best_epoch','best_validation_bleu4','training_time_seconds','status','checkpoint','error']
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(self.state['runs'])
        atomic_text(self.out / 'suite_summary.csv', stream.getvalue())

    def config_for(self, spec):
        if 'purpose' in spec:
            candidates = [self.paths[k] for k in spec.get('select_from', spec.get('select_best_from', []))]
            if 'select_best_from' in spec:
                candidates = [max(candidates, key=rank_run)]
            return select_config(candidates, spec['purpose'])
        config = copy.deepcopy(read_config(self.root / 'code/configs' / (spec['model'] + '.yaml')))
        config['training'].update(lr=spec['lr'], seed=42)
        config['model']['dropout'] = spec['dropout']
        return config

    def run(self, prepared, resume=True, check_only=False):
        fingerprint = prepared.fingerprint
        sources = sorted((self.root / 'code/models').glob('*.py')) + [self.root / 'code' / n for n in ('train.py','checkpoint.py','data.py','decode.py','metrics.py','sampler.py','select_config.py','utils.py')] + sorted((self.root / 'code/configs').glob('*.yaml'))
        hashes = {str(p.relative_to(self.root)): file_sha256(p) for p in sources}
        for key, value in [('data_fingerprint', fingerprint), ('source_hashes', hashes)]:
            if key in self.state and self.state[key] != value:
                raise ValueError(f'Suite {key} changed; refusing reuse')
            self.state[key] = value
        self.state.update(status='checking' if check_only else 'running', pid=os.getpid())
        self.save()
        with StopController() as stop:
            for spec in self.matrix:
                record = self.records[spec['id']]
                path = self.paths[spec['id']]
                try:
                    if stop.requested or (self.out / 'STOP').exists():
                        self.state['status'] = 'paused'
                        self.save()
                        return
                    config = self.config_for(spec)
                    record.update(learning_rate=config['training']['lr'], dropout=config['model']['dropout'], seed=config['training']['seed'], config=config, checkpoint=str(path / 'best.pt'))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with FileLock(str(path) + '.lock', timeout=0):
                        if resume and not check_only:
                            recovery = recover_latest(path, config, fingerprint)
                            if recovery:
                                self.state.setdefault('checkpoint_recoveries', []).append(recovery)
                                self.save()
                        saved = inspect_run(path, config, fingerprint)
                        if saved and not resume:
                            raise ValueError('Existing run requires --resume')
                        if not saved or saved['status'] not in DONE:
                            if check_only:
                                record['status'] = 'resumable' if saved else 'pending'
                                self.state['status'] = 'checked_until_next_training'
                                self.save()
                                return
                            record.update(status='running', started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), error=None)
                            self.save()
                            print(f"SUITE {spec['id']}: {'resume' if saved else 'new'} {path}", flush=True)
                            count_models(len(prepared.src_vocab), len(prepared.tgt_vocab), {config['model']['type']: config['model']})
                            del saved
                            trainer = self.trainer_factory(config, prepared, path, path / 'latest.pt' if (path / 'latest.pt').exists() else None)
                            # Same stop controller spans all runs; a pause never starts the next run.
                            trainer.run(stop, after_step=lambda trainer, controller: controller.request_stop() if (self.out / 'STOP').exists() else None)
                            del trainer
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            saved = inspect_run(path, config, fingerprint)
                        record.update(status=saved['status'], best_epoch=saved['best_epoch'], best_validation_bleu4=saved['best_metric']['bleu4'], training_time_seconds=saved['active_seconds'], completed_epoch=len(saved['history']), latest_checkpoint=str(path / 'latest.pt'), error=None)
                        self.save()
                        print(f"SUITE {spec['id']}: {record['status']} BLEU4={record['best_validation_bleu4']}", flush=True)
                        if saved['status'] not in DONE:
                            self.state['status'] = 'paused'
                            self.save()
                            return
                        del saved
                except Exception as exc:
                    record.update(status='failed', error=str(exc))
                    self.state['status'] = 'failed'
                    self.state['errors'].append({'id': spec['id'], 'time': time.time(), 'error': str(exc), 'traceback': traceback.format_exc()})
                    self.save()
                    raise
        self.state['status'] = 'completed'
        self.state['selected'] = {kind: {'run': str(winner := max([self.paths[k] for k in ids], key=rank_run)), 'checkpoint': str(winner / 'best.pt'), 'config': load_checkpoint(winner / 'latest.pt')['config']} for kind, ids in [('gru',['G1','G2','G3']),('transformer',['T1','T2','T3']),('gru_attention',['A1'])]}
        self.save()
        print('SUITE completed: all 10 experiments. ' + str(self.state_path), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true', help='Verify completed prefix; never train')
    args = p.parse_args()
    os.chdir(ROOT)
    out = ROOT / 'outputs/suite'
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / 'suite.lock'), timeout=0):
        suite = Suite()
        try:
            prepared = load_prepared(ROOT / 'data/processed', allow_synthetic=False)
            suite.run(prepared, args.resume, args.check_only)
        except Exception as exc:
            if suite.state.get('status') != 'failed':
                suite.state['status'] = 'failed'
                suite.state['errors'].append({'id': 'suite', 'time': time.time(), 'error': str(exc), 'traceback': traceback.format_exc()})
                suite.save()
            raise


if __name__ == '__main__':
    main()
