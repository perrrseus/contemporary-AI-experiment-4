"""One user-started experiment. Safe batch-boundary pause and exact CPU resume."""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
from pathlib import Path
import re
import time

import torch
import torch.nn.functional as F
import yaml

from checkpoint import (capture_rng_state, restore_rng_state, save_checkpoint,
                        load_checkpoint, validate_compatibility, StopController)
from data import load_prepared, collate_rows, PAD
from models import build_model, parameter_counts
from sampler import StatefulBatchSampler
from utils import (ROOT, seed_everything, read_config, project_path, atomic_text,
                   resolve_device, synchronize, to_device, write_json)


def validate_config(config: dict) -> None:
    t = config['training']
    if t.get('num_workers', 0) != 0 or t.get('teacher_forcing', 1.) != 1.:
        raise ValueError('This reproducible pipeline requires num_workers=0 and teacher_forcing=1.0')
    if t.get('precision', 'fp32') != 'fp32':
        raise ValueError('Only FP32 is implemented; AMP/scaler checkpoint field is explicitly None')
    for k in ('batch_size', 'max_epochs', 'min_epochs', 'patience', 'checkpoint_every'):
        if not isinstance(t[k], int) or t[k] < 1:
            raise ValueError(f'{k} must be a positive integer')
    if t['min_epochs'] > t['max_epochs'] or t['lr'] <= 0 or t['grad_clip'] <= 0:
        raise ValueError('Invalid epoch bounds, learning rate or gradient clipping')


@torch.no_grad()
def validate(model, prepared, config, device, stop) -> tuple[float, float] | None:
    """Teacher-forced CE and reference-free greedy generation on validation only."""
    from decode import generate
    from metrics import bleu_scores
    model.eval()
    rows = prepared.splits['validation']
    batch_size = config['training']['batch_size']
    loss_sum, count = 0., 0
    predictions, references = [], []
    max_length = config['decoding'].get('max_length') or prepared.manifest['max_decode_length']
    for offset in range(0, len(rows), batch_size):
        if stop.requested:
            return None
        batch = to_device(collate_rows(rows[offset:offset + batch_size]), device)
        logits = model(batch['src'], batch['lengths'], batch['tgt_in'])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch['tgt_out'].reshape(-1),
                               ignore_index=PAD, reduction='sum')
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite validation loss')
        loss_sum += loss.item()
        count += int(batch['tgt_out'].ne(PAD).sum())
        # Sequential generation keeps all architectures on the same simple decoding path.
        for row in rows[offset:offset + batch_size]:
            if stop.requested:
                return None
            src = torch.tensor([row['src_ids']], device=device)
            lengths = torch.tensor([len(row['src_ids'])], device=device)
            result = generate(model, src, lengths, beam_width=1, max_length=max_length,
                              alpha=config['decoding']['alpha'])
            from data import detokenize
            predictions.append(detokenize(prepared.tgt_vocab.decode(result.tokens), 'en'))
            references.append(row['reference'])
    return loss_sum / count, bleu_scores(predictions, references)['bleu4']


class Trainer:
    """State is committed only after optimizer.step and zero_grad.

    History inside latest.pt is authoritative; CSV and best.pt are repairable views.
    Tests may inject a tiny deterministic validation callback, never real test data.
    """
    def __init__(self, config, prepared, run_dir, resume_path=None, validation_fn=validate):
        validate_config(config)
        self.config = copy.deepcopy(config)
        self.prepared = prepared
        self.run_dir = Path(run_dir)
        self.device = resolve_device(config['training']['device'])
        self.validation_fn = validation_fn
        seed_everything(config['training']['seed'])
        self.model = build_model(config['model'], len(prepared.src_vocab), len(prepared.tgt_vocab)).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config['training']['lr'],
                                          betas=(.9, .999), eps=1e-8, weight_decay=0)
        self.sampler = StatefulBatchSampler(len(prepared.splits['train']), config['training']['batch_size'],
                                            config['training']['seed'])
        self.global_step = 0
        self.best_metric = {'bleu4': None, 'loss': None}
        self.best_epoch = 0
        self.best_model_state = None
        self.early_stopping_count = 0
        self.acc = {'loss_sum': 0., 'token_count': 0, 'train_seconds': 0.}
        self.history = []
        self.active_seconds = 0.
        self.status = 'running'
        self._clock = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        if resume_path is not None:
            saved = load_checkpoint(resume_path, map_location='cpu')
            if saved.get('kind') != 'latest':
                raise ValueError('Resume requires latest.pt (full state), not best.pt')
            if saved.get('runtime', {}).get('torch', torch.__version__) != torch.__version__:
                raise ValueError('PyTorch version changed; exact resume requires the original runtime')
            validate_compatibility(saved['config'], config, saved['data_fingerprint'], prepared.fingerprint)
            self.model.load_state_dict(saved['model_state'])
            self.optimizer.load_state_dict(saved['optimizer_state'])
            self.sampler.load_state_dict(saved['sampler_state'])
            if saved['epoch'] != self.sampler.epoch or saved['next_batch'] != self.sampler.next_batch:
                raise ValueError('Checkpoint cursor and sampler state disagree')
            for name in ('global_step', 'best_metric', 'best_epoch', 'best_model_state',
                         'early_stopping_count', 'history', 'active_seconds', 'status'):
                setattr(self, name, saved[name])
            self.acc = saved['epoch_accumulators']
            if self.status == 'paused':
                self.status = 'running'
            self._write_history()
            self._write_best()
            restore_rng_state(saved['rng_state'])  # last operation before continuing stochastic work
        else:
            if self.run_dir.exists() and any(self.run_dir.iterdir()):
                raise FileExistsError(f'Run already exists: {self.run_dir}; use --mode resume')
            self.run_dir.mkdir(parents=True, exist_ok=True)
            atomic_text(self.run_dir / 'config.yaml', yaml.safe_dump(config, sort_keys=False))
            write_json(self.run_dir / 'parameters.json', parameter_counts(self.model))
            self.save()
        self._clock = time.perf_counter()

    def _tick(self):
        now = time.perf_counter()
        self.active_seconds += now - self._clock
        self._clock = now

    def snapshot(self):
        return {
            'schema_version': 1, 'kind': 'latest',
            'model_state': self.model.state_dict(), 'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': None, 'scaler_state': None,
            'epoch': self.sampler.epoch, 'next_batch': self.sampler.next_batch,
            'global_step': self.global_step, 'best_metric': self.best_metric,
            'best_epoch': self.best_epoch, 'best_model_state': self.best_model_state,
            'early_stopping_count': self.early_stopping_count,
            'rng_state': capture_rng_state(), 'sampler_state': self.sampler.state_dict(),
            'config': self.config, 'data_fingerprint': self.prepared.fingerprint,
            'data_revision': self.prepared.manifest['revision'],
            'epoch_accumulators': self.acc, 'history': self.history,
            'active_seconds': self.active_seconds, 'status': self.status,
            'runtime': {'torch': torch.__version__, 'device': str(self.device)},
        }

    def save(self):
        self._tick()
        save_checkpoint(self.run_dir / 'latest.pt', self.snapshot())

    def _write_best(self):
        if self.best_model_state is not None:
            path = self.run_dir / 'best.pt'
            # Preserve the file hash on a no-op resume: frozen evaluation protocols
            # identify this artifact by SHA256, so rewriting identical weights is harmful.
            if path.exists():
                try:
                    existing = load_checkpoint(path)
                    matching = (existing.get('kind') == 'best' and existing['config'] == self.config and
                                existing['data_fingerprint'] == self.prepared.fingerprint and
                                existing['best_epoch'] == self.best_epoch and existing['best_metric'] == self.best_metric and
                                existing['model_state'].keys() == self.best_model_state.keys() and
                                all(torch.equal(existing['model_state'][k].cpu(), v) for k, v in self.best_model_state.items()))
                    if matching:
                        return
                except (OSError, ValueError, RuntimeError):
                    pass  # Repair missing/corrupt derived state from the authoritative latest.
            save_checkpoint(self.run_dir / 'best.pt', {
                'schema_version': 1, 'kind': 'best', 'model_state': self.best_model_state,
                'config': self.config, 'data_fingerprint': self.prepared.fingerprint,
                'best_metric': self.best_metric, 'best_epoch': self.best_epoch,
            }, keep_previous=True)

    def _write_history(self):
        if not self.history:
            atomic_text(self.run_dir / 'metrics.csv', '')
            return
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(self.history[0]))
        writer.writeheader()
        writer.writerows(self.history)
        atomic_text(self.run_dir / 'metrics.csv', stream.getvalue())

    def log(self, message):
        print(message, flush=True)
        with open(self.run_dir / 'train.log', 'a', encoding='utf-8') as f:
            f.write(message + '\n')

    def pause(self):
        self.status = 'paused'
        self.save()
        self.log('Training interrupted by user.\nCheckpoint saved successfully.\n'
                 f"Model: {self.config['model']['type']}\nEpoch: {self.sampler.epoch}\n"
                 f'Next Batch: {self.sampler.next_batch + 1} (1-based)\nGlobal Step: {self.global_step}\n'
                 'You can resume this run later.')

    def run(self, stop=None, after_step=None):
        if stop is None:
            with StopController() as controller:
                return self.run(controller, after_step)
        if self.status in ('completed', 'early_stopped'):
            self.log(f'Run already {self.status}; no updates executed.')
            return
        t = self.config['training']
        while self.sampler.epoch <= t['max_epochs']:
            self.model.train()
            for indices in self.sampler.remaining_batches():
                if stop.requested:
                    return self.pause()
                synchronize(self.device)
                started = time.perf_counter()
                batch = to_device(collate_rows([self.prepared.splits['train'][i] for i in indices]), self.device)
                logits = self.model(batch['src'], batch['lengths'], batch['tgt_in'])
                loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch['tgt_out'].reshape(-1),
                                           ignore_index=PAD, reduction='sum')
                count = int(batch['tgt_out'].ne(PAD).sum())
                if count == 0 or not torch.isfinite(loss_sum):
                    raise FloatingPointError('Empty target or non-finite loss; latest.pt remains the last safe commit')
                (loss_sum / count).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t['grad_clip'], error_if_nonfinite=True)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                synchronize(self.device)
                self.acc['train_seconds'] += time.perf_counter() - started
                self.acc['loss_sum'] += loss_sum.item()
                self.acc['token_count'] += count
                self.sampler.advance()
                self.global_step += 1
                if after_step is not None:
                    after_step(self, stop)  # synthetic integration-test hook
                if self.global_step % t['checkpoint_every'] == 0:
                    self.save()
                    self.log(f'Epoch {self.sampler.epoch}/{t["max_epochs"]} Batch {self.sampler.next_batch}/{len(self.sampler)} '
                             f'Global Step {self.global_step} Train Loss {self.acc["loss_sum"] / self.acc["token_count"]:.6f}')
                if stop.requested:
                    return self.pause()
            # This also provides a safe recovery point before potentially slow validation.
            self.save()
            validation_rng = capture_rng_state()
            synchronize(self.device)
            started = time.perf_counter()
            result = self.validation_fn(self.model, self.prepared, self.config, self.device, stop)
            synchronize(self.device)
            val_seconds = time.perf_counter() - started
            restore_rng_state(validation_rng)
            if result is None or stop.requested:
                return self.pause()  # validation restarts; completed training batches are never repeated
            val_loss, bleu4 = map(float, result)
            if not all(torch.isfinite(torch.tensor(x)) for x in (val_loss, bleu4)):
                raise FloatingPointError('Non-finite validation metric')
            improved = (self.best_metric['bleu4'] is None or bleu4 > self.best_metric['bleu4'] or
                        (bleu4 == self.best_metric['bleu4'] and val_loss < self.best_metric['loss']))
            epoch = self.sampler.epoch
            if improved:
                self.best_metric = {'bleu4': bleu4, 'loss': val_loss}
                self.best_epoch = epoch
                self.best_model_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                self.early_stopping_count = 0
            else:
                self.early_stopping_count += 1
            self._tick()
            row = {'epoch': epoch, 'global_step': self.global_step,
                   'train_loss': self.acc['loss_sum'] / self.acc['token_count'],
                   'validation_loss': val_loss, 'validation_bleu4': bleu4,
                   'lr': self.optimizer.param_groups[0]['lr'], 'train_seconds': self.acc['train_seconds'],
                   'validation_seconds': val_seconds, 'cumulative_seconds': self.active_seconds,
                   'best_epoch': self.best_epoch, 'is_best': improved,
                   'train_tokens': self.acc['token_count'],
                   'peak_cuda_bytes': torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else 0}
            self.history.append(row)
            self.acc = {'loss_sum': 0., 'token_count': 0, 'train_seconds': 0.}
            self.sampler.start_epoch(epoch + 1)
            if epoch >= t['min_epochs'] and self.early_stopping_count >= t['patience']:
                self.status = 'early_stopped'
            elif epoch >= t['max_epochs']:
                self.status = 'completed'
            self.save()  # history and best weights committed together
            if improved:
                self._write_best()
            self._write_history()
            self.log(json.dumps(row, ensure_ascii=False))
            if self.status != 'running':
                break
        return self.history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['gru', 'transformer', 'gru_attention'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--run-name')
    parser.add_argument('--mode', choices=['new', 'resume'], default=None)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--dropout', type=float)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    if args.resume_from:
        if args.mode == 'new':
            parser.error('--resume-from conflicts with --mode new')
        resume = project_path(args.resume_from)
        config = copy.deepcopy(load_checkpoint(resume)['config'])
        run_dir = resume.parent
    else:
        if not args.model or not args.run_name or not args.mode:
            parser.error('Supply --model, --run-name and explicit --mode new|resume (or --resume-from)')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.run_name) or args.run_name in ('.', '..'):
            parser.error('Use a plain alphanumeric run-name, without path separators')
        run_dir = ROOT / 'runs' / args.model / args.run_name
        resume = run_dir / 'latest.pt' if args.mode == 'resume' else None
        config = copy.deepcopy(load_checkpoint(resume)['config']) if resume else read_config(args.config or ROOT / 'code/configs' / (args.model + '.yaml'))
    if args.config and resume:
        config = read_config(args.config)
    if args.model and args.model != config['model']['type']:
        parser.error('Requested model conflicts with checkpoint/config')
    for key in ('seed', 'lr', 'device'):
        if getattr(args, key) is not None:
            config['training'][key] = getattr(args, key)
    if args.dropout is not None:
        config['model']['dropout'] = args.dropout
    if args.data:
        config['data']['path'] = str(args.data)
    prepared = load_prepared(project_path(config['data']['path']), allow_synthetic=False)
    from preflight import count_models
    alignment, difference = count_models(len(prepared.src_vocab), len(prepared.tgt_vocab),
                                        {config['model']['type']: config['model']})
    print(f'Actual base-model parameter difference: {difference:.4%}', flush=True)
    from filelock import FileLock
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    # The lock is outside the run directory, so a new run still requires an empty target.
    with FileLock(str(run_dir) + '.lock', timeout=0):
        trainer = Trainer(config, prepared, run_dir, resume)
        write_json(run_dir / 'parameter_alignment.json', {'models': alignment, 'base_relative_difference': difference,
                   'data_fingerprint': prepared.fingerprint, 'comparison': 'current model config versus bundled base configs'})
        trainer.run()


if __name__ == '__main__':
    main()
