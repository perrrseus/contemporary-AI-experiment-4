"""Read-only audit of official artifacts; writes only new final_acceptance evidence."""
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
import torch
import yaml
from data import load_prepared
from models import build_model, parameter_counts

torch.set_num_threads(1)
OUT = ROOT / 'outputs/engineering'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def protected():
    files = []
    for folder in ('runs', 'code', 'data/processed', 'outputs/suite', 'outputs/engineering'):
        files.extend(p for p in (ROOT / folder).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and not p.name.endswith('.lock')
                     and not p.name.startswith(('final_', 'additional_experiment_recommendation')))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}

if '--verify-protected' in sys.argv:
    before = json.loads((OUT / 'final_acceptance_protected_before.json').read_text('utf-8'))
    after = protected()
    result = {'checked': len(before), 'changed': [k for k in before if after.get(k) != before[k]],
              'added_protected_paths': sorted(set(after) - set(before))}
    (OUT / 'final_acceptance_protected_check.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(bool(result['changed']))

before = protected()
(OUT / 'final_acceptance_protected_before.json').write_text(json.dumps(before, ensure_ascii=False, indent=2), 'utf-8')
suite = json.loads((ROOT / 'outputs/suite/suite_summary.json').read_text('utf-8'))
suite_csv = list(csv.DictReader((ROOT / 'outputs/suite/suite_summary.csv').open(encoding='utf-8-sig', newline='')))
prepared = load_prepared(ROOT / 'data/processed', allow_synthetic=False, verify=True)
train_tokens = sum(len(r['tgt_ids']) - 1 for r in prepared.splits['train'])
evidence = {'audit_date': '2026-12-06 Asia/Shanghai', 'torch': torch.__version__, 'map_location': 'cpu',
            'cuda_initialized': torch.cuda.is_initialized(), 'protected_file_count': len(before),
            'data': {'fingerprint': prepared.fingerprint, 'verified_split_counts': prepared.manifest['split_counts'],
                     'src_vocab_size': len(prepared.src_vocab), 'tgt_vocab_size': len(prepared.tgt_vocab),
                     'train_target_tokens_including_eos': train_tokens},
            'runs': [], 'suite_keys': list(suite), 'global_issues': []}
if [r['id'] for r in suite['runs']] != ['G1','G2','G3','T1','T2','T3','A1','G4','T4','A2']:
    evidence['global_issues'].append('Unexpected experiment IDs/order')
if len(suite_csv) != 10:
    evidence['global_issues'].append('CSV must contain 10 rows')

def finite_tree(value, prefix=''):
    bad = []
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            bad.append(prefix)
    elif isinstance(value, float):
        if not math.isfinite(value):
            bad.append(prefix)
    elif isinstance(value, dict):
        for k, v in value.items():
            bad.extend(finite_tree(v, prefix + '.' + str(k)))
    elif isinstance(value, (tuple, list)):
        for k, v in enumerate(value):
            bad.extend(finite_tree(v, prefix + '.' + str(k)))
    return bad

for entry in suite['runs']:
    folder = ROOT / 'runs' / entry['model'] / entry['run_name']
    rec = {'id': entry['id'], 'run_dir': str(folder.relative_to(ROOT)), 'issues': [], 'checks': {}}
    evidence['runs'].append(rec)
    def check(name, condition):
        rec['checks'][name] = bool(condition)
        if not condition:
            rec['issues'].append(name)
    required = ['train.log', 'metrics.csv', 'config.yaml', 'parameters.json', 'best.pt', 'latest.pt']
    check('six_required_nonempty_files', all((folder / x).is_file() and (folder / x).stat().st_size for x in required))
    try:
        cfg = yaml.safe_load((folder / 'config.yaml').read_text('utf-8'))
        rows = list(csv.DictReader((folder / 'metrics.csv').open(encoding='utf-8', newline='')))
        loglines = (folder / 'train.log').read_text('utf-8').splitlines()
        logs = [json.loads(x) for x in loglines if x.startswith('{')]
        numeric = [{k: (v == 'True' if k == 'is_best' else float(v)) for k,v in r.items()} for r in rows]
        check('finite_metrics', not finite_tree(numeric))
        check('finite_log_numeric_rows', not finite_tree(logs))
        rec['suspicious_log_lines'] = [{'line': i+1, 'text': line} for i,line in enumerate(loglines)
                                     if re.search(r'(?i)(?<![a-z])(nan|inf|infinity)(?![a-z])|traceback|out of memory|not enough memory|exception', line)]
        check('no_numeric_failure_log_lines', not rec['suspicious_log_lines'])
        bestrow = sorted(numeric, key=lambda r: (-r['validation_bleu4'], r['validation_loss'], r['epoch']))[0]
        last = numeric[-1]
        bestepoch = int(bestrow['epoch'])
        endepoch = int(last['epoch'])
        check('contiguous_unique_epochs', [int(r['epoch']) for r in numeric] == list(range(1, endepoch+1)))
        check('one_log_row_per_epoch', len(logs) == len(rows) and [int(r['epoch']) for r in logs] == list(range(1, endepoch+1)))
        check('log_equals_csv_all_epochs', len(logs)==len(rows) and all(str(log[k]) == row[k] for log,row in zip(logs,rows) for k in row))
        check('suite_config_exact', cfg == entry['config'])
        check('suite_best_epoch_bleu', bestepoch == entry['best_epoch'] and bestrow['validation_bleu4'] == entry['best_validation_bleu4'])
        check('suite_path_identity', Path(entry['checkpoint']).resolve() == (folder/'best.pt').resolve() and Path(entry['latest_checkpoint']).resolve() == (folder/'latest.pt').resolve())
        cr = next(r for r in suite_csv if r['id'] == entry['id'])
        check('suite_csv_json_agree', all(str(entry[k]) == v if entry.get(k) is not None else v == '' for k,v in cr.items()))
        check('constant_lr_and_expected_token_count', all(r['lr'] == cfg['training']['lr'] and r['train_tokens'] == train_tokens for r in numeric))
        batches = math.ceil(len(prepared.splits['train']) / cfg['training']['batch_size'])
        check('epoch_global_steps', all(r['global_step'] == r['epoch'] * batches for r in numeric))
        count, running_best, expected_terminal = 0, None, None
        for r in numeric:
            candidate = (r['validation_bleu4'], -r['validation_loss'])
            improved = running_best is None or candidate > running_best
            if improved:
                running_best, count, current_best_epoch = candidate, 0, int(r['epoch'])
            else:
                count += 1
            check('history_selection_epoch_' + str(int(r['epoch'])), r['is_best'] == improved and r['best_epoch'] == current_best_epoch)
            status = 'early_stopped' if r['epoch'] >= cfg['training']['min_epochs'] and count >= cfg['training']['patience'] else ('completed' if r['epoch'] >= cfg['training']['max_epochs'] else None)
            if status is not None and expected_terminal is None:
                expected_terminal = (int(r['epoch']), status)
        check('early_stop_first_eligible_epoch', expected_terminal == (endepoch, entry['status']))
        model = build_model(cfg['model'], len(prepared.src_vocab), len(prepared.tgt_vocab)).cpu()
        counts = parameter_counts(model)
        check('parameter_counts_match', counts == json.loads((folder/'parameters.json').read_text('utf-8')))
        latest = torch.load(folder/'latest.pt', map_location='cpu', weights_only=False)
        best = torch.load(folder/'best.pt', map_location='cpu', weights_only=False)
        rec['checkpoint_keys'] = {'best': list(best), 'latest': list(latest)}
        rec['checkpoint_sizes_bytes'] = {k: (folder/k).stat().st_size for k in ['best.pt','latest.pt']}
        rec['checkpoint_sha256'] = {k: before[str((folder/k).relative_to(ROOT))] for k in ['best.pt','latest.pt']}
        for label, checkpoint in [('latest',latest), ('best',best)]:
            check(label+'_kind_config_fingerprint', checkpoint['kind'] == label and checkpoint['config'] == cfg and checkpoint['data_fingerprint'] == prepared.fingerprint)
            model.load_state_dict(checkpoint['model_state'], strict=True)
            check(label+'_strict_state_load', True)
            check(label+'_cpu_tensors', all(v.device.type == 'cpu' for v in checkpoint['model_state'].values()))
            check(label+'_finite_full_state', not finite_tree(checkpoint))
            check(label+'_best_metric_epoch', checkpoint['best_epoch'] == bestepoch and checkpoint['best_metric'] == {'bleu4':bestrow['validation_bleu4'], 'loss':bestrow['validation_loss']})
        check('best_equals_latest_best_backup', best['model_state'].keys() == latest['best_model_state'].keys() and all(torch.equal(v, latest['best_model_state'][k]) for k,v in best['model_state'].items()))
        check('latest_history_equals_csv', len(latest['history']) == len(rows) and all(str(h[k]) == r[k] for h,r in zip(latest['history'],rows) for k in r))
        check('terminal_latest_state', latest['status'] == entry['status'] and latest['epoch'] == endepoch+1 and latest['next_batch'] == 0 and latest['global_step'] == endepoch*batches and latest['early_stopping_count'] == count)
        check('sampler_cursor', latest['sampler_state']['epoch'] == latest['epoch'] and latest['sampler_state']['next_batch'] == latest['next_batch'])
        opt = torch.optim.Adam(model.parameters(), lr=cfg['training']['lr'])
        opt.load_state_dict(latest['optimizer_state'])
        check('optimizer_restorable_and_steps', all(int(s['step']) == latest['global_step'] for s in opt.state.values()))
        check('optimizer_moment_shapes', all(s['exp_avg'].shape == p.shape and s['exp_avg_sq'].shape == p.shape for p,s in opt.state.items()))
        check('resume_required_fields', all(k in latest for k in ['rng_state','sampler_state','epoch_accumulators','history','runtime','scheduler_state','scaler_state']))
        check('suite_time_equals_latest_active', latest['active_seconds'] == entry['training_time_seconds'])
        check('cumulative_time_monotonic', all(numeric[i]['cumulative_seconds'] > numeric[i-1]['cumulative_seconds'] for i in range(1,len(numeric))))
        check('final_active_time_covers_history', latest['active_seconds'] >= last['cumulative_seconds'])
        rec.update(status=entry['status'], best_epoch=bestepoch, final_epoch=endepoch, best_bleu4=bestrow['validation_bleu4'], best_validation_loss=bestrow['validation_loss'], min_validation_loss=min(r['validation_loss'] for r in numeric), parameters=counts, early_stopping_count=count, global_step=latest['global_step'], active_seconds=latest['active_seconds'], final_cumulative_seconds=last['cumulative_seconds'], summed_train_seconds=sum(r['train_seconds'] for r in numeric), summed_validation_seconds=sum(r['validation_seconds'] for r in numeric), runtime=latest['runtime'], rng_keys=list(latest['rng_state']), optimizer_param_groups=[{k:v for k,v in g.items() if k!='params'} for g in latest['optimizer_state']['param_groups']])
        del opt, model, best, latest
        gc.collect()
    except Exception as exc:
        rec['issues'].append(type(exc).__name__ + ': ' + str(exc))
    print(json.dumps({'id':rec['id'], 'checks':len(rec['checks']), 'issues':rec['issues']}, ensure_ascii=False), flush=True)
evidence['cuda_initialized_after'] = torch.cuda.is_initialized()
evidence['all_passed'] = not evidence['global_issues'] and all(not r['issues'] for r in evidence['runs'])
(OUT/'final_acceptance_evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), 'utf-8')
print('ALL_PASSED', evidence['all_passed'], flush=True)
