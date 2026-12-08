"""User-invoked generation and scoring. Test evaluation requires a frozen protocol."""
from __future__ import annotations
import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import time

import torch

from checkpoint import load_checkpoint
from data import load_prepared, detokenize, UNK, EOS
from decode import generate
from metrics import score_texts
from models import build_model
from utils import project_path, resolve_device, synchronize, write_json, atomic_text, file_sha256


def validate_protocol(protocol, metadata):
    if protocol.get('schema_version') != 1:
        raise ValueError('Unsupported protocol version')
    if protocol['data_fingerprint'] != metadata['data_fingerprint']:
        raise ValueError('Frozen protocol data fingerprint mismatch')
    for key in ('max_length', 'alpha'):
        if protocol[key] != metadata[key]:
            raise ValueError(f'Frozen decoding setting changed: {key}')
    allowed = {(r['model'], r['checkpoint_sha256'], r['beam_width'], r['seed']) for r in protocol['conditions']}
    if (metadata['model'], metadata['checkpoint_sha256'], metadata['beam_width'], metadata['seed']) not in allowed:
        raise ValueError('Checkpoint/beam condition not validated before protocol freeze')


def freeze_protocol(result_paths, output, greedy_replication=False):
    if Path(output).exists():
        raise FileExistsError('Protocol already exists; use a new filename to retain provenance')
    rows = [json.loads(Path(p).read_text(encoding='utf-8')) for p in result_paths]
    widths = (1,) if greedy_replication else (1, 3, 5)
    expected = {(m, b) for m in ('gru', 'transformer', 'gru_attention') for b in widths}
    if len(rows) != len(expected) or {(r['model'], r['beam_width']) for r in rows} != expected:
        raise ValueError('Freeze requires exactly nine validation results (or three for greedy replication)')
    if any(r['split'] != 'validation' or 'bleu4' not in r for r in rows):
        raise ValueError('Only completed validation scores may define the protocol')
    if any(not math.isfinite(r['bleu4']) or not 0 <= r['bleu4'] <= 100 or
           type(r['max_length']) is not int or r['max_length'] < 1 or
           not math.isfinite(r['alpha']) or r['alpha'] < 0 for r in rows):
        raise ValueError('Invalid validation metric or decoding settings')
    for key in ('data_fingerprint', 'max_length', 'alpha', 'seed'):
        if len({str(r[key]) for r in rows}) != 1:
            raise ValueError(f'Validation conditions disagree on {key}')
    for model in ('gru', 'transformer', 'gru_attention'):
        if len({r['checkpoint_sha256'] for r in rows if r['model'] == model}) != 1:
            raise ValueError('Three widths must share the same checkpoint per model')
    result = {'schema_version': 1, 'data_fingerprint': rows[0]['data_fingerprint'],
              'max_length': rows[0]['max_length'], 'alpha': rows[0]['alpha'],
              'conditions': [{k: r[k] for k in ('model', 'checkpoint_sha256', 'beam_width', 'seed')} for r in rows],
              'validation_evidence': [{'path': str(Path(p).resolve()), 'sha256': file_sha256(p)} for p in result_paths],
              'recommended_width_by_validation': {m: max((r for r in rows if r['model'] == m),
                  key=lambda r: (r['bleu4'], -r['beam_width']))['beam_width'] for m in ('gru','transformer','gru_attention')}}
    write_json(output, result)
    return result


def score_saved(prediction_path, metadata_path, output, skip_bertscore=False, bert_device=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Metrics output exists; select a new output filename')
    metadata = json.loads(Path(metadata_path).read_text(encoding='utf-8'))
    if file_sha256(prediction_path) != metadata['prediction_sha256']:
        raise ValueError('Prediction file has changed since generation')
    if metadata['split'] == 'test' and skip_bertscore:
        raise ValueError('Final test requires all five metrics; BERTScore cannot be skipped')
    rows = [json.loads(line) for line in Path(prediction_path).read_text(encoding='utf-8').splitlines() if line.strip()]
    started = time.perf_counter()
    result = score_texts([r['prediction'] for r in rows], [r['reference'] for r in rows],
                         include_bertscore=not skip_bertscore, bert_device=bert_device)
    result.update(metadata)
    result['metric_seconds'] = time.perf_counter() - started
    result['prediction_ids'] = [r['id'] for r in rows]
    write_json(output, result)
    return result


def evaluate(args):
    output = project_path(args.output)
    if output.exists():
        raise FileExistsError('Output directory exists; reuse cached predictions via the score subcommand')
    ckpt_path = project_path(args.checkpoint)
    load_started = time.perf_counter()
    saved = load_checkpoint(ckpt_path)
    checkpoint_load_seconds = time.perf_counter() - load_started
    if saved['kind'] != 'best':
        raise ValueError('Evaluation must use validation-selected best.pt')
    prepared = load_prepared(project_path(args.data or saved['config']['data']['path']))
    if saved['data_fingerprint'] != prepared.fingerprint:
        raise ValueError('Evaluation data/vocabulary differs from checkpoint')
    max_length = saved['config']['decoding'].get('max_length') or prepared.manifest['max_decode_length']
    alpha = saved['config']['decoding']['alpha']
    metadata = {'model': saved['config']['model']['type'], 'seed': saved['config']['training']['seed'],
                'split': args.split, 'beam_width': args.beam_width, 'alpha': alpha,
                'max_length': max_length, 'data_fingerprint': prepared.fingerprint,
                'data_revision': prepared.manifest['revision'], 'checkpoint': str(ckpt_path),
                'checkpoint_sha256': file_sha256(ckpt_path), 'batch_size': 1,
                'checkpoint_load_seconds': checkpoint_load_seconds,
                'device': args.device, 'timing_repeats': args.timing_repeats,
                'timing_scope': 'model generation including encode/decode; excludes loading, tokenization, metrics',
                'attention_eos_policy': 'include generated EOS; source includes BOS and EOS, never PAD'}
    if args.split == 'test':
        if not args.protocol:
            raise ValueError('Test requires --protocol produced from nine validation results')
        protocol_path = project_path(args.protocol)
        validate_protocol(json.loads(protocol_path.read_text(encoding='utf-8')), metadata)
        metadata['protocol_sha256'] = file_sha256(protocol_path)
        if args.skip_bertscore:
            raise ValueError('Final test requires BERTScore')
    device = resolve_device(args.device)
    torch.manual_seed(saved['config']['training']['seed'])
    started = time.perf_counter()
    model = build_model(saved['config']['model'], len(prepared.src_vocab), len(prepared.tgt_vocab)).to(device)
    model.load_state_dict(saved['model_state'])
    model.eval()
    synchronize(device)
    metadata['model_setup_seconds'] = time.perf_counter() - started
    del saved
    dataset = prepared.splits[args.split]
    tensors = [(torch.tensor([r['src_ids']], device=device), torch.tensor([len(r['src_ids'])], device=device)) for r in dataset]
    synchronize(device)
    started = time.perf_counter()
    for src, lengths in tensors[:min(5, len(tensors))]:
        generate(model, src, lengths, beam_width=args.beam_width, max_length=max_length, alpha=alpha)
    synchronize(device)
    metadata['warmup_seconds'] = time.perf_counter() - started
    elapsed, records = [], []
    for repeat in range(args.timing_repeats):
        synchronize(device)
        started = time.perf_counter()
        results = [generate(model, src, lengths, beam_width=args.beam_width, max_length=max_length, alpha=alpha,
                            return_attention=False) for src, lengths in tensors]
        synchronize(device)
        elapsed.append(time.perf_counter() - started)
        if repeat == 0:
            for row, prediction in zip(dataset, results):
                source_len = row['src_length']
                records.append({'id': row['id'], 'source': row['source'], 'reference': row['reference'],
                                'source_tokens': row['src_tokens'], 'reference_tokens': row['tgt_tokens'],
                                'source_length': source_len,
                                'src_oov_rate': row['src_ids'].count(UNK) / max(1, source_len),
                                'prediction': detokenize(prepared.tgt_vocab.decode(prediction.tokens), 'en'),
                                'tokens': [prepared.tgt_vocab.itos[t] for t in prediction.tokens],
                                'token_ids': prediction.tokens, 'ended': prediction.ended,
                                'attention': None})
    if args.attention:
        if metadata['model'] != 'gru_attention':
            raise ValueError('--attention heatmaps require gru_attention')
        started = time.perf_counter()
        for record, (src, lengths) in zip(records, tensors):
            traced = generate(model, src, lengths, beam_width=args.beam_width, max_length=max_length,
                              alpha=alpha, return_attention=True)
            if traced.tokens != record['token_ids']:
                raise RuntimeError('Attention tracing changed generated tokens')
            record['attention'] = [a.detach().cpu().tolist() for a in traced.attention]
        metadata['attention_trace_seconds'] = time.perf_counter() - started
    metadata['generation_seconds_repeats'] = elapsed
    metadata['generation_seconds'] = statistics.median(elapsed)
    metadata['milliseconds_per_sentence'] = metadata['generation_seconds'] * 1000 / len(records)
    metadata['mean_generated_length'] = sum(sum(t != EOS for t in r['token_ids']) for r in records) / len(records)
    metadata['generated_reference_length_ratio'] = sum(sum(t != EOS for t in r['token_ids']) for r in records) / max(1, sum(len(r['reference_tokens']) for r in records))
    metadata['unfinished_fraction'] = sum(not r['ended'] for r in records) / len(records)
    output.mkdir(parents=True)
    prediction_path = output / 'predictions.jsonl'
    atomic_text(prediction_path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    metadata['prediction_sha256'] = file_sha256(prediction_path)
    write_json(output / 'generation.json', metadata)
    del model, tensors, results
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return score_saved(prediction_path, output / 'generation.json', output / 'metrics.json',
                       args.skip_bertscore, args.bert_device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('--checkpoint', required=True)
    run.add_argument('--data')
    run.add_argument('--split', choices=['validation', 'test'], default='validation')
    run.add_argument('--beam-width', type=int, choices=[1, 3, 5], default=1)
    run.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    run.add_argument('--bert-device', choices=['cpu', 'cuda'])
    run.add_argument('--skip-bertscore', action='store_true', help='Validation only, never final test')
    run.add_argument('--attention', action='store_true')
    run.add_argument('--timing-repeats', type=int, default=3)
    run.add_argument('--protocol')
    run.add_argument('--output', required=True)
    freeze = sub.add_parser('freeze')
    freeze.add_argument('--validation-results', nargs='+', required=True)
    freeze.add_argument('--greedy-replication', action='store_true', help='Separate three-model greedy protocol for the second seed')
    freeze.add_argument('--output', required=True)
    score = sub.add_parser('score')
    score.add_argument('--predictions', required=True)
    score.add_argument('--metadata', required=True)
    score.add_argument('--output', required=True)
    score.add_argument('--skip-bertscore', action='store_true')
    score.add_argument('--bert-device', choices=['cpu', 'cuda'])
    args = p.parse_args()
    if args.command == 'freeze':
        freeze_protocol([project_path(x) for x in args.validation_results], project_path(args.output), args.greedy_replication)
    elif args.command == 'score':
        score_saved(project_path(args.predictions), project_path(args.metadata), project_path(args.output),
                    args.skip_bertscore, args.bert_device)
    else:
        if args.timing_repeats < 1:
            p.error('--timing-repeats must be positive')
        evaluate(args)


if __name__ == '__main__':
    main()
