"""Offline score smoke check on three artificial sentence pairs, never Multi30k."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'outputs/engineering/bertscore_manifest.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/engineering/bertscore_smoke.json')
    parser.add_argument('--cpu', action='store_true', help='Only execution device changes; scoring parameters remain defaults')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    os.environ['HF_HOME'] = manifest['cache_home']
    os.environ['HF_HUB_CACHE'] = str(Path(manifest['cache_home']) / 'hub')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    if Path(manifest['main_ref']).read_text().strip() != manifest['revision']:
        raise RuntimeError('Cache main ref no longer matches the verified revision')
    import torch
    from bert_score import score
    from bert_score.utils import model2layers
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(manifest['model_id'], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(manifest['model_id'], use_fast=False, local_files_only=True)
    assert config._commit_hash == manifest['revision'], (config._commit_hash, manifest['revision'])
    candidates = ['A man is riding a bicycle.', 'Two dogs are running through the grass.', 'A child holds a red ball.']
    references = ['A person rides a bike.', 'Two dogs run on the grass.', 'A child is holding a red ball.']
    kwargs = {'model_type':manifest['model_id'], 'lang':'en', 'verbose':True}
    if args.cpu:
        kwargs['device'] = 'cpu'
    elif not torch.cuda.is_available():
        raise RuntimeError('GPU smoke was requested but CUDA is unavailable; use --cpu only as an explicit fallback')
    device = 'cpu' if args.cpu else 'cuda'
    if device == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    oom = None
    try:
        precision, recall, f1 = score(candidates, references, **kwargs)
    except torch.cuda.OutOfMemoryError as exc:
        oom = str(exc)
    if oom is not None:
        gc.collect()
        torch.cuda.empty_cache()
        device = 'cpu'
        kwargs['device'] = 'cpu'
        precision, recall, f1 = score(candidates, references, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if not all(torch.isfinite(x).all().item() for x in (precision, recall, f1)):
        raise FloatingPointError('BERTScore returned NaN or Inf')
    defaults = {name: value.default for name, value in inspect.signature(score).parameters.items()
                if value.default is not inspect.Parameter.empty}
    report = {'checked_at_utc':datetime.now(timezone.utc).isoformat(),
              'python':sys.version, 'model_id':manifest['model_id'], 'model_revision':manifest['revision'],
              'config_loaded_revision':config._commit_hash, 'tokenizer_class':type(tokenizer).__name__,
              'offline':True, 'artificial_sentence_pairs':3, 'candidates':candidates, 'references':references,
              'device':device, 'call_kwargs':kwargs, 'library_defaults':defaults,
              'automatically_selected_layer':model2layers[manifest['model_id']],
              'precision':precision.cpu().tolist(), 'recall':recall.cpu().tolist(), 'f1':f1.cpu().tolist(),
              'average_f1':f1.mean().item(), 'all_values_finite':True,
              'total_load_and_score_seconds':elapsed, 'gpu_oom_before_cpu_fallback':oom,
              'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
              'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None,
              'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','bert-score','huggingface-hub']},
              'real_dataset_evaluated':False, 'training_performed':False}
    del precision, recall, f1, tokenizer, config
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        report['cuda_allocated_after_release_bytes'] = torch.cuda.memory_allocated()
        report['cuda_reserved_after_release_bytes'] = torch.cuda.memory_reserved()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
