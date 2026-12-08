"""Read-only environment checks and actual model parameter counts; never trains."""
import argparse
import importlib.metadata
import json
import os
import platform
import sys

import torch

from data import load_prepared
from models import build_model, parameter_counts
from utils import ROOT, project_path, read_config, write_json


def count_models(src_size, tgt_size, overrides=None):
    result = {}
    for kind in ('gru', 'transformer', 'gru_attention'):
        cfg = (overrides or {}).get(kind) or read_config(ROOT / 'code/configs' / (kind + '.yaml'))['model']
        model = build_model(cfg, src_size, tgt_size)
        result[kind] = parameter_counts(model)
        del model
    delta = abs(result['gru']['total'] - result['transformer']['total']) / min(result['gru']['total'], result['transformer']['total'])
    if delta > .1:
        raise ValueError(f'Base parameter difference {delta:.2%} exceeds 10%; adjust configuration before training')
    return result, delta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data')
    p.add_argument('--src-vocab-size', type=int, default=8000)
    p.add_argument('--tgt-vocab-size', type=int, default=6000)
    p.add_argument('--output')
    p.add_argument('--require-cuda', action='store_true', help='Fail if GPU execution is unavailable')
    args = p.parse_args()
    if args.data:
        data = load_prepared(project_path(args.data))
        src, tgt = len(data.src_vocab), len(data.tgt_vocab)
        provenance = {'kind': 'prepared Multi30k vocabularies', 'data_fingerprint': data.fingerprint}
    else:
        src, tgt = args.src_vocab_size, args.tgt_vocab_size
        provenance = {'kind': 'explicit vocabulary-size fixture; NOT actual Multi30k vocabulary sizes'}
    if min(src, tgt) < 4:
        p.error('Vocabulary sizes must include four special tokens')
    counts, delta = count_models(src, tgt)
    report = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
              'torch': torch.__version__, 'torch_cuda_build': torch.version.cuda,
              'cuda_available': torch.cuda.is_available(), 'vocabulary_provenance': provenance,
              'source_vocab_size': src, 'target_vocab_size': tgt, 'parameters': counts,
              'base_relative_difference': delta, 'attention_extra_parameters': counts['gru_attention']['total'] - counts['gru']['total'],
              'versions': {}, 'bert_backbone_weights_loaded': False}
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        report['gpu'] = {'name': properties.name, 'total_memory': properties.total_memory}
        # Tiny device operation verifies execution, not merely driver enumeration.
        report['gpu_operation_ok'] = bool((torch.ones(2, device='cuda') * 2).sum().item() == 4)
    for name in ('numpy','torch','PyYAML','pytest','matplotlib','sacremoses','sacrebleu','rouge-score','bert-score','transformers','datasets','huggingface-hub','filelock'):
        try:
            report['versions'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report['versions'][name] = 'MISSING'
    os.environ.setdefault('USE_TF', '0')
    os.environ.setdefault('USE_FLAX', '0')
    try:
        from bert_score.utils import model2layers
        from transformers import DebertaModel
        report['bert_dependencies_importable'] = True
        report['bert_default_layer'] = model2layers['microsoft/deberta-large-mnli']
    except (ImportError, RuntimeError) as exc:
        report['bert_dependencies_importable'] = False
        report['bert_dependency_error'] = str(exc)
    if args.output:
        write_json(project_path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_cuda and not report.get('gpu_operation_ok', False):
        raise SystemExit('CUDA execution check failed; no training was started')


if __name__ == '__main__':
    main()
