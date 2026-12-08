"""Single metric contract for validation and all nine final decoding conditions."""
from __future__ import annotations
import importlib.metadata
import os
from pathlib import Path

BERT_MODEL = 'microsoft/deberta-large-mnli'


def _validate_pairs(candidates, references):
    if not candidates or len(candidates) != len(references):
        raise ValueError('Need a nonempty list of aligned candidates and references')
    if not all(isinstance(s, str) for s in list(candidates) + list(references)):
        raise TypeError('Metrics accept detokenized text strings')


def bleu_scores(candidates, references):
    from sacrebleu.metrics import BLEU
    _validate_pairs(candidates, references)
    result, signatures = {}, {}
    for n in (1, 2, 4):
        metric = BLEU(tokenize='13a', lowercase=False, smooth_method='exp',
                      effective_order=False, max_ngram_order=n)
        result[f'bleu{n}'] = metric.corpus_score(candidates, [references]).score
        signatures[f'bleu{n}'] = str(metric.get_signature()) + f'|max_order:{n}'
    result['bleu_signatures'] = signatures
    return result


def score_texts(candidates, references, *, include_bertscore=True, bert_device=None):
    from rouge_score.rouge_scorer import RougeScorer
    _validate_pairs(candidates, references)
    result = bleu_scores(candidates, references)
    scorer = RougeScorer(['rougeL'], use_stemmer=False)
    rouge_values = [scorer.score(ref, hyp)['rougeL'].fmeasure for hyp, ref in zip(candidates, references)]
    result['rougeL'] = sum(rouge_values) / len(rouge_values)
    result['rougeL_per_sentence'] = rouge_values
    result['bertscore_f1'] = None
    result['bertscore_f1_per_sentence'] = None
    result['complete_five_metrics'] = bool(include_bertscore)
    result['metric_config'] = {
        'bleu_scale': '0-100', 'rouge': 'rougeL sentence F1 arithmetic mean; use_stemmer=False',
        'bertscore_model': BERT_MODEL, 'bertscore_language': 'en',
        'bertscore_parameters': 'library defaults; only optional execution device may be set',
        'bertscore_device_override': bert_device,
    }
    if include_bertscore:
        # Avoid unrelated global TensorFlow/Flax installations being imported.
        os.environ.setdefault('USE_TF', '0')
        os.environ.setdefault('USE_FLAX', '0')
        os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[1] / '.cache/huggingface'))
        from bert_score import score
        from bert_score.utils import model2layers
        kwargs = dict(model_type=BERT_MODEL, lang='en', verbose=True)
        if bert_device is not None:
            kwargs['device'] = bert_device  # execution-only override, explicitly recorded
        _, _, f1 = score(candidates, references, **kwargs)
        result['bertscore_f1'] = float(f1.mean().item())
        result['bertscore_f1_per_sentence'] = f1.cpu().tolist()
        result['metric_config']['bertscore_auto_layer'] = model2layers[BERT_MODEL]
    result['versions'] = {}
    for package in ('sacrebleu', 'rouge-score', 'bert-score', 'transformers', 'torch'):
        try:
            result['versions'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result['versions'][package] = 'not installed'
    return result
