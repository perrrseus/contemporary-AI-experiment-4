"""Read-only audit of prepared Multi30k; no model loading, training or scoring.

The audit rebuilds both vocabularies from train only, re-tokenizes every raw
sentence, and optionally compares every paired row against immutable downloaded
source files. Only the requested JSON and Markdown reports are written.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import itertools
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import (PAD, UNK, BOS, EOS, SPECIAL_TOKENS, EXPECTED_COUNTS, Vocab,
                  clean_text, tokenize, detokenize, load_prepared)
from utils import ROOT, project_path, file_sha256, write_json, atomic_text


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def side_statistics(rows, side):
    lengths = [len(row[f'{side}_tokens']) for row in rows]
    counts = Counter(token for row in rows for token in row[f'{side}_ids'])
    content_count = sum(lengths)
    oov_count = counts[UNK]
    return {
        'content_token_count': content_count,
        'oov_token_count': oov_count,
        'oov_rate': oov_count / content_count if content_count else 0.,
        'oov_rate_definition': 'UNK content-token count / all content-token count; excludes BOS/EOS/PAD',
        'length': {'min': min(lengths), 'mean': sum(lengths) / len(lengths),
                   'p50': percentile(lengths, .50), 'p90': percentile(lengths, .90),
                   'p95': percentile(lengths, .95), 'p99': percentile(lengths, .99),
                   'max': max(lengths)},
        'length_histogram': {str(k): v for k, v in sorted(Counter(lengths).items())},
        'special_marker_counts': {name: counts[idx] for idx, name in enumerate(SPECIAL_TOKENS)},
        'special_marker_definition': 'Stored unpadded sequences; BOS/EOS once per sentence, PAD expected zero',
    }


def _raw_records(path):
    text = path.read_text(encoding='utf-8-sig')
    if text.lstrip().startswith('['):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(rows, list):
        raise ValueError(f'Raw split must contain a JSON array or JSONL rows: {path}')
    return rows


def _source_split_entries(source):
    # Prefer explicit split-file mapping so no test/train filename is guessed.
    for name in ('split_files', 'raw_files'):
        value = source.get(name)
        if isinstance(value, dict) and set(EXPECTED_COUNTS).issubset(value):
            return value
    snapshot = source.get('snapshot_path')
    if snapshot:
        directory = project_path(snapshot)
        mapping = {}
        for split in EXPECTED_COUNTS:
            matches = [directory / f'{split}{suffix}' for suffix in ('.json', '.jsonl')]
            matches = [p for p in matches if p.is_file()]
            if len(matches) != 1:
                raise ValueError(f'Cannot identify one raw file for {split} in snapshot')
            mapping[split] = {'path': str(matches[0])}
        return mapping
    return None


def compare_raw_source(prepared, source_manifest_path):
    result = {'available': False, 'all_raw_pairs_and_order_equal': None,
              'note': 'No raw source mapping supplied; prepared-file fingerprints alone do not prove original text preservation.'}
    if not source_manifest_path.is_file():
        return result
    source = json.loads(source_manifest_path.read_text(encoding='utf-8'))
    result.update({'manifest_path': str(source_manifest_path),
                   'manifest_sha256': file_sha256(source_manifest_path),
                   'source_manifest': source})
    revision = source.get('revision', source.get('commit_sha', source.get('sha')))
    if revision and revision != prepared.manifest['revision']:
        raise ValueError('Raw source revision differs from prepared manifest')
    entries = _source_split_entries(source)
    if entries is None:
        return result
    files = {}
    for split, prepared_rows in prepared.splits.items():
        entry = entries[split]
        if isinstance(entry, str):
            entry = {'path': entry}
        path = project_path(entry['path'])
        actual_sha = file_sha256(path)
        if entry.get('sha256') and actual_sha != entry['sha256']:
            raise ValueError(f'Raw source hash mismatch: {split}')
        raw_rows = _raw_records(path)
        if len(raw_rows) != len(prepared_rows):
            raise ValueError(f'Raw/prepared row count mismatch: {split}')
        for index, (raw, processed) in enumerate(zip(raw_rows, prepared_rows)):
            if not isinstance(raw, dict) or not isinstance(raw.get('de'), str) or not isinstance(raw.get('en'), str):
                raise ValueError(f'Missing or invalid raw de/en at {split}:{index}')
            if raw['de'] != processed['source'] or raw['en'] != processed['reference']:
                raise ValueError(f'Raw paired text or row order changed at {split}:{index}')
        files[split] = {'path': str(path), 'bytes': path.stat().st_size,
                        'sha256': actual_sha, 'rows': len(raw_rows), 'paired_rows_equal': True}
    result.update({'available': True, 'all_raw_pairs_and_order_equal': True, 'files': files,
                   'note': 'All source/reference strings and paired row order equal the downloaded files. This is structural fidelity, not an automatic semantic translation-quality judgment.'})
    return result


def duplicates(rows):
    raw = Counter((r['source'], r['reference']) for r in rows)
    normalized = Counter((clean_text(r['source']), clean_text(r['reference'])) for r in rows)
    return {
        'raw_duplicate_pair_groups': sum(count > 1 for count in raw.values()),
        'raw_duplicate_extra_rows': sum(count - 1 for count in raw.values()),
        'normalized_duplicate_pair_groups': sum(count > 1 for count in normalized.values()),
        'normalized_duplicate_extra_rows': sum(count - 1 for count in normalized.values()),
        'repeated_source_extra_rows': len(rows) - len({r['source'] for r in rows}),
        'repeated_target_extra_rows': len(rows) - len({r['reference'] for r in rows}),
        'policy': 'All original rows retained; no deduplication or split reassignment',
        'raw_duplicate_examples': [{'source': src, 'reference': ref, 'occurrences': count}
                                   for (src, ref), count in raw.items() if count > 1][:3],
    }


def sample_rows(rows, source_vocab, target_vocab):
    indices = sorted({0, len(rows) // 2, len(rows) - 1})
    samples = []
    for index in indices:
        row = rows[index]
        item = {'id': row['id'], 'source_original': row['source'], 'reference_original': row['reference']}
        for side, lang, raw_key, vocab in [('src', 'de', 'source', source_vocab),
                                          ('tgt', 'en', 'reference', target_vocab)]:
            item[side] = {
                'cleaned': clean_text(row[raw_key]), 'tokens': row[f'{side}_tokens'],
                'ids': row[f'{side}_ids'],
                'detokenized_from_original_tokens': detokenize(row[f'{side}_tokens'], lang),
                'decoded_vocabulary_tokens': vocab.decode(row[f'{side}_ids']),
                'detokenized_from_ids': detokenize(vocab.decode(row[f'{side}_ids']), lang),
            }
        samples.append(item)
    return samples


def audit(prepared, source_manifest_path):
    if not re.fullmatch(r'[0-9a-fA-F]{40}', prepared.manifest['revision']):
        raise ValueError('Revision must be a complete immutable 40-character commit SHA')
    min_freq = prepared.manifest['preprocessing']['min_freq']
    if min_freq != 2:
        raise ValueError('The fixed experiment requires min_freq=2')
    if {name: len(rows) for name, rows in prepared.splits.items()} != EXPECTED_COUNTS:
        raise ValueError('Official split counts do not match')
    source_vocab = Vocab.build((r['src_tokens'] for r in prepared.splits['train']), min_freq)
    target_vocab = Vocab.build((r['tgt_tokens'] for r in prepared.splits['train']), min_freq)
    if source_vocab.itos != prepared.src_vocab.itos or target_vocab.itos != prepared.tgt_vocab.itos:
        raise ValueError('Stored vocabularies differ from train-only rebuild')
    checks = {'train_only_vocab_rebuild_equal': True, 'all_rows_retokenized_equal': True,
              'all_ids_roundtrip_equal': True, 'all_special_boundaries_valid': True,
              'empty_or_missing_text_rows': 0, 'reordered_or_missing_ids': 0,
              'replacement_character_rows': [], 'non_whitespace_control_character_rows': []}
    for split, rows in prepared.splits.items():
        for index, row in enumerate(rows):
            if row['id'] != f'{split}:{index}':
                raise ValueError(f'Unexpected row id at {split}:{index}')
            for side, language, raw_key, vocab in [('src','de','source',source_vocab), ('tgt','en','reference',target_vocab)]:
                raw = row.get(raw_key)
                if not isinstance(raw, str) or not clean_text(raw):
                    raise ValueError(f'Empty/missing raw text at {row["id"]} {side}')
                if tokenize(raw, language) != row[f'{side}_tokens']:
                    raise ValueError(f'Retokenization mismatch at {row["id"]} {side}')
                ids = row[f'{side}_ids']
                if vocab.encode(row[f'{side}_tokens']) != ids:
                    raise ValueError(f'Encoding mismatch at {row["id"]} {side}')
                if ids[0] != BOS or ids[-1] != EOS or ids.count(BOS) != 1 or ids.count(EOS) != 1 or PAD in ids:
                    raise ValueError(f'Invalid special token boundaries at {row["id"]} {side}')
                if '\ufffd' in raw:
                    checks['replacement_character_rows'].append({'id':row['id'], 'side':side})
                if any(ord(char) < 32 and not char.isspace() for char in raw):
                    checks['non_whitespace_control_character_rows'].append({'id':row['id'], 'side':side})
    statistics = {name: {'count':len(rows), 'source':side_statistics(rows, 'src'),
                         'target':side_statistics(rows, 'tgt'), 'duplicates':duplicates(rows)}
                  for name, rows in prepared.splits.items()}
    pair_sets = {name:{(r['source'],r['reference']) for r in rows} for name,rows in prepared.splits.items()}
    overlaps = {f'{a}__{b}':len(pair_sets[a] & pair_sets[b]) for a,b in itertools.combinations(EXPECTED_COUNTS,2)}
    file_info = {name:{'bytes':(prepared.path/name).stat().st_size, 'sha256':digest}
                 for name,digest in prepared.manifest['files'].items()}
    return {
        'audit_time': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'dataset_name': prepared.manifest['dataset_name'], 'revision':prepared.manifest['revision'],
        'data_fingerprint':prepared.fingerprint, 'prepared_path':str(prepared.path),
        'preprocessing':prepared.manifest['preprocessing'], 'split_counts':prepared.manifest['split_counts'],
        'vocab_sizes':{'source_de':len(source_vocab),'target_en':len(target_vocab)},
        'special_tokens':prepared.manifest['special_tokens'], 'files':file_info,
        'checks':checks, 'raw_source_comparison':compare_raw_source(prepared, source_manifest_path),
        'statistics':statistics, 'cross_split_exact_pair_overlap_unique_counts':overlaps,
        'duplicate_policy':'Retained original split membership and all rows; duplicates are observations, not preprocessing removals.',
        'length_definition':'Moses content-token count, including punctuation, excluding BOS/EOS/PAD; nearest-rank quantiles',
        'length_thresholds':prepared.manifest['length_thresholds'], 'max_decode_length':prepared.manifest['max_decode_length'],
        'samples':{name:sample_rows(rows,source_vocab,target_vocab) for name,rows in prepared.splits.items()},
        'models_loaded':False, 'optimizer_updates':0, 'generation_or_metric_evaluation':False,
    }


def markdown_report(result):
    lines = ['# Multi30k 数据准备与核验报告', '',
             f"审计时间：{result['audit_time']}。本报告仅进行数据读取、重分词和统计，没有模型训练或生成评价。", '',
             '## 数据版本与完整性', '',
             f"- 数据源：`{result['dataset_name']}`，German → English。",
             f"- 固定 commit SHA：`{result['revision']}`。",
             f"- 预处理指纹：`{result['data_fingerprint']}`。",
             '- train-only词表重建、全部样本重分词、Token ID与BOS/EOS边界核验通过。',
             '- 没有空文本/缺失文本；原始split和样本编号顺序保留。', '']
    source = result['raw_source_comparison']
    if source['available']:
        lines += ['全部原始德英文本对与下载文件逐行一致，配对和顺序未改变。此项证明结构保真，不等于自动确认每句翻译的语义质量。', '']
    else:
        lines += ['尚未取得可关联的原始下载文件映射；当前只能核验已处理文件的指纹与内部一致性，原文相对于下载源的逐行比对未完成。', '']
    lines += ['| Split | 样本数 | 德语内容Token | 英语内容Token | 德语OOV | 英语OOV |',
              '|---|---:|---:|---:|---:|---:|']
    for name,stat in result['statistics'].items():
        s,t=stat['source'],stat['target']
        lines += [f"| {name} | {stat['count']:,} | {s['content_token_count']:,} | {t['content_token_count']:,} | {s['oov_rate']:.4%} | {t['oov_rate']:.4%} |"]
    lines += ['', 'OOV分母是对应split/语言的全部内容Token数，不含BOS/EOS/PAD；百分比显示至4位小数，JSON保留原始计数与数值。', '',
              '## 词表与预处理', '',
              f"德语词表 **{result['vocab_sizes']['source_de']:,}**，英语词表 **{result['vocab_sizes']['target_en']:,}**，均含4个特殊标记。仅使用训练集、最低词频2；NFC与空白规范化、Moses分词、保留大小写和标点。", '',
              '`PAD=0, UNK=1, BOS=2, EOS=3`。原始英文reference保持原文，不经UNK映射后再用作评价参考。', '',
              '## 长度分布', '',
              '长度按内容Token计（含标点，不含BOS/EOS/PAD）；分位数采用nearest-rank。完整逐长度直方图见结构化JSON。', '',
              '| Split | 语言 | Min | Mean | P50 | P90 | P95 | P99 | Max |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,stat in result['statistics'].items():
        for side,language in [('source','de'),('target','en')]:
            q=stat[side]['length']
            lines += [f"| {name} | {language} | {q['min']} | {q['mean']:.3f} | {q['p50']} | {q['p90']} | {q['p95']} | {q['p99']} | {q['max']} |"]
    q1,q2=result['length_thresholds']
    lines += ['', f'长度分组仅从train德语长度确定：短句≤{q1}，中句>{q1}且≤{q2}，长句>{q2}。',
              f"最大生成步数固定为{result['max_decode_length']}（包括生成EOS，不含初始BOS）。", '',
              '## 特殊标记与重复数据', '',
              '| Split | 语言 | PAD | UNK | BOS | EOS |', '|---|---|---:|---:|---:|---:|']
    for name,stat in result['statistics'].items():
        for side,language in [('source','de'),('target','en')]:
            c=stat[side]['special_marker_counts']
            lines += [f"| {name} | {language} | {c['<pad>']} | {c['<unk>']} | {c['<bos>']} | {c['<eos>']} |"]
    lines += ['', '此表针对存储时未Padding的序列，PAD应为0；批内动态Padding在加载时执行。', '',
              '| Split | 原始重复文本对组数 | 原始重复额外行数 | 规范化后重复额外行数 |', '|---|---:|---:|---:|']
    for name,stat in result['statistics'].items():
        d=stat['duplicates']
        lines += [f"| {name} | {d['raw_duplicate_pair_groups']} | {d['raw_duplicate_extra_rows']} | {d['normalized_duplicate_extra_rows']} |"]
    lines += ['', '跨split完全相同文本对的唯一交集数量：`' + json.dumps(result['cross_split_exact_pair_overlap_unique_counts'],ensure_ascii=False) + '`。',
              '所有原始重复样本均保留，未去重、删除、补齐或重新划分；重复统计不是处理流水线重复追加样本。',
              f"含替换字符的记录数：{len(result['checks']['replacement_character_rows'])}；含非空白控制字符的记录数：{len(result['checks']['non_whitespace_control_character_rows'])}。", '',
              '## 原始文本与处理样例', '', '每个split固定展示第1、中间和最后一条。这里只检查文本/编码，不判断模型生成质量。', '']
    for split,items in result['samples'].items():
        for sample in items:
            lines += [f"### {sample['id']}", '', f"德语原文：{sample['source_original']}", '',
                      f"英语参考原文：{sample['reference_original']}", '']
            for side,language in [('src','德语'),('tgt','英语')]:
                value=sample[side]
                lines += [f"{language}规范化：{value['cleaned']}", '',
                          f"{language}Tokens：`{json.dumps(value['tokens'],ensure_ascii=False)}`", '',
                          f"{language}IDs：`{value['ids']}`", '',
                          f"{language}原Token反分词：{value['detokenized_from_original_tokens']}", '',
                          f"{language}词表ID反解：{value['detokenized_from_ids']}", '']
    lines += ['## 可追溯文件', '',
              '原始下载清单、下载时间及文件SHA256保存在data/source_manifest.json；处理文件的大小和SHA256、完整直方图、异常/重复样例及所有上述计数保存在dataset_statistics.json。数据与模型均不进入最终提交压缩包。', '']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default='data/processed')
    parser.add_argument('--source-manifest',default='data/source_manifest.json')
    parser.add_argument('--output',default='outputs/engineering/dataset_statistics.json')
    parser.add_argument('--report',default='outputs/engineering/dataset_report.md')
    args=parser.parse_args()
    prepared=load_prepared(project_path(args.data),verify=True)
    result=audit(prepared,project_path(args.source_manifest))
    write_json(project_path(args.output),result)
    atomic_text(project_path(args.report),markdown_report(result))
    print(json.dumps({'split_counts':result['split_counts'],'vocab_sizes':result['vocab_sizes'],
                      'revision':result['revision'],'raw_source_equal':result['raw_source_comparison']['all_raw_pairs_and_order_equal'],
                      'checks':result['checks']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
