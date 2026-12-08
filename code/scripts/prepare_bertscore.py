"""Download the explicitly pinned BERTScore backbone and verify every file.

No model is instantiated and no scoring or training is performed here.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[2]


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')
        name = f.name
    os.replace(name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pins', type=Path, default=ROOT / 'outputs/engineering/pinned_revisions.json')
    parser.add_argument('--cache-home', type=Path, default=ROOT / '.cache/huggingface')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/engineering/bertscore_manifest.json')
    args = parser.parse_args()
    cache_home = args.cache_home.resolve()
    os.environ['HF_HOME'] = str(cache_home)
    os.environ['HF_HUB_CACHE'] = str(cache_home / 'hub')
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
    from huggingface_hub import snapshot_download
    info = json.loads(args.pins.read_text(encoding='utf-8'))['backbone']
    if info['id'] != 'microsoft/deberta-large-mnli' or len(info['sha']) != 40:
        raise ValueError('Expected the course backbone and an immutable commit SHA')
    print(f"Downloading pinned backbone {info['id']} @ {info['sha']}", flush=True)
    started = datetime.now(timezone.utc).isoformat()
    snapshot = Path(snapshot_download(info['id'], revision=info['sha'], cache_dir=str(cache_home / 'hub'),
                                      max_workers=2, allow_patterns=[f['name'] for f in info['files']]))
    verified = []
    for expected in info['files']:
        path = snapshot / expected['name']
        size = path.stat().st_size
        sha256 = hashlib.sha256()
        git_sha1 = hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                sha256.update(block)
                git_sha1.update(block)
        if size != expected['size']:
            raise RuntimeError(f'Size mismatch for {path.name}')
        if expected['lfs']:
            if sha256.hexdigest() != expected['lfs']['sha256']:
                raise RuntimeError(f'LFS SHA256 mismatch for {path.name}')
            verification = 'Hub LFS SHA256 and byte size match'
        else:
            if git_sha1.hexdigest() != expected['blob_id']:
                raise RuntimeError(f'Git blob SHA1 mismatch for {path.name}')
            verification = 'Git blob SHA1 and byte size match'
        verified.append({'name':path.name, 'path':str(path), 'size':size,
                         'sha256':sha256.hexdigest(), 'verification':verification})
        print(f'Verified {path.name}: {size} bytes', flush=True)
    # score(model_type=the official name) does not expose a revision argument.
    # Pin the cache main ref so its unmodified default lookup resolves offline.
    ref = snapshot.parent.parent / 'refs/main'
    ref.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=ref.parent, delete=False) as f:
        f.write(info['sha'])
        temporary = f.name
    os.replace(temporary, ref)
    report = {'model_id': info['id'], 'revision': info['sha'], 'download_started_at_utc':started,
              'verified_at_utc':datetime.now(timezone.utc).isoformat(),
              'cache_home':str(cache_home), 'snapshot':str(snapshot),
              'files':verified, 'all_files_verified':True, 'main_ref':str(ref),
              'offline_loading': 'Use HF_HOME at this cache and HF_HUB_OFFLINE=1; refs/main is pinned to the verified SHA.',
              'weights_loaded':False, 'real_dataset_evaluated':False}
    atomic_json(args.output, report)
    print(json.dumps({'revision':info['sha'], 'all_files_verified':True, 'manifest':str(args.output)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
