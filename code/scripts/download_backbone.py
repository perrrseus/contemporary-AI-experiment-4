"""Explicit optional model-weight preparation. Never called by tests or setup."""
import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', default=str(Path(__file__).resolve().parents[2] / '.cache/huggingface'))
    args = p.parse_args()
    os.environ['HF_HOME'] = str(Path(args.cache_dir).resolve())
    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    from transformers import AutoModel, AutoTokenizer
    model_name = 'microsoft/deberta-large-mnli'
    AutoTokenizer.from_pretrained(model_name, use_fast=False)
    AutoModel.from_pretrained(model_name)
    print(f'{model_name} cached. No translation training or evaluation performed.')


if __name__ == '__main__':
    main()

