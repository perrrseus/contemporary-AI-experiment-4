"""Deterministic Multi30k preparation, train-only vocabularies and batching.

Importing this module never contacts a service. Only the explicit ``prepare``
CLI command downloads the named dataset; tests use ``prepare_records``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Iterable, Mapping, Sequence
import unicodedata

import torch

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
DATASET_NAME = "bentrevett/multi30k"
EXPECTED_COUNTS = {"train": 29000, "validation": 1014, "test": 1000}
SCHEMA_VERSION = 1


def clean_text(text: str) -> str:
    """Normalize Unicode and whitespace without dropping case or punctuation."""
    if not isinstance(text, str):
        raise TypeError("Dataset text fields must be strings.")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


@lru_cache(maxsize=2)
def _moses(language: str):
    if language not in {"de", "en"}:
        raise ValueError("Only de/en are supported by this experiment.")
    try:
        from sacremoses import MosesDetokenizer, MosesTokenizer
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt: sacremoses is required.") from exc
    return MosesTokenizer(lang=language), MosesDetokenizer(lang=language)


def tokenize(text: str, language: str) -> list[str]:
    return _moses(language)[0].tokenize(clean_text(text), escape=False, return_str=False)


def detokenize(tokens: Sequence[str], language: str = "en") -> str:
    # escape=False above means literal text must not be XML-unescaped here.
    return _moses(language)[1].detokenize(list(tokens), unescape=False)


class Vocab:
    """A stable vocabulary; decode preserves UNK and stops at the first EOS."""

    def __init__(self, itos: Sequence[str]):
        self.itos = list(itos)
        if self.itos[:4] != list(SPECIAL_TOKENS):
            raise ValueError("Vocabulary must start with PAD, UNK, BOS, EOS in that order.")
        if any(not isinstance(token, str) for token in self.itos):
            raise ValueError("Vocabulary entries must be strings.")
        if len(set(self.itos)) != len(self.itos):
            raise ValueError("Duplicate vocabulary entries.")
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, sentences: Iterable[Sequence[str]], min_freq: int = 2) -> "Vocab":
        if min_freq < 1:
            raise ValueError("min_freq must be positive.")
        counts = Counter(token for sentence in sentences for token in sentence)
        if set(counts).intersection(SPECIAL_TOKENS):
            raise ValueError("A corpus token collides with a reserved special token.")
        words = sorted((word for word, count in counts.items() if count >= min_freq),
                       key=lambda word: (-counts[word], word))
        return cls([*SPECIAL_TOKENS, *words])

    def encode(self, tokens: Sequence[str], add_special: bool = True) -> list[int]:
        ids = [self.stoi.get(token, UNK) for token in tokens]
        return [BOS, *ids, EOS] if add_special else ids

    def decode(self, ids: Iterable[int], strip_special: bool = True) -> list[str]:
        result = []
        for raw_idx in ids:
            idx = int(raw_idx)
            if not 0 <= idx < len(self):
                raise ValueError(f"Token id {idx} is outside vocabulary size {len(self)}.")
            if strip_special and idx == EOS:
                break
            if strip_special and idx in (PAD, BOS):
                continue
            result.append(self.itos[idx])
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Vocab":
        return cls(value["itos"])


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_fingerprint(manifest: Mapping[str, Any]) -> str:
    return hashlib.sha256(_json_bytes({key: value for key, value in manifest.items()
                                    if key != "fingerprint"})).hexdigest()


def _nearest_rank(values: Sequence[int], quantile: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * quantile) - 1)]


def _side_statistics(rows: Sequence[Mapping[str, Any]], side: str) -> dict[str, Any]:
    lengths = [int(row[f"{side}_length"]) for row in rows]
    token_count = sum(lengths)
    oov_count = sum(row[f"{side}_ids"][1:-1].count(UNK) for row in rows)
    return {
        "sentence_count": len(rows), "token_count": token_count,
        "oov_count": oov_count, "oov_rate": oov_count / token_count if token_count else 0.0,
        "length": {"min": min(lengths), "max": max(lengths),
                   "mean": sum(lengths) / len(lengths),
                   "median": _nearest_rank(lengths, .5),
                   "p33": _nearest_rank(lengths, 1 / 3),
                   "p67": _nearest_rank(lengths, 2 / 3)},
        "length_histogram": dict(sorted(Counter(map(str, lengths)).items(), key=lambda item: int(item[0]))),
    }


@dataclass
class PreparedData:
    path: Path
    manifest: dict[str, Any]
    src_vocab: Vocab
    tgt_vocab: Vocab
    splits: dict[str, list[dict[str, Any]]]

    @property
    def fingerprint(self) -> str:
        return self.manifest["fingerprint"]

    def get_split(self, name: str) -> list[dict[str, Any]]:
        return self.splits[name]


def prepare_records(
    splits: Mapping[str, Sequence[Mapping[str, str]]],
    output_dir: str | Path,
    revision: str,
    expected_counts: Mapping[str, int] | None = None,
    min_freq: int = 2,
    synthetic: bool = False,
) -> PreparedData:
    """Prepare rows atomically, preserving official split membership and order.

    Synthetic data is explicitly marked and rejected by normal ``load_prepared``.
    ``expected_counts`` may only override official counts in synthetic tests.
    An existing output directory is never overwritten.
    """
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"Prepared data already exists: {destination}")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("An explicit dataset revision is required.")
    if set(splits) != set(EXPECTED_COUNTS):
        raise ValueError(f"Expected exactly these splits: {list(EXPECTED_COUNTS)}")
    if min_freq < 1:
        raise ValueError("min_freq must be positive.")
    if not synthetic and expected_counts is not None and dict(expected_counts) != EXPECTED_COUNTS:
        raise ValueError("Official split counts cannot be overridden for real data.")
    counts = {name: len(splits[name]) for name in EXPECTED_COUNTS}
    expected = dict(expected_counts) if expected_counts is not None else (counts if synthetic else EXPECTED_COUNTS)
    if counts != expected or any(count <= 0 for count in counts.values()):
        raise ValueError(f"Split integrity failure: expected {expected}, found {counts}")

    records: dict[str, list[dict[str, Any]]] = {}
    for split_name in EXPECTED_COUNTS:
        records[split_name] = []
        for index, raw in enumerate(splits[split_name]):
            if not isinstance(raw, Mapping) or "de" not in raw or "en" not in raw:
                raise ValueError(f"Missing de/en fields at {split_name}:{index}")
            source_tokens = tokenize(raw["de"], "de")
            target_tokens = tokenize(raw["en"], "en")
            if not source_tokens or not target_tokens:
                raise ValueError(f"Empty sentence at {split_name}:{index}; no row was silently dropped.")
            records[split_name].append({
                "id": f"{split_name}:{index}",
                "source": raw["de"], "reference": raw["en"],
                "src_tokens": source_tokens, "tgt_tokens": target_tokens,
                "src_length": len(source_tokens), "tgt_length": len(target_tokens),
            })

    src_vocab = Vocab.build((row["src_tokens"] for row in records["train"]), min_freq)
    tgt_vocab = Vocab.build((row["tgt_tokens"] for row in records["train"]), min_freq)
    for rows in records.values():
        for row in rows:
            row["src_ids"] = src_vocab.encode(row["src_tokens"])
            row["tgt_ids"] = tgt_vocab.encode(row["tgt_tokens"])

    statistics = {name: {"source": _side_statistics(rows, "src"),
                         "target": _side_statistics(rows, "tgt")}
                  for name, rows in records.items()}
    train_lengths = [row["src_length"] for row in records["train"]]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "revision": revision,
        "synthetic": bool(synthetic),
        "split_counts": counts,
        "preprocessing": {
            "normalization": "NFC", "whitespace": "collapse-and-strip",
            "lowercase": False, "min_freq": min_freq,
            "tokenizer": "sacremoses.MosesTokenizer",
            "tokenizer_version": importlib.metadata.version("sacremoses"),
            "languages": {"source": "de", "target": "en"},
            "escape": False, "detokenizer_unescape": False,
            "vocabulary_order": "frequency-descending-then-Unicode-lexicographic",
            "references": "original-English-text-not-vocabulary-roundtripped",
        },
        "special_tokens": {token: index for index, token in enumerate(SPECIAL_TOKENS)},
        "src_vocab_size": len(src_vocab), "tgt_vocab_size": len(tgt_vocab),
        "statistics": statistics,
        "length_thresholds": [_nearest_rank(train_lengths, 1 / 3), _nearest_rank(train_lengths, 2 / 3)],
        "length_group_rule": "nearest-rank train source content length; short <= q1, medium <= q2, long > q2",
        "max_decode_length": max(80, statistics["train"]["target"]["length"]["max"] + 10),
        "decode_length_convention": "generated token steps including EOS, excluding BOS",
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.prepare-", dir=destination.parent)).resolve()
    try:
        (staging / "src_vocab.json").write_bytes(_json_bytes(src_vocab.to_dict()))
        (staging / "tgt_vocab.json").write_bytes(_json_bytes(tgt_vocab.to_dict()))
        for name, rows in records.items():
            with (staging / f"{name}.jsonl").open("wb") as handle:
                for row in rows:
                    handle.write(_json_bytes(row))
        names = ["src_vocab.json", "tgt_vocab.json", *[f"{name}.jsonl" for name in EXPECTED_COUNTS]]
        manifest["files"] = {name: _sha_file(staging / name) for name in names}
        manifest["fingerprint"] = _manifest_fingerprint(manifest)
        (staging / "manifest.json").write_bytes(_json_bytes(manifest))
        if destination.exists():
            raise FileExistsError(f"Destination appeared during preparation: {destination}")
        os.replace(staging, destination)
    finally:
        # Only the unique staging directory created above can be removed.
        if staging.exists() and staging.parent == destination.parent and staging.name.startswith(f".{destination.name}.prepare-"):
            shutil.rmtree(staging)
    return load_prepared(destination, allow_synthetic=synthetic)


def load_prepared(path: str | Path, allow_synthetic: bool = False, verify: bool = True) -> PreparedData:
    directory = Path(path).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("dataset_name") != DATASET_NAME:
        raise ValueError("Unsupported prepared dataset schema or source.")
    if manifest.get("synthetic") and not allow_synthetic:
        raise ValueError("Synthetic data is for correctness tests only, not formal training/evaluation.")
    if not manifest.get("revision"):
        raise ValueError("Dataset revision is missing.")
    if manifest.get("fingerprint") != _manifest_fingerprint(manifest):
        raise ValueError("Manifest fingerprint mismatch; preparation metadata changed.")
    expected_files = {"src_vocab.json", "tgt_vocab.json", *[f"{name}.jsonl" for name in EXPECTED_COUNTS]}
    if set(manifest.get("files", {})) != expected_files:
        raise ValueError("Prepared artifact file inventory does not match the schema.")
    if verify:
        for name, expected_hash in manifest["files"].items():
            if _sha_file(directory / name) != expected_hash:
                raise ValueError(f"Data checksum mismatch: {name}")
    src_vocab = Vocab.from_dict(json.loads((directory / "src_vocab.json").read_text(encoding="utf-8")))
    tgt_vocab = Vocab.from_dict(json.loads((directory / "tgt_vocab.json").read_text(encoding="utf-8")))
    if len(src_vocab) != manifest["src_vocab_size"] or len(tgt_vocab) != manifest["tgt_vocab_size"]:
        raise ValueError("Vocabulary sizes disagree with manifest.")
    splits = {}
    for name in EXPECTED_COUNTS:
        with (directory / f"{name}.jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if len(rows) != manifest["split_counts"].get(name):
            raise ValueError(f"Split row count mismatch: {name}")
        for index, row in enumerate(rows):
            if row.get("id") != f"{name}:{index}":
                raise ValueError(f"Split order/id mismatch: {name}:{index}")
            if row["src_ids"] != src_vocab.encode(row["src_tokens"]) or row["tgt_ids"] != tgt_vocab.encode(row["tgt_tokens"]):
                raise ValueError(f"Token ids disagree with vocabulary at {name}:{index}")
            if row["src_length"] != len(row["src_tokens"]) or row["tgt_length"] != len(row["tgt_tokens"]):
                raise ValueError(f"Token length mismatch at {name}:{index}")
        splits[name] = rows
    if not manifest.get("synthetic") and manifest["split_counts"] != EXPECTED_COUNTS:
        raise ValueError("Official data must retain the 29,000/1,014/1,000 split counts.")
    return PreparedData(directory, manifest, src_vocab, tgt_vocab, splits)


def collate_rows(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Right-pad only this batch and return the shifted teacher-forcing target."""
    if not records:
        raise ValueError("Cannot collate an empty batch.")
    for row in records:
        for key in ("src_ids", "tgt_ids"):
            ids = row[key]
            if len(ids) < 2 or ids[0] != BOS or ids[-1] != EOS or PAD in ids:
                raise ValueError(f"Invalid unpadded {key} for {row.get('id', '<unknown>')}.")
    lengths = torch.tensor([len(row["src_ids"]) for row in records], dtype=torch.long)
    source = torch.full((len(records), int(lengths.max())), PAD, dtype=torch.long)
    target = torch.full((len(records), max(len(row["tgt_ids"]) for row in records)), PAD, dtype=torch.long)
    for index, row in enumerate(records):
        source[index, :len(row["src_ids"])] = torch.tensor(row["src_ids"], dtype=torch.long)
        target[index, :len(row["tgt_ids"])] = torch.tensor(row["tgt_ids"], dtype=torch.long)
    return {
        "src": source, "lengths": lengths,
        "tgt_in": target[:, :-1].contiguous(), "tgt_out": target[:, 1:].contiguous(),
        "ids": [row["id"] for row in records],
        "references": [row["reference"] for row in records],
        "source_tokens": [row.get("src_tokens", []) for row in records],
        "target_tokens": [row.get("tgt_tokens", []) for row in records],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Explicitly download and prepare the assigned Multi30k dataset.")
    prepare.add_argument("--output", type=Path, default=Path("data/processed"))
    prepare.add_argument("--revision", required=True, help="Explicit Hub commit/tag/branch, resolved and pinned to its commit SHA.")
    prepare.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    prepare.add_argument("--min-freq", type=int, default=2)
    inspect = subparsers.add_parser("inspect", help="Verify and print a prepared manifest without network access.")
    inspect.add_argument("--data", "--path", dest="path", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.output.exists():
            parser.error(f"Refusing to overwrite existing data directory: {args.output}")
        from datasets import load_dataset
        from huggingface_hub import HfApi
        revision = HfApi().dataset_info(DATASET_NAME, revision=args.revision).sha
        if not revision:
            raise RuntimeError("Hub did not resolve an immutable dataset revision.")
        dataset = load_dataset(DATASET_NAME, revision=revision, cache_dir=str(args.cache_dir))
        result = prepare_records({name: list(dataset[name]) for name in dataset}, args.output,
                                 revision=revision, min_freq=args.min_freq)
    else:
        result = load_prepared(args.path)
    print(json.dumps(result.manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
