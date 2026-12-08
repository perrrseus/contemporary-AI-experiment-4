"""Data contract checks; all records are tiny synthetic fixtures, never Multi30k."""
import json

import pytest
import torch

from data import BOS, EOS, PAD, UNK, EXPECTED_COUNTS, SPECIAL_TOKENS, Vocab
from data import clean_text, collate_rows, detokenize, load_prepared, prepare_records, tokenize


@pytest.fixture
def splits():
    return {
        "train": [
            {"de": "Ein Mann läuft .", "en": "A man runs ."},
            {"de": "Ein Mann sitzt .", "en": "A man sits ."},
            {"de": "Ein Mann .", "en": "A man ."},
        ],
        "validation": [{"de": "Ein Roboter .", "en": "  A robot smiles!  "}],
        "test": [{"de": "Ein Zeppelin .", "en": "An airship flies."}],
    }


def prepare(tmp_path, splits, **kwargs):
    return prepare_records(splits, tmp_path / "prepared", revision="synthetic-test-v1", synthetic=True, **kwargs)


def test_cleaning_and_moses_preserve_unicode_case():
    assert clean_text("  A\tMa\u0308dchen\n ") == "A Mädchen"
    assert tokenize("Ein Mädchen läuft.", "de") == ["Ein", "Mädchen", "läuft", "."]
    tokens = tokenize("A man doesn't stop!", "en")
    assert detokenize(tokens) == "A man doesn't stop!"


def test_vocab_train_only_and_raw_reference(tmp_path, splits):
    data = prepare(tmp_path, splits)
    assert data.src_vocab.itos[:4] == list(SPECIAL_TOKENS)
    assert data.tgt_vocab.itos[:4] == list(SPECIAL_TOKENS)
    assert "Roboter" not in data.src_vocab.stoi
    assert "robot" not in data.tgt_vocab.stoi
    assert "airship" not in data.tgt_vocab.stoi
    assert "runs" not in data.tgt_vocab.stoi  # one train occurrence < min_freq 2
    row = data.splits["validation"][0]
    assert UNK in row["tgt_ids"]
    assert row["reference"] == "  A robot smiles!  "
    assert data.splits["test"][0]["id"] == "test:0"
    assert data.manifest["split_counts"] == {"train": 3, "validation": 1, "test": 1}
    stats = data.manifest["statistics"]["validation"]["target"]
    assert stats["oov_count"] == 3  # robot, smiles, !
    assert stats["oov_rate"] == .75


def test_vocab_is_deterministic_and_decode_preserves_unk():
    a = Vocab.build([["z", "a"], ["z", "a"], ["b"]])
    b = Vocab.build([["b"], ["a", "z"], ["a", "z"]])
    assert a.itos == b.itos == [*SPECIAL_TOKENS, "a", "z"]
    assert a.encode(["a", "missing"]) == [BOS, 4, UNK, EOS]
    assert a.decode([BOS, 4, UNK, EOS, 5, PAD]) == ["a", "<unk>"]
    assert a.decode([BOS, EOS], strip_special=False) == ["<bos>", "<eos>"]
    with pytest.raises(ValueError):
        a.decode([999])


def test_dynamic_padding_shift_and_lengths(tmp_path, splits):
    data = prepare(tmp_path, splits)
    rows = [data.splits["train"][0], data.splits["train"][2]]
    batch = collate_rows(rows)
    assert batch["src"].shape == (2, 6)
    assert batch["lengths"].tolist() == [6, 5]
    assert batch["src"][1, -1].item() == PAD
    assert batch["tgt_in"][0].tolist() == rows[0]["tgt_ids"][:-1]
    assert batch["tgt_out"][0].tolist() == rows[0]["tgt_ids"][1:]
    assert batch["tgt_in"][:, 0].tolist() == [BOS, BOS]
    assert batch["tgt_out"][1, -1].item() == PAD
    assert batch["tgt_out"][1, -2].item() == EOS
    assert batch["src"].dtype == torch.long
    assert batch["references"] == [row["reference"] for row in rows]


def test_synthetic_is_rejected_by_default(tmp_path, splits):
    data = prepare(tmp_path, splits)
    with pytest.raises(ValueError, match="Synthetic"):
        load_prepared(data.path)
    restored = load_prepared(data.path, allow_synthetic=True)
    assert restored.fingerprint == data.fingerprint
    assert restored.splits == data.splits


def test_official_split_integrity_and_no_silent_filtering(tmp_path, splits):
    with pytest.raises(ValueError, match="Split integrity"):
        prepare_records(splits, tmp_path / "real", revision="test-revision")
    with pytest.raises(ValueError, match="exactly"):
        prepare_records({"train": splits["train"]}, tmp_path / "partial", "v1", synthetic=True)
    with pytest.raises(ValueError, match="cannot be overridden"):
        prepare_records(splits, tmp_path / "counts", "v1", expected_counts={"train": 3})
    splits["train"][0]["de"] = "\n\t"
    with pytest.raises(ValueError, match="Empty sentence"):
        prepare(tmp_path, splits)
    assert not (tmp_path / "prepared").exists()


def test_checksum_catches_data_or_vocab_changes(tmp_path, splits):
    data = prepare(tmp_path, splits)
    path = data.path / "test.jsonl"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        load_prepared(data.path, allow_synthetic=True)
    path.write_bytes(original)
    vocab_path = data.path / "src_vocab.json"
    vocab_path.write_text(vocab_path.read_text(encoding="utf-8").replace("Mann", "Frau"), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_prepared(data.path, allow_synthetic=True)


def test_manifest_fingerprint_catches_changed_revision(tmp_path, splits):
    data = prepare(tmp_path, splits)
    path = data.path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["revision"] = "changed"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        load_prepared(data.path, allow_synthetic=True)


def test_existing_prepared_directory_cannot_be_overwritten(tmp_path, splits):
    data = prepare(tmp_path, splits)
    with pytest.raises(FileExistsError):
        prepare(tmp_path, splits)
    assert load_prepared(data.path, allow_synthetic=True).fingerprint == data.fingerprint


def test_fingerprint_determinism_and_train_only_thresholds(tmp_path, splits):
    first = prepare_records(splits, tmp_path / "one", "synthetic-v1", synthetic=True)
    second = prepare_records(splits, tmp_path / "two", "synthetic-v1", synthetic=True)
    assert first.fingerprint == second.fingerprint
    assert first.manifest["length_thresholds"] == [3, 4]
    assert first.manifest["max_decode_length"] == 80
    splits["test"][0]["de"] = " ".join(["Zeppelin"] * 200)
    third = prepare_records(splits, tmp_path / "three", "synthetic-v1", synthetic=True)
    assert third.manifest["length_thresholds"] == first.manifest["length_thresholds"]
    assert third.src_vocab.itos == first.src_vocab.itos
    assert third.fingerprint != first.fingerprint


def test_invalid_batch_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        collate_rows([])
    with pytest.raises(ValueError, match="Invalid"):
        collate_rows([{"src_ids": [BOS, PAD, EOS], "tgt_ids": [BOS, EOS]}])
