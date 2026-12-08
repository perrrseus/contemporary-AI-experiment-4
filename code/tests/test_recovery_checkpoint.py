import pytest
import checkpoint as cp
from test_checkpoint import tiny_payload
from test_resume_integration import prepared, config_for, synthetic_validation


def test_memory_failure_retries_once(tmp_path, monkeypatch):
    p = tmp_path / 'latest.pt'
    value = tiny_payload()
    cp.save_checkpoint(p, value)
    original = cp.torch.save
    calls = []
    def transient(v, stream):
        calls.append(1)
        if len(calls) == 1:
            stream.write(b'partial')
            raise MemoryError('injected pressure')
        return original(v, stream)
    monkeypatch.setattr(cp.torch, 'save', transient)
    cp.save_checkpoint(p, value)
    assert len(calls) == 2
    before = p.read_bytes()
    def permanent(*a):
        calls.append(1)
        raise MemoryError('injected pressure')
    calls.clear()
    monkeypatch.setattr(cp.torch, 'save', permanent)
    with pytest.raises(MemoryError): cp.save_checkpoint(p, value)
    assert len(calls) == 2 and p.read_bytes() == before


def test_invalid_staging_never_promoted(tmp_path, monkeypatch):
    p = tmp_path / 'latest.pt'
    value = tiny_payload()
    cp.save_checkpoint(p, value)
    before = p.read_bytes()
    monkeypatch.setattr(cp.torch, 'save', lambda v, f: f.write(b'bad archive'))
    with pytest.raises(Exception): cp.save_checkpoint(p, value)
    assert p.read_bytes() == before


def test_bounded_loader_retains_full_payload(tmp_path):
    p = tmp_path / 'latest.pt'
    value = tiny_payload()
    cp.save_checkpoint(p, value)
    from test_resume_integration import assert_tree_equal
    read = cp.load_checkpoint(p)
    assert_tree_equal(value, {k:v for k,v in read.items() if k != 'schema_version'})


def test_audited_previous_recovery(tmp_path, prepared):
    from train import Trainer
    from experiment_suite import recover_latest
    from utils import file_sha256
    path = tmp_path / 'run'
    config = config_for('gru')
    trainer = Trainer(config, prepared, path, validation_fn=synthetic_validation)
    trainer.run()
    previous_hash = file_sha256(path / 'latest.prev.pt')
    (path / 'latest.pt').write_bytes(b'damaged latest')
    event = recover_latest(path, config, prepared.fingerprint)
    assert event['sha256'] == previous_hash == file_sha256(path / 'latest.pt')
    assert file_sha256(path / 'latest.prev.pt') == previous_hash
    assert next(path.glob('recovery_*/unreadable_latest.pt')).read_bytes() == b'damaged latest'
