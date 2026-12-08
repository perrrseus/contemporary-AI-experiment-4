"""Exercise real checkpoint orchestration on tiny synthetic CPU runs."""
import copy
import shutil
from pathlib import Path
import pytest
import yaml
import experiment_suite as suite
from train import Trainer
from test_resume_integration import prepared, config_for


@pytest.fixture
def setup_suite(tmp_path, prepared, monkeypatch):
    root = tmp_path / 'project'
    shutil.copytree(suite.ROOT / 'code', root / 'code', ignore=shutil.ignore_patterns('__pycache__'))
    for kind in ('gru', 'transformer', 'gru_attention'):
        config = config_for(kind)
        config['training'].update(max_epochs=2, min_epochs=1, patience=1)
        (root / 'code/configs' / (kind + '.yaml')).write_text(yaml.safe_dump(config), encoding='utf-8')
    monkeypatch.setattr(suite, 'count_models', lambda *a: None)
    calls = []
    def factory(config, data, path, resume):
        calls.append((copy.deepcopy(config), resume))
        # Fixture deliberately favors the SECOND learning rate; real validation is untouched.
        score = {0.001: 10, 0.0003: 20, 0.0001: 30}[config['training']['lr']]
        if config['model']['dropout'] == .3:
            score += 2
        return Trainer(config, data, path, resume, validation_fn=lambda *a: (1., score))
    return root, prepared, calls, factory


def test_ten_runs_selection_skip_and_integrity(setup_suite):
    root, data, calls, factory = setup_suite
    runner = suite.Suite(root, factory)
    runner.run(data)
    assert len(calls) == 10
    assert runner.state['status'] == 'completed'
    assert all(r['status'] == 'early_stopped' for r in runner.state['runs'])
    assert calls[2][0]['training']['lr'] == .0003
    assert calls[5][0]['training']['lr'] == .0001
    assert calls[6][0]['model']['dropout'] == .3
    assert [c[0]['training']['seed'] for c in calls] == [42]*7 + [2026]*3
    suite.Suite(root, factory).run(data)
    assert len(calls) == 10
    path = runner.paths['G1'] / 'metrics.csv'
    path.write_text('broken', encoding='utf-8')
    with pytest.raises(ValueError, match='metrics.csv'):
        suite.Suite(root, factory).run(data)
    assert len(calls) == 10


def test_pause_then_resume_and_fail_stop(setup_suite):
    root, data, calls, factory = setup_suite
    def pause_factory(*args):
        trainer = factory(*args)
        original = trainer.run
        trainer.run = lambda stop, **kw: original(stop, after_step=lambda t, s: s.request_stop())
        return trainer
    first = suite.Suite(root, pause_factory)
    first.run(data)
    assert first.state['status'] == 'paused'
    assert len(calls) == 1
    def fail_factory(*args):
        if len(calls) == 2:
            raise RuntimeError('injected failure')
        return factory(*args)
    with pytest.raises(RuntimeError, match='injected failure'):
        suite.Suite(root, fail_factory).run(data)
    assert calls[1][1] is not None
    last = suite.Suite(root, factory)
    assert last.state['status'] == 'failed'
    assert last.state['errors'][-1]['id'] == 'G2'
    last.run(data)
    assert len(calls) == 11  # paused G1 + resumed G1 + nine other experiments


def test_config_and_data_changes_refused(setup_suite):
    root, data, calls, factory = setup_suite
    suite.Suite(root, factory).run(data, check_only=True)
    changed = copy.copy(data)
    # PreparedData fingerprint is computed from its manifest.
    from dataclasses import replace
    changed = replace(data, manifest={**data.manifest, 'fingerprint': 'different'})
    with pytest.raises(ValueError, match='data_fingerprint'):
        suite.Suite(root, factory).run(changed)
    p = root / 'code/configs/gru.yaml'
    p.write_text(p.read_text(encoding='utf-8') + '\n# changed\n', encoding='utf-8')
    with pytest.raises(ValueError, match='source_hashes'):
        suite.Suite(root, factory).run(data)
    assert calls == []
