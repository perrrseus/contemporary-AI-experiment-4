"""Exercise actual validation/decode/metrics together on a few synthetic rows."""
import copy
import hashlib

import pytest
import torch
import torch.nn.functional as F

from checkpoint import StopController
from data import prepare_records, collate_rows, PAD
from train import Trainer, validate


@pytest.mark.parametrize('kind', ['gru', 'transformer', 'gru_attention'])
def test_real_validation_path_and_best_hash_survives_resume(tmp_path, kind):
    rows = [{'de': 'ein Hund', 'en': 'a dog'},
            {'de': 'eine kleine Katze sitzt', 'en': 'a small cat sits'},
            {'de': 'Hund rennt', 'en': 'dog runs'}]
    prepared = prepare_records({'train': rows, 'validation': rows, 'test': rows[:1]},
                               tmp_path / 'synthetic', 'synthetic-integration', synthetic=True, min_freq=1)
    model = {'type': kind, 'dropout': .2}
    if kind == 'transformer':
        model.update(d_model=8, heads=2, encoder_layers=1, decoder_layers=1, ff_dim=16)
    else:
        model.update(embedding_dim=8, hidden_dim=12, num_layers=1)
    config = {'model': model, 'training': {'device':'cpu', 'seed':42, 'lr':.003,
              'batch_size':2, 'max_epochs':1, 'min_epochs':1, 'patience':5,
              'checkpoint_every':1, 'grad_clip':1., 'precision':'fp32', 'num_workers':0, 'teacher_forcing':1.},
              'data': {'path':'synthetic-only'}, 'decoding': {'alpha':.6, 'max_length':6}}
    path = tmp_path / 'run'
    trainer = Trainer(config, prepared, path)
    trainer.run()
    assert trainer.global_step == 2 and len(trainer.history) == 1
    assert trainer.history[0]['train_tokens'] == sum(len(r['tgt_ids']) - 1 for r in prepared.splits['train'])
    trainer.model.eval()
    batch = collate_rows(prepared.splits['validation'])
    with torch.no_grad():
        logits = trainer.model(batch['src'], batch['lengths'], batch['tgt_in'])
        expected = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch['tgt_out'].reshape(-1),
                                   ignore_index=PAD, reduction='sum') / batch['tgt_out'].ne(PAD).sum()
    assert trainer.history[0]['validation_loss'] == pytest.approx(expected.item(), abs=1e-6)
    assert 0 <= trainer.history[0]['validation_bleu4'] <= 100
    before = hashlib.sha256((path / 'best.pt').read_bytes()).hexdigest()
    resumed = Trainer(copy.deepcopy(config), prepared, path, resume_path=path / 'latest.pt')
    resumed.run()
    assert hashlib.sha256((path / 'best.pt').read_bytes()).hexdigest() == before
