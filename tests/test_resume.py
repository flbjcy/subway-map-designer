"""An interrupted run must produce the same next updates as an uninterrupted run."""
import json
import sys
from pathlib import Path
import pytest
import torch
from subway_designer import train


@pytest.mark.parametrize('prediction_type', ['epsilon', 'clean'])
def test_resume_restores_optimizer_and_rng(tmp_path, monkeypatch, prediction_type):
    cfg = dict(model=dict(width=32, heads=4, encoder_layers=1,
                          denoiser_layers=1, dropout=.1, stable_blocks=prediction_type=='clean'),
               timesteps=20, sample_steps=3, steps=4, batch_size=2,
               activation_rms_limit=50, seed=123, lr=.001, cpu_threads=1, eval_every=2,
               geometry_warmup_steps=100, sample_cities=1, prediction_type=prediction_type, edge_vector_weight=.15 if prediction_type=='clean' else 0)
    config = tmp_path/'config.json'
    config.write_text(json.dumps(cfg))

    def run(output, resume=False):
        argv = ['train', '--config', str(config), '--synthetic',
                '--output', str(output)]
        if resume:
            argv.append('--resume')
        monkeypatch.setattr(sys, 'argv', argv)
        train.main()

    complete, interrupted = tmp_path/'complete', tmp_path/'interrupted'
    run(complete)
    original_save = torch.save

    class Interrupted(Exception):
        pass

    def stop_after_checkpoint(state, path):
        original_save(state, path)
        Path(path).replace(Path(path).parent/'last.pt')
        raise Interrupted()

    monkeypatch.setattr(torch, 'save', stop_after_checkpoint)
    with pytest.raises(Interrupted):
        run(interrupted)
    monkeypatch.setattr(torch, 'save', original_save)
    run(interrupted, resume=True)
    a = torch.load(complete/'last.pt', weights_only=False)
    b = torch.load(interrupted/'last.pt', weights_only=False)
    assert a['step'] == b['step'] == 4
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
