"""AdamW and the user's OPAL framework, with matched training randomness."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import torch


@contextmanager
def training_rng():
    """Optimizer/agent housekeeping must not change batches, diffusion noise, or dropout."""
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(py); np.random.set_state(np_state); torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def framework_hash():
    root = Path(__file__).resolve().parents[1]/'vendor/opal'
    return hashlib.sha256(b''.join(str(p.relative_to(root)).encode()+p.read_bytes()
        for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in {'.py','.md','.json'})).hexdigest()


def make_optimizer(model, cfg, output):
    base = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                            weight_decay=cfg.get('weight_decay', .01))
    settings = cfg.get('opal')
    if settings is None:
        return base
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'vendor'))
    from opal.wrapper import wrap
    backend = settings.get('backend', 'codex')
    options = {}
    if backend == 'codex':
        options = dict(model='gpt-6-astra', effort='high',
                       binary=os.environ['METRO_CODEX_BIN'],
                       codex_home=os.environ['METRO_CODEX_HOME'],
                       timeout=settings.get('timeout', 300), retries=0,
                       unavailable_timeout=60)
    with training_rng():
        optimizer = wrap(base, model, total_steps=cfg['steps'],
            goal=settings.get('goal',
                'Learn readable subway station layouts with graph-conditioned diffusion. '
                'Minimize denoising and geometry training losses and generalize to unseen development cities. '
                'Geometry penalties warm up at update 400 and reach full weight at 800. '
                'The training loop applies a fixed gradient-norm clip of 1 before the optimizer. '
                'Model, losses, data order, evaluation and total updates are fixed; design the optimizer.'),
            backend=backend, backend_options=options,
            schedule=settings['schedule'], every=settings.get('every', 50),
            max_decisions=settings.get('max_decisions', 16), max_cost_usd=None,
            blocking=True, share_code=False, summarize=False,
            run_dir=str(Path(output)/'opal'), verbose=True,
            train_size=38, batch_size=cfg['batch_size'])
    return optimizer


def optimizer_step(optimizer, loss, opal=False):
    if not opal:
        optimizer.step()
        return
    with training_rng():
        optimizer.step(loss=loss.detach())
    # OPAL can retain a safe updater after a bad code proposal. An unavailable agent
    # is different: fail explicitly rather than presenting an AdamW-only run as OPAL.
    checked = getattr(optimizer, '_metro_checked', set())
    for path in (optimizer.run.dir/'decisions').glob('*/response.json'):
        if str(path) in checked:
            continue
        response = json.loads(path.read_text())
        if response.get('backend_error') or response.get('returncode') not in (None, 0):
            raise RuntimeError(f'OPAL agent failed; inspect {path}')
        checked.add(str(path))
    optimizer._metro_checked = checked
