# Experiments

## Current structured model

`configs/structured_v8_repaired_50k.json` is the repaired control. `configs/structured_spacing_v9_50k.json` adds map-wide station-gap and corridor-length penalties. Both initialize from scratch and retain human supervision throughout training.

With the complete separately prepared dataset in `data/structured_v8`, run one arm in its own output directory.

```sh
python -m subway_designer.train_structured \
  --config configs/structured_v8_repaired_50k.json \
  --data data/structured_v8 --output runs/control --device cuda
```

For the spacing arm, use `configs/structured_spacing_v9_50k.json` and a different output directory. Resume an existing arm with the same config, data and output plus `--resume`. The runner checks protocol consistency. Do not point a fresh experiment at another arm’s output directory.

Each update includes human denoising and a 24-step geographic rollout. Gradients pass through the final four rollout steps. AdamW, gradient clipping, EMA weights, resumable checkpoints and numerical checks are used. The full 50,000 updates are a configured budget, not a completion claim.

## Generate a map

```sh
python scripts/infer_structured.py \
  --checkpoint runs/control/last.pt \
  --graph data/openstreetmap/GRAPH.json --output result.json --device cuda
```

Use the actual checkpoint location written by your runner if it differs. The script accepts structured-model checkpoints and uses their EMA weights. It feeds only geographic positions and topology to the sampler, then exports vector paths, model step and quality metrics. It does not train or select across seeds.

## Historical versions

The repository also contains the earlier free-coordinate, rounded-path and straight-refinement models. Their configs require their original data and initialization artifacts. They document the experiment history; they are not interchangeable with the structured checkpoint format.

## Figure updates

Current blog figures are bound to a checkpoint/output manifest. A final refresh must regenerate every current result with fixed seed and sampling settings, check station IDs and connections, and update checkpoint counts and provenance together. Baseline and failure figures retain their historical checkpoint IDs.

After training finishes, a separate all-city gallery will be generated from the final checkpoint and linked from the blog and personal website. It is not part of the intermediate-checkpoint release.
