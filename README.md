# Learning to Draw Subway Maps

A subway network fixes the stations and connections. Its drawing does not have to follow every bend in the tracks.

This project learns to turn geographic rail networks into schematic maps with long straight sections, 45-degree turns and more regular station spacing. A graph Transformer proposes a layout through conditional diffusion. Drawing heads choose anchors and spacing; a structured decoder constructs shared route paths while retaining the input network.

[Project blog](https://flbjcy.github.io/blog/learning-to-draw-subway-maps/) · [Map gallery](https://flbjcy.github.io/blog/learning-to-draw-subway-maps/gallery/) · [Dataset catalog](data/catalog.csv) · [Data and sources](data/README.md) · [Experiment guide](docs/experiments.md)

![Boston geographic input and generated map](figures/boston.svg)

The Boston example uses the spacing model at 42,032 updates, EMA weights, seed 4421 and 24 DDIM steps. It is the latest saved spacing checkpoint. Each gallery city defaults to four methods in a 2×2 grid—Spacing, Strict AdamW, AdamW and OPAL—with buttons to view one method at a time. The three AdamW/OPAL variants use their completed 30,000-update checkpoints. Strict AdamW replaces the older control in this display; earlier control results remain archived. Opening a city also shows its geographic input. Boston is excluded from training but has been inspected during development.

The gallery contains 332 network snapshots, including Singapore and the Belgrade and Sarajevo tramways. Each has four drawings and its geographic input. [Addition details and sources](data/gallery-trams-singapore/).

## Model

```mermaid
flowchart LR
  G[Geography and fixed network] --> E[Graph encoder]
  E --> D[Conditional diffusion]
  Z[Random noise] --> D
  D --> H[Drawing heads]
  G --> H
  H --> S[Structured decoder]
  D --> S
  G --> S
  S --> O[Station positions and route paths]
```

The [detailed architecture diagram and its Mermaid source](docs/architecture.md) show the network inputs, intermediate predictions and drawing stages.

The current architecture has about 16.3 million parameters. Every training update combines human-layout denoising and whole-network design losses. Human examples supply a design prior; geometric losses discourage bends, detours, collisions, crowding and excessive distortion. The decoder enforces horizontal, vertical and diagonal segments and consistent shared-edge geometry. Crossings and awkward layouts remain possible.

## Install and check

Requires Python 3.10 or later. GPU training requires a compatible PyTorch installation.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pytest -q
```

Tests use synthetic networks to check topology, geometry, gradients, spacing, permutation behavior and recovery. Three local-dataset checks skip when their separately prepared datasets are absent.

## Data

The reviewed training split has 78 human examples across 43 city groups, plus 103 geographic records across 102 network groups. These counts describe different kinds of examples and must not be added as independent cities. Validation records are also listed in the catalog.

- [Machine-readable catalog](data/catalog.json) with record IDs, split, station and edge counts, hashes, source links and release status.
- [Frozen training manifest](data/manifests/training.json) with quality-review decisions and city grouping.
- [49 prepared OSM geographic networks](data/openstreetmap/) distributed under ODbL with attribution to OpenStreetMap contributors.
- [Source manifests](data/manifests/) containing collection URLs, retrieval metadata and hashes.
- [Collection scripts](scripts/) for the external source collections.

The complete human-reference dataset is not bundled. Amap, Baidu and historical schematic collections have source-specific rights; a software repository license does not establish the rights to their map data. See the [data guide](data/README.md) before rebuilding. The provided subset alone does not reproduce the full training run.

Boston, Beijing, Wuxi, Macau and Xi’an remain excluded from training. All versions and local crops of a city stay in the same split. These five cities have been viewed during development, so they are not an untouched final benchmark.

## Experiments and limitations

The [November 30 results](docs/results-2026-11-30.md) include the selected control, the latest spacing snapshot, and a fixed-seed gallery of 329 network inputs. The main runs saved 42,853 and 42,032 updates; neither is reported as a completed 50,000-update run.

The [experiment guide](docs/experiments.md) identifies the current configs and explains training and inference. The blog records earlier failures as well as promising outputs. Saved figures are rendered from model coordinates without manual straightening. Checkpoint update counts are explicit; a planned 50,000-update run is not represented as complete.

The model does not yet solve label placement or parallel-line ordering. Uniform spacing, simple routes and geographic fidelity conflict, and none of the current losses guarantees a passenger-ready map.

## References

- [Reactive Optimizers (OPAL)](https://arxiv.org/abs/2610.33826), Bai, Liang, Teoh and Sitzmann, 2026.
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), Ho, Jain and Abbeel, 2020.
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), Song, Meng and Ermon, 2021.
- [DeepGD](https://arxiv.org/abs/2106.15347), Wang, Yen, Hu and Shen, 2021.
- [HouseDiffusion](https://arxiv.org/abs/2211.13287), Shabani, Hosseini and Furukawa, 2023.
- [KIT schematic metro-map research](https://i11www.iti.kit.edu/en/projects/geovis/metro).

Code by Jia Hao Liang. Data retain their original source attribution and terms.
