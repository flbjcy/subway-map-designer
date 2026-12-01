# Data and provenance

Start with [catalog.csv](catalog.csv) or [catalog.json](catalog.json). Each row is one prepared record, not necessarily a whole city. Human examples may be complete source networks or reviewed local subgraphs. Geographic records contain input networks without an asserted human-designed target.

The frozen split and visual-review metadata are in [training.json](manifests/training.json). `train` and `validation` contain human examples; `geographic_train` and `geographic_validation` contain whole geographic inputs. Related versions and crops are grouped before splitting. The reserved cities are Boston, Beijing, Wuxi, Macau and Xi’an.

## Included data

The 49 JSON files in [openstreetmap](openstreetmap/) are prepared OpenStreetMap/Organic Maps geographic records. They contain canonical station IDs, normalized geographic positions, route sequences, connections and colors. The required `target` tensor is a geographic placeholder, not a human reference.

© OpenStreetMap contributors. These data are available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). [Attribution and copyright](https://www.openstreetmap.org/copyright). Source geographic and topology records are served by the [Organic Maps subway collection](https://cdn.organicmaps.app/subway/). Individual catalog rows and manifests link the source snapshots and record hashes.

## External references

Amap and Baidu data and aMetro/pMetro schematic maps are linked through the source manifests and are not redistributed here. Per-map authorship and terms may differ. Historical schematics are not treated as geographic pairs unless station and connection matching succeeds.

Use `python scripts/fetch_source.py --help` to fetch a single manifest entry and verify its SHA-256 hash. The original bulk collectors are archived in `scripts/legacy_collectors`; they require their original directory catalogs and are not standalone command-line tools. Live endpoints may have changed since collection. Compare SHA-256 hashes before using a replacement as the same snapshot.

The exact local curation chain uses `prepare`, `prepare_v4`, `prepare_v5`, `curate_humans` and `freeze_humans` in the Python package. Reproducing the full run requires obtaining the separately licensed source maps and matching the frozen manifest. Publishing the metadata does not establish permission to redistribute those maps.

## Quality checks

Checks cover station identity, route connectivity, transfer representation and finite coordinates before geometric quality. Visual-review gates cover directions, collapsed segments, overlaps, spacing and unnecessary turns. Passing a source-consistency check does not certify current operator service coverage.

Never merge stations only because their names match. Preserve canonical IDs, resolve conflicting coordinates explicitly, and keep cross-source city versions together. The five reserved city groups must not enter training.

## Expanded gallery inputs

The 212 geographic snapshots in [gallery-openstreetmap](gallery-openstreetmap/) were prepared for gallery inference only. They do not modify the frozen training split. The manifest records source hashes, canonical station IDs, resolved stop-area aliases and input hashes. Sources are the Organic Maps topology snapshots and exact station coordinates/boundaries from the public OpenStreetMap API. These derived geographic records are © OpenStreetMap contributors, ODbL.

Station names are never used for approximate identity matching. Different platform IDs remain separate; a stop-area alias is accepted only when its relation contains exactly one canonical station. Polygon stations use the center of their explicit boundary. This checks source identity and connectivity, not current operator service coverage. Staten Island Railway uses its complete 21-station all-stop route. The complete gallery and model failure exclusions are recorded in [the gallery catalog](../results/2026-11-30/gallery-catalog.json) and [expansion validation](../results/2026-11-30/gallery-expansion-validation.json).

## Singapore and tramway additions — December 1

[Three additional gallery inputs](gallery-trams-singapore/) bring the gallery to 332 network snapshots. These are inference inputs only; the training split is unchanged. The manifest and source audit record the sources, station identities and route patterns.

Belgrade uses the city's [official GTFS feed](https://data.gov.rs/sr/datasets/gradski-javni-prevoz-u-beogradu-gtfs/), version 34, under the Serbian Open Data Licence. Its 150 tram stop points and 165 connections retain the feed's separate directional platforms. Only tram routes are included. Display colors distinguish routes and are not official operator colors.

Sarajevo uses OpenStreetMap route relations for six tram lines, checked against the [GRAS route list](https://gras.ba/sektori/). Its 45 stop points and 49 connections retain OSM identities. Singapore reuses the previously collected 197-station geographic snapshot. These two derived inputs are © OpenStreetMap contributors, ODbL 1.0. These are source snapshots, not guarantees of current service coverage.
