# Visual Embeddings on 2D Maps for Global Relocalization of Industrial Mobile Robots

An offline reference implementation for recovering a robot's planar pose from two camera views, a laser scan and a saved occupancy grid.

A good image match can be several aisles away. This implementation uses the images to decide **where to search**. It returns a pose only when the scan agrees with the map and a whole-map check can rule out a sufficient rival.

```mermaid
flowchart LR
    A[Front and rear views] --> B[Visual index]
    B --> C[Five distinct regions]
    C --> D[Regional scan matching]
    E[2D occupancy grid] --> D
    F[Laser scan] --> D
    D --> G{Local support and margin}
    G -->|Pass| H{Global search}
    G -->|Weak or competing| I[Withhold pose]
    H -->|Rival or incomplete| I
    H -->|Unique| J[Planar pose]
```

## Run the example

Use Linux, Python 3.10 or newer and a C++17 compiler. Python development headers and the compiler must be available when installing. The example generates a small asymmetric room and synthetic descriptors. It needs no sensor recordings, ROS installation or model weights.

If your shell already sources ROS packages, run the example in a fresh shell or unset `PYTHONPATH` before activating the virtual environment.

```bash
git clone https://github.com/m-MARI444/Visual-Embeddings-on-2D-Maps-for-Global-Relocalizatio.git
cd Visual-Embeddings-on-2D-Maps-for-Global-Relocalizatio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
python examples/demo.py
python -m pytest -q
```

The first candidate is deliberately wrong. The demo should report `UNIQUE` near (5.325 m, 4.225 m, 0.35 rad). This checks the software path with synthetic inputs. It does not establish performance on a real site.

## Run a recorded query

See [input formats and image encoding](docs/inputs.md) for creating an index and a synchronized query.

```bash
python examples/localize.py map.yaml index.npz query.npz --policy rear_first
```

The output includes the ranked regions, scan score, search status and reason. Only `UNIQUE` includes a pose. For a weak or empty initial search, `--retry` allows up to 20 regions. The software runs offline and sends no navigation messages.

## Reproduce the study totals

```bash
python3 benchmark/report.py
```

This command reads aggregate frequency tables using the Python standard library. At a 1.5 m exclusion, the same 322 queries gave the following results under a five-region budget.

| DINOv2 retrieval order | Nearby region in top five | Regional agreement | Global check and agreement |
|---|---:|---:|---:|
| Front only | 161 | 191 | 140 |
| Rear only | 185 | 216 | 163 |
| Both, front first | 207 | 229 | 168 |
| Both, rear first | 206 | 231 | 172 |

The rear-first combination gained 23 cases and lost 14 relative to rear alone. A regional fit can recover a pose beyond the retrieval radius. The reference came from the mapping trajectory, so these counts measure agreement with a shared map. [Evaluation protocol and limitations](docs/evaluation.md) explains why a withheld result cannot establish that the robot is outside the map.

## Descriptor comparison

Keeping the rear-first search and verification fixed, 16 × 12 RGB thumbnails produced 166 top-five hits, 181 regional agreements and 125 verified agreements. DINOv2 produced 172 verified agreements on the same 322 queries. Both methods passed 103 queries, DINOv2 alone passed 69 and thumbnails alone passed 22.

We also evaluated **single-camera retrieval** across two OpenLORIS-Scene office sessions using 162 reference images from a third session. Each hit requires a reference within 0.5 m.

| Descriptor | Top one | Top five |
|---|---:|---:|
| DINOv2 | 75/130 | 109/130 |
| RGB thumbnail | 61/130 | 110/130 |

The first-choice advantage did not extend to top-five recall overall. The office test measures position retrieval only. See [the session breakdown and replay instructions](docs/evaluation.md#cross-session-retrieval) for the sampling procedure, inputs and scoring code.

## Repository guide

| Location | Contents |
|---|---|
| [src/visual_map](src/visual_map) | Image encoding, visual index, grid, scan scoring, global verification and multi-view consensus |
| [native](native) | C++17 regional search and branch-and-bound kernels |
| [examples](examples) | Synthetic recovery, index creation and offline queries |
| [benchmark](benchmark) | Grouped study outcomes, analysis code and cross-session retrieval benchmark |
| [tests](tests) | Retrieval, spatial exclusions, scan verification, consensus and benchmark checks |

The release covers the visual retrieval and planar scan experiments. It excludes the site-specific recording stack, mapping backend, separate landmark-based camera pose experiment, raw recordings, private maps, calibration and model weights.

## License

The source code is distributed under the [MIT License](LICENSE). External model code and weights are obtained separately and retain their own terms.
