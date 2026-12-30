# Adaptive clustering for 5G coverage holes

Selects new base-station sites that cover weak-signal areas. Candidate sites come from HC-NLDP
clustering or from an exhaustive search over all weak bins, are screened for land class, water and
slope, and are ranked and selected under an overlap constraint.

| Notebook | Purpose |
| --- | --- |
| `notebooks/full_run_hcnldp.ipynb` | HC-NLDP, computation only, with CPU and memory measurement |
| `notebooks/full_run_exhaustive.ipynb` | the same with every weak bin as a candidate |
| `notebooks/report_hcnldp.ipynb` | HC-NLDP with every intermediate table, figure and map saved |
| `notebooks/report_exhaustive.ipynb` | the same for the exhaustive search |

The shared code is in `pipeline/`.

## Setup

1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill in the data paths, projected CRS and area bounds.
3. Open a notebook, set the values in its first cell and use **Restart Kernel and Run All**.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `AREAS` | `"A"` | `"A"`, `"B"` or `["A", "B"]` |
| `P_TARGET_DBM` | `-80` | planning target: `-70`, `-80` or `-90` |
| `BIN_FILTER` | `"F0"` | minimum samples and users per weak bin: `F0` 1, `F1` 2, `F2` 3 |
| `OVERLAP_ALLOWANCE` | `0.10` | allowed overlap between coverage discs |
| `M2_THRES` | `1.05` | minimum separation ratio from existing base stations |
| `N_SELECT` | `10` | number of sites to select |

## Data

The data is not part of this repository.

| Entry in `.env` | Content |
| --- | --- |
| `COVERAGE_CSV` | columns `s2id20, rsrp, count_samples, count_distincts, latitude, longitude` |
| `TOPOLOGY_CSV` | columns `s2id20, latitude, longitude` (one row per base station) |
| `CORINE_AREA_A`, `CORINE_AREA_B` | CORINE Land Cover 2018 GeoPackage with `Code_18` |
| `DEM_PATH` | SRTM GL1 elevation raster (WGS 84), covering both areas with a margin |

Clear notebook outputs before committing: they contain locations.
