# Time-Series Foundation Model

A small PatchTST-style, channel-independent transformer trained on real public time series from four domains. The experiment measures whether cross-domain pretraining transfers zero-shot to a held-out domain, compares that model with seasonal-naive, DLinear-style and same-size in-domain supervised baselines, and evaluates how transfer scales with the number of pretraining domains.

![Experiment dashboard](results/dashboard.png)

## Key measured results

Values below are mean MASE over the 24/48/96-step forecast horizons, macro-averaged first within each domain and then across domains. Lower is better. They were produced by the committed `results/metrics.json` run, not copied from literature.

| Model | Economic | Energy | Environmental | Transport | Macro MASE | Macro sMAPE (%) |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal naive | 2.629 | 1.145 | 1.098 | 0.800 | 1.418 | 19.59 |
| DLinear-style linear | 2.510 | 1.073 | 0.908 | 1.128 | 1.405 | 20.96 |
| In-domain supervised transformer | 2.597 | 1.045 | 0.899 | 0.894 | **1.358** | 19.74 |
| Zero-shot foundation (leave-one-domain-out) | 3.530 | 1.199 | 0.944 | 2.102 | 1.944 | 25.20 |
| All-domain foundation, in-domain reference | 2.509 | 1.046 | 0.920 | 1.483 | 1.489 | 21.45 |

Main observations:

- The same-size in-domain supervised transformer had the best macro MASE (**1.358**), narrowly beating DLinear (**1.405**) and seasonal naive (**1.418**).
- Zero-shot transfer was strongly domain-dependent. On environmental data it reached **0.944** MASE, close to in-domain supervised (**0.899**) and better than seasonal naive (**1.098**). Transfer to economic and transportation series was poor.
- For the fixed held-out energy target, mean zero-shot MASE improved monotonically as the number of pretraining domains increased: **1.521** with one donor domain, **1.278** with two, and **1.199** with three.
- The all-domain model (**1.489** in-domain macro MASE) did not match the specialized in-domain models (**1.358**), especially on transportation (**1.483** versus **0.894**), indicating negative domain interference in this small model/training regime.
- Cross-domain transfer was asymmetric in the 4×4 matrix in panel (b): energy and environmental series transferred relatively well to each other, while economic-to-transportation and transportation-to-economic transfers were poor.

The full run took **203.13 seconds** of wall time on the measured Apple Silicon `mps` device in fp32 (Apple M3 Pro, 19 GB unified memory shared with other jobs), using seed **42**. Exact versions, runtime decomposition and all raw per-series/per-horizon values are in `results/metrics.json`.

## Data sources

All reported results use real public data. Raw files are cached in `data/raw/` (gitignored). `scripts/download_data.py` writes `data/raw/manifest.json` with SHA-256 checksums; the same checksums are embedded in `results/metrics.json`.

| Domain | Series used | Frequency and coverage | Public source | Preprocessing |
|---|---|---|---|---|
| Economic | FRED `DGS10`, `DFF`, `DEXUSEU`, `DCOILWTICO` | Business-daily observations, 2000-01-03 to 2024-12-31; 6,522 steps per series | [FRED](https://fred.stlouisfed.org/) CSV endpoints with fixed `cosd=2000-01-01&coed=2024-12-31` | Reindexed to business days; market holidays forward-filled up to 5 days and series boundaries back-filled up to 5 days |
| Energy | ETTh1 `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT` | Hourly, 2016-07-01 to 2018-06-26; 17,420 steps per series | [ETDataset / ETTh1.csv](https://github.com/zhouhaoyi/ETDataset) | No interpolation; channels treated as independent univariate series |
| Environmental | Jena `T (degC)`, `p (mbar)`, `rh (%)`, `VPact (mbar)` | Hourly, 2009-01-01 to 2016-10-25; 68,507 steps per series | [Jena climate zip](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip) | Ten-minute data averaged to hourly; truncated before a 73-hour missing gap near the end; the remaining 15-hour gap was time-interpolated |
| Transportation | `traffic_volume` | Hourly, 2016-01-01 to 2018-09-30; 24,096 steps | [UCI Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) | Exact duplicate timestamps averaged; longest continuous 2016-2018 segment reindexed hourly; gaps up to 12 hours time-interpolated |

The design document lists monthly macro series such as `UNRATE` as examples. I instead selected daily FRED economic/financial series because a monthly 96-step horizon spans eight years and leaves only a small number of test windows in a 15% test split. These are still real FRED economic series, and this choice is counted as a deviation from the examples rather than from the public-data requirement.

## Method

### Model

- Input context: **192** time steps; maximum direct forecast horizon: **96** steps.
- Patching: patch length **16**, stride **8**, giving **23** patches for a 192-step context.
- Channel independence: every univariate series window is an independent batch row; no cross-channel attention or covariate sharing.
- RevIN-style instance normalization: each context is normalized by its own mean and standard deviation and predictions are inverted with the same statistics.
- Transformer encoder: `d_model=64`, 4 heads, 2 layers, feed-forward width 128, dropout 0.1, fp32.
- Output head: ordered quantiles `q10/q50/q90` for all 96 horizons, produced by a median plus positive lower/upper deviations. Trainable parameter count: **493,856**.
- Loss: mean pinball loss in normalized space; AdamW, learning rate 0.001, weight decay 0.0001, batch size 192, gradient clipping 1.0.
- Maximum of 50 epochs with validation-based best-checkpoint selection and patience 10. Seed 42 plus deterministic run offsets.

### Data splitting and evaluation

- Chronological split per series: **70% train / 15% validation / 15% test**.
- Validation and test windows may use earlier history as context, but their target intervals never cross split boundaries.
- Up to 1,500 training, 192 validation and 256 test windows per series are selected with deterministic time-stratified, phase-diverse thinning.
- Reported horizons are the first **24**, **48** and **96** steps of the direct 96-step forecast. Horizons are measured in each domain's native time steps; their wall-clock durations therefore differ by domain frequency.
- MASE uses the in-sample seasonal-naive MAE on each series' training portion as its scale. Seasonal periods are 5 business days for economic, 24 hours for energy/environmental and 168 hours for transportation.
- sMAPE is reported in percent. Quantile CRPS is included in `metrics.json` as an approximation based on interpolation of only three quantile levels; it is not macro-averaged across domains because it is unit-dependent.

### Experimental runs

The full experiment trains twelve transformer models and four linear baselines:

1. Four single-domain transformers, evaluated on all four domains. These produce the 4×4 transfer matrix and the diagonal same-size in-domain supervised baseline.
2. Four leave-one-domain-out transformers, each trained on three domains and evaluated zero-shot on the held-out fourth domain.
3. One all-domain transformer, evaluated in-domain and used for the training-loss panel.
4. Three two-domain donor-pair transformers used for the energy-target scaling panel.
5. Four per-domain DLinear-style models (moving-average decomposition plus shared linear maps), plus seasonal naive.

## Repository layout

```text
src/tsfound/           # download, datasets, windows, model, baselines, training, metrics, charts
experiments/run_all.py # single experiment entry point; renders dashboard at the end
scripts/download_data.py
scripts/render_dashboard.py  # verbatim shared renderer
tests/                 # unit math tests plus a fast run_all --quick smoke test
results/               # committed measured metrics/chart/dashboard artifacts
```

## Reproduce

```bash
# From the repository root. The shared build environment is /tmp/projects1-venv.
uv pip install --python /tmp/projects1-venv/bin/python -e '.[dev]'

# Download/cache public data and write checksums.
/tmp/projects1-venv/bin/python scripts/download_data.py

# Full experiment; overwrites results/. Measured here at 203.13 seconds on MPS.
/tmp/projects1-venv/bin/python experiments/run_all.py --device auto

# Fast smoke-scale run on real cached data; write outside results/ to preserve full artifacts.
/tmp/projects1-venv/bin/python experiments/run_all.py --quick \
  --device auto --results-dir checkpoints/quick_results

# Tests: patch math, RevIN inverse, hand-checked metrics, seasonal naive,
# channel-independence shapes, chart rounding and run_all --quick end-to-end.
/tmp/projects1-venv/bin/python -m pytest -q
```

Device resolution is CUDA first, then MPS, then CPU when `--device auto`; pass `--device cpu`, `--device mps` or `--device cuda` to override. The code does not use MPS-specific operations and remains CUDA-correct.

## Limitations

- **One seed only.** Results are deterministic under the recorded software stack but no seed-to-seed uncertainty interval is reported.
- **Native-step horizons.** The 24/48/96-step horizons are consistent in model steps, not wall-clock duration: economic steps are business days while the others are hours.
- **No frequency or calendar features.** The transformer sees only the sequence values and relative patch positions. This is a clean zero-shot test but makes weekly traffic phase and macroeconomic dynamics harder to infer.
- **Uneven domain weighting.** Domains contain different numbers of series (one transportation series versus seven energy channels), so the per-series training cap does not equalize total domain mass.
- **Scaling confound.** Increasing the number of pretraining domains also increases total training windows; panel (f) therefore measures donor diversity and data volume together.
- **Sparse predictive quantiles.** CRPS is only approximate because just q10/q50/q90 are modeled. The q10/q90 interval can be wide around abrupt ETTh1 measurement jumps.
- **Data revisions and preprocessing.** FRED historical observations can be revised even for a fixed date range. Checksums record exactly what was used. Short gaps in Jena/traffic are interpolated as documented above.
- **Shared-hardware timing.** The measured wall time is real, but the MPS device was shared with other jobs and absolute runtime can vary.

## References

- Nie et al., “A Time Series is Worth 64 Words: Long-term Forecasting with Transformers” (PatchTST), ICLR 2023, arXiv:2211.14730.
- Zeng et al., “Are Transformers Effective for Time Series Forecasting?” (DLinear), AAAI 2023, arXiv:2205.13504.
- Zhou et al., ETDataset/ETT, used here through the public ETTh1 CSV.
- UCI Machine Learning Repository, Metro Interstate Traffic Volume dataset.
- Max Planck Institute for Biogeochemistry Jena climate data, used here through the public TensorFlow Keras dataset zip.
- Federal Reserve Bank of St. Louis, FRED economic data.
