# zindi-vessel-noise

Estimating the share of underwater acoustic energy contributed by an added vessel passage, for the [Underwater Vessel Noise Challenge](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge) on Zindi.

Input: 15-minute windows of 25 deci-decade band levels (31.6 Hz to 7.94 kHz, one value per minute) recorded off the South African coast. Target: added vessel energy divided by total mixture energy, in linear units.

## Layout

- `src/zvn/` package code (band-power conversion, mixture generator, models)
- `scripts/` data preparation
- `tests/` unit tests
- `notebooks/` analysis

## Data

Nothing in `data/` is committed. Place the challenge files in `data/` (`Test.csv`, `sample_submission.csv`, `sa/` from `South_African_Real_Acoustics.zip`).

External corpus: VTUAD (rebuilt) v1.3.2, Yuan et al., https://doi.org/10.5281/zenodo.23037895, CC BY 4.0, derived from Ocean Networks Canada data (https://data.oceannetworks.ca, CC BY 4.0). Only derived minute-level band summaries are produced locally; no audio is redistributed.

## Setup

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest -q
```
