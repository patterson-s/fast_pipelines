# FAST BLUF Pipelines

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in this directory:

```
COHERE_API_KEY=your_key_here
```

---

## PTB — Country-level forecasts

```bash
cd ptb
python run.py          # full run
python run.py --test   # 5 cases
```

**Input files** (already in `ptb/data/`)
- `FAST-Forecast-2025-09-23.parquet`
- `violence_cm_updated.xlsx`
- `cy_covariates.json`

**Output** → `ptb/output/ptb_blufs_<datetime>/`

---

## Vito — Grid-level forecasts

```bash
cd vito
python run.py          # full run
python run.py --test   # 5 cases
```

**Input files** (already in `vito/data/`)
- `pgm_data.parquet`
- `dorazio_base.parquet`
- `dorazio_climate.parquet`

**Output** → `vito/output/vito_blufs_<datetime>/`

---

Each output folder contains `results.json` and `meta.json` (prompt, model, input files, parameters, summary).
