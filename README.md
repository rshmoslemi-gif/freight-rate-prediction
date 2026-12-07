# Freight Rate Prediction

A machine-learning project that predicts freight load rates (`posted_rate`) using historical shipment features.

## Project status

- Training and scoring scripts are included.
- The exploratory analysis notebook is included.
- Example prediction outputs are included in `outputs/`.
- The original assessment datasets are **not included**. They are required to rerun model training.

## Repository structure

```text
freight-rate-prediction/
├── notebooks/
│   └── freight-rate-ml.ipynb
├── outputs/
│   ├── validation_predictions.csv
│   └── december_predictions.csv
├── results/
│   └── candidate_december.png
├── train.py
├── score.py
├── requirements.txt
└── README.md
```

## Model approach

- Target: log of rate per mile; convert predictions back to total rate using `exp(prediction) * distance`.
- Estimator: `HistGradientBoostingRegressor` with absolute-error loss.
- Feature engineering includes log distance, Haversine distance, distance ratio, absolute shipment weight, equipment type, weekday, and pickup/delivery coordinates.
- Negative weights are converted to absolute values.
- Training rows with rates far from the typical rate for the same distance bucket and equipment are excluded as outliers.
- Validation uses time-based expanding folds.
- `market_index` is excluded from the final feature set because it reduced performance on the latest validation fold.

## Requirements

Python 3.11 or 3.12 is recommended.

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run training

The original assessment CSVs must be placed in a `data/` directory with these exact names:

```text
data/
├── train_test.csv
├── validation.csv
├── validation_predictions_template.csv
└── december_chart_inputs.csv
```

Then run:

```bash
python train.py
```

The script generates `validation_predictions.csv` and `december_predictions.csv` in the project root and invokes `score.py`.

## Validate the included prediction outputs

```bash
python score.py \
  --predictions outputs/validation_predictions.csv \
  --december-predictions outputs/december_predictions.csv
```

This creates `results/candidate_december.png` only if `--output-dir results` is added:

```bash
python score.py \
  --predictions outputs/validation_predictions.csv \
  --december-predictions outputs/december_predictions.csv \
  --output-dir results
```

## Exploratory analysis

Open `notebooks/freight-rate-ml.ipynb` with JupyterLab. The notebook was used for exploratory analysis and experimentation; the final reproducible training pipeline is in `train.py`.

## Data and reproducibility note

The assessment datasets are intentionally not committed to this repository. Without those source CSVs, the training pipeline cannot be rerun from scratch. The included CSVs are prediction outputs, not the original training or validation data.
