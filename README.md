# Stock Prediction Pipeline — Clothing Store

Deep learning pipeline for predicting physical stock demand, designed to run on Mac M3 Pro (MPS backend).

## Architecture

```
Data preprocessing → Feature engineering → Deep learning model → Stock forecast
```

**Two models available:**
- **LSTM** (default) — best when you have limited data (< 10k sequences). Fast to train, low risk of overfitting.
- **Transformer** — switch to this once you have enough data (> 10k sequences). More expressive, captures longer-range dependencies.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train with synthetic data (generates sample data automatically)
python main.py --generate-data

# 3. Predict demand for a product
python predict.py --product tshirt_basic
```

## Usage

### Training
```bash
# LSTM (default, recommended to start)
python main.py

# Switch to Transformer when you have more data
python main.py --model transformer

# Custom parameters
python main.py --model lstm --epochs 100 --lr 0.0005 --seq-len 60 --horizon 14
```

### Inference
```bash
python predict.py --product jean_slim
python predict.py --product manteau_hiver --model transformer
```

## Using your own data

Replace `data/sales.csv` with your CSV file. Required columns:
- `date` — sale date (YYYY-MM-DD)
- `product_id` — product identifier
- `quantity_sold` — number of units sold

Optional columns (improve accuracy):
- `unit_price` — selling price
- `is_promo` — 1 if promotional period, 0 otherwise

Update column names in `config.py` if they differ.

## Project structure

```
stock_prediction/
├── config.py              # Centralized configuration
├── main.py                # Full training pipeline
├── predict.py             # Inference script
├── train.py               # Training loop + early stopping
├── data/
│   ├── generate_synthetic.py  # Synthetic data generator
│   └── sales.csv              # Your sales data (or generated)
├── models/
│   ├── __init__.py        # Model factory
│   ├── lstm.py            # LSTM forecaster
│   └── transformer.py     # Transformer forecaster
├── utils/
│   ├── preprocessing.py   # Data cleaning + normalization
│   ├── features.py        # Feature engineering
│   └── dataset.py         # PyTorch Dataset
├── checkpoints/           # Saved models + scalers
└── requirements.txt
```

## Device support

The pipeline auto-detects the best available device:
1. **MPS** (Apple Silicon M1/M2/M3) — default on Mac
2. **CUDA** (NVIDIA GPU) — if available
3. **CPU** — fallback
