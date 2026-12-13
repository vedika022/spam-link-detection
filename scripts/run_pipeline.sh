#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

printf '\n[1/2] Preparing the raw dataset\n'
py -3.14 src/data/download.py

printf '\n[2/2] Running the ML pipeline\n'
py -3.14 - <<'PY'

from tqdm import tqdm

from src.preprocessing.clean_data import clean_data
from src.features.feature_extraction import extract_features
from src.visualisation.eda import (plot_numerical_distribution,plot_domain_distribution,plot_categorical_distribution,plot_correlation,plot_class_distribution)
from src.train.train import train_models, save_models
from src.evaluate.evaluate import evaluate_models
from src.split.split import split_data

from pathlib import Path
import pandas as pd

progress = tqdm(
    total=9,
    desc="[1/9] Loading dataset",
    unit="stage",
    dynamic_ncols=True,
    colour="cyan",
    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
    "[{elapsed}<{remaining}]",
)

csv_path = Path.cwd() / "data" / "raw" / "malicious_phish.csv"
if not csv_path.is_file():
    raise FileNotFoundError(
        f"Dataset not found at {csv_path}. Ensure data/raw/malicious_phish.csv exists."
    )
df = pd.read_csv(csv_path)
progress.update(1)

# data cleaning
progress.set_description("[2/9] Cleaning data")
data = clean_data(df)
progress.update(1)

# feature extraction
progress.set_description("[3/9] Extracting features")
features = extract_features(data)
progress.update(1)

# Exploratory Data Analysis
progress.set_description("[4/9] Generating EDA plots")
numerical_features = ['url_len', 'digits', 'letters']

categorical_features = [
    'https', 'Shortining_Service', 'abnormal_url',
    '@', '?', '-', '=', '.', '#', '%', '+',
    '$', '!', '*', ',', '//', 'Category'
]

for feature in numerical_features:
    plot_numerical_distribution(features, feature)

for feature in categorical_features:
    plot_categorical_distribution(features, feature)

plot_domain_distribution(features)

plot_correlation(features)
plot_class_distribution(data)
progress.update(1)

# Data Splitting 
progress.set_description("[5/9] Splitting data")
X = features.drop(columns=["Category", "domain"]).copy()
y = features["Category"].astype("int64")

X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, random_state=42)
progress.update(1)

# Train baseline models
progress.set_description("[6/9] Training models")
trained_models = train_models(X_train, y_train)
progress.update(1)

# Save models
progress.set_description("[7/9] Saving models")
save_models(trained_models, X_val, y_val)
progress.update(1)

# Evaluate models
progress.set_description("[8/9] Evaluating models")
results = evaluate_models(
    trained_models,
    X_test,
    y_test
)
progress.update(1)

# Compare results
progress.set_description("[9/9] Comparing model results")
results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(
    results_df.sort_values(
        by="F1 Score",
        ascending=False
    )
)
progress.update(1)

progress.set_description("Pipeline complete")
progress.close()
PY