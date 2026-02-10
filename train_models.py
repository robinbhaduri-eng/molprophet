"""Download MoleculeNet datasets, train models, and save to models/ directory.

Trains Gradient Boosting models on drug-relevant endpoints:
  ADMET:
  - ESOL: Aqueous solubility (regression)
  - BBBP: Blood-brain barrier permeability (classification)
  - Lipophilicity: logD at pH 7.4 (regression)
  Toxicity (Tox21):
  - NR-AhR: Carcinogenicity risk (classification)
  - SR-MMP: Mitochondrial toxicity (classification)
  - NR-AR: Endocrine disruption (classification)
  - SR-ARE: Oxidative stress (classification)

Features: 2048-bit Morgan fingerprints (ECFP4) + 13 physicochemical descriptors.
Evaluation: 5-fold cross-validation.

Usage:
    python train_models.py
"""

import os
import ssl
import sys
import pandas as pd
import numpy as np
import joblib
import requests
from io import StringIO
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

from src.featurize import featurize

# Work around SSL certificate issues on macOS
ssl._create_default_https_context = ssl._create_unverified_context

# --- Dataset configuration ---
DATASETS = {
    "esol": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        "smiles_col": "smiles",
        "target_col": "measured log solubility in mols per litre",
        "task": "regression",
    },
    "bbbp": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
        "smiles_col": "smiles",
        "target_col": "p_np",
        "task": "classification",
    },
    "lipophilicity": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
        "smiles_col": "smiles",
        "target_col": "exp",
        "task": "regression",
    },
}

# --- Tox21 configuration ---
TOX21_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
TOX21_ASSAYS = {
    "tox21_nr_ahr": "NR-AhR",
    "tox21_sr_mmp": "SR-MMP",
    "tox21_nr_ar": "NR-AR",
    "tox21_sr_are": "SR-ARE",
}

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


def download_dataset(name, info):
    """Download dataset CSV from MoleculeNet S3 bucket."""
    print(f"  Downloading {name}...")
    resp = requests.get(info["url"], verify=False, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    print(f"  -> {len(df)} molecules loaded")
    return df


def featurize_dataset(df, smiles_col, target_col):
    """Featurize all molecules in dataset, skipping invalid SMILES."""
    features_list = []
    targets = []
    failed = 0

    for _, row in df.iterrows():
        smi = str(row[smiles_col]).strip()
        feat, _, mol = featurize(smi)
        if feat is not None:
            features_list.append(feat)
            targets.append(row[target_col])
        else:
            failed += 1

    X = np.array(features_list)
    y = np.array(targets)
    print(f"  -> {len(X)} molecules featurized ({failed} failed)")
    return X, y


def train_and_evaluate(X, y, task):
    """Train Gradient Boosting model with 5-fold cross-validation."""
    if task == "classification":
        model = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
        )
        scores = cross_val_score(model, X, y, cv=5, scoring="roc_auc")
        metric_name = "ROC-AUC"
    else:
        model = GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
        )
        scores = cross_val_score(model, X, y, cv=5, scoring="r2")
        metric_name = "R²"

    print(f"  -> CV {metric_name}: {scores.mean():.3f} +/- {scores.std():.3f}")

    # Train final model on full dataset
    model.fit(X, y)

    metrics = {
        "cv_metric_name": metric_name,
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
        "cv_scores": scores.tolist(),
        "n_samples": len(y),
    }

    if task == "classification":
        metrics["class_distribution"] = {
            "positive": int(np.sum(y == 1)),
            "negative": int(np.sum(y == 0)),
        }

    return model, metrics


def train_tox21():
    """Download Tox21 dataset and train models for selected assay endpoints."""
    print(f"\n{'=' * 50}")
    print("Downloading Tox21 dataset...")
    print(f"{'=' * 50}")

    from io import BytesIO
    resp = requests.get(TOX21_URL, verify=False, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(BytesIO(resp.content), compression="gzip")
    print(f"  -> {len(df)} molecules loaded, {len(df.columns)} columns")

    for model_name, assay_col in TOX21_ASSAYS.items():
        print(f"\n{'=' * 50}")
        print(f"Training: {model_name} ({assay_col})")
        print(f"{'=' * 50}")

        # Drop rows with missing labels for this assay
        df_assay = df.dropna(subset=[assay_col])
        print(f"  -> {len(df_assay)} molecules with labels")

        X, y = featurize_dataset(df_assay, "smiles", assay_col)
        y = y.astype(int)

        model, metrics = train_and_evaluate(X, y, "classification")

        joblib.dump(model, os.path.join(MODELS_DIR, f"{model_name}_model.joblib"))
        joblib.dump(metrics, os.path.join(MODELS_DIR, f"{model_name}_metrics.joblib"))
        print(f"  -> Saved to models/{model_name}_model.joblib")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Train ADMET models
    for name, info in DATASETS.items():
        print(f"\n{'=' * 50}")
        print(f"Training: {name}")
        print(f"{'=' * 50}")

        df = download_dataset(name, info)
        X, y = featurize_dataset(df, info["smiles_col"], info["target_col"])
        model, metrics = train_and_evaluate(X, y, info["task"])

        joblib.dump(model, os.path.join(MODELS_DIR, f"{name}_model.joblib"))
        joblib.dump(metrics, os.path.join(MODELS_DIR, f"{name}_metrics.joblib"))
        print(f"  -> Saved to models/{name}_model.joblib")

    # Train Tox21 toxicity models
    train_tox21()

    print(f"\n{'=' * 50}")
    print("All models trained and saved!")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
