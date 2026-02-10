"""Load trained models and run molecular property predictions."""

import os
import joblib
import numpy as np
import shap

from src.featurize import FINGERPRINT_BITS, DESCRIPTOR_NAMES

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

# Metadata for each prediction target
MODEL_INFO = {
    "esol": {
        "name": "Aqueous Solubility",
        "unit": "log(mol/L)",
        "task": "regression",
        "group": "admet",
        "description": "Predicted aqueous solubility — critical for oral drug absorption.",
    },
    "bbbp": {
        "name": "Blood-Brain Barrier Permeability",
        "unit": "",
        "task": "classification",
        "group": "admet",
        "description": "Whether the molecule can cross the blood-brain barrier — essential for CNS drugs.",
    },
    "lipophilicity": {
        "name": "Lipophilicity",
        "unit": "logD (pH 7.4)",
        "task": "regression",
        "group": "admet",
        "description": "Lipophilicity affects absorption, distribution, metabolism, and toxicity.",
    },
    "tox21_nr_ahr": {
        "name": "NR-AhR (Carcinogenicity)",
        "unit": "",
        "task": "classification",
        "group": "toxicity",
        "description": "Aryl hydrocarbon receptor activation — linked to carcinogenicity risk.",
    },
    "tox21_sr_mmp": {
        "name": "SR-MMP (Mitochondrial Toxicity)",
        "unit": "",
        "task": "classification",
        "group": "toxicity",
        "description": "Mitochondrial membrane potential disruption — indicates cell death risk.",
    },
    "tox21_nr_ar": {
        "name": "NR-AR (Endocrine Disruption)",
        "unit": "",
        "task": "classification",
        "group": "toxicity",
        "description": "Androgen receptor binding — flags endocrine disruption potential.",
    },
    "tox21_sr_are": {
        "name": "SR-ARE (Oxidative Stress)",
        "unit": "",
        "task": "classification",
        "group": "toxicity",
        "description": "Antioxidant response element activation — indicates oxidative stress.",
    },
}


def load_models() -> dict:
    """Load all trained models and their evaluation metrics from disk.

    Returns:
        dict mapping model name to {'model', 'metrics', 'name', 'unit', 'task', 'description'}.
    """
    models = {}
    for name, info in MODEL_INFO.items():
        model_path = os.path.join(MODELS_DIR, f"{name}_model.joblib")
        metrics_path = os.path.join(MODELS_DIR, f"{name}_metrics.joblib")

        if os.path.exists(model_path):
            models[name] = {
                "model": joblib.load(model_path),
                "metrics": joblib.load(metrics_path) if os.path.exists(metrics_path) else {},
                **info,
            }
    return models


def predict(models: dict, features: np.ndarray) -> dict:
    """Run predictions across all loaded models.

    Args:
        models: dict from load_models().
        features: 1D numpy array from featurize().

    Returns:
        dict mapping model name to prediction results.
    """
    results = {}
    features_2d = features.reshape(1, -1)

    for name, model_data in models.items():
        model = model_data["model"]
        task = model_data["task"]

        if task == "classification":
            prob = model.predict_proba(features_2d)[0]
            pred = model.predict(features_2d)[0]

            # Context-appropriate labels
            group = model_data.get("group", "")
            if group == "toxicity":
                label = "Active (toxic)" if pred == 1 else "Inactive (safe)"
            else:
                label = "Permeable" if pred == 1 else "Non-permeable"

            results[name] = {
                "prediction": int(pred),
                "probability": float(prob[1]),
                "label": label,
                **{k: v for k, v in model_data.items() if k != "model"},
            }
        else:
            pred = model.predict(features_2d)[0]
            results[name] = {
                "prediction": float(pred),
                **{k: v for k, v in model_data.items() if k != "model"},
            }

    return results


def get_feature_importance(models: dict) -> dict:
    """Extract feature importances from trained models.

    Groups fingerprint bits into a single aggregate importance score
    and shows each physicochemical descriptor individually. This reveals
    whether the model relies more on molecular substructure (fingerprint)
    or global properties (descriptors).

    Returns:
        dict mapping model name to {'features': list of names, 'importances': list of floats}.
    """
    results = {}

    for name, model_data in models.items():
        model = model_data["model"]
        if not hasattr(model, "feature_importances_"):
            continue

        importances = model.feature_importances_

        # Split: first FINGERPRINT_BITS are fingerprint, rest are descriptors
        fp_importance = importances[:FINGERPRINT_BITS].sum()
        desc_importances = importances[FINGERPRINT_BITS:]

        feature_names = ["Substructure (Fingerprint)"] + list(DESCRIPTOR_NAMES)
        feature_values = [fp_importance] + list(desc_importances)

        # Sort by importance (descending)
        pairs = sorted(zip(feature_names, feature_values), key=lambda x: x[1], reverse=True)
        sorted_names, sorted_values = zip(*pairs)

        results[name] = {
            "features": list(sorted_names),
            "importances": list(sorted_values),
        }

    return results


def compute_shap_values(models: dict, features: np.ndarray) -> dict:
    """Compute SHAP values for a single molecule across all models.

    Unlike global feature importance, SHAP values explain *this specific*
    molecule's prediction — which features pushed the prediction up or down.

    Args:
        models: dict from load_models().
        features: 1D numpy array from featurize().

    Returns:
        dict mapping model name to 1D numpy array of SHAP values.
    """
    results = {}
    features_2d = features.reshape(1, -1)

    for name, model_data in models.items():
        model = model_data["model"]
        if not hasattr(model, "estimators_"):
            continue
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(features_2d)
            # sv shape: (1, n_features) for regression, or (1, n_features) for binary classification
            if isinstance(sv, list):
                # For classification, take the positive class SHAP values
                sv = sv[1]
            results[name] = sv[0]
        except Exception:
            continue

    return results
