# MolProphet

Molecular property prediction tool for drug development. Predicts aqueous solubility, blood-brain barrier permeability, and lipophilicity from molecular structure using ML models trained on [MoleculeNet](https://moleculenet.org/) benchmarks.

Built with RDKit, scikit-learn, and Streamlit. Optionally uses LLMs (GPT-4o / Claude) for medicinal chemistry analysis.

**[Live Demo](https://molprophet.streamlit.app)**

---

## Why These Properties Matter

In drug development, a molecule's physicochemical properties determine whether it can be absorbed, reach its target, and be cleared safely:

- **Solubility** — A drug must dissolve to be absorbed. Poor solubility is a leading cause of drug candidate failure.
- **BBB Permeability** — Critical for CNS drugs (neurological, psychiatric). The blood-brain barrier blocks ~98% of small molecules.
- **Lipophilicity** — Affects absorption, protein binding, metabolism, and toxicity. The "Goldilocks" range (logD 1–3) is ideal for most oral drugs.

## How It Works

1. Enter a molecule as a [SMILES](https://en.wikipedia.org/wiki/Simplified_Molecular_Input_Line_Entry_System) string (or pick a known drug)
2. RDKit converts it to Morgan fingerprints (ECFP4) + 13 physicochemical descriptors
3. Gradient Boosting models predict each property
4. Lipinski's Rule of Five is checked for oral drug-likeness
5. *(Optional)* An LLM provides medicinal chemistry analysis

## Quickstart

```bash
git clone https://github.com/robinbhaduri-eng/molprophet.git
cd molprophet
pip install -r requirements.txt

# Train models (~30 seconds)
python train_models.py

# Launch app
streamlit run app.py
```

## Performance on unfamiliar scaffolds

For ESOL aqueous solubility, the existing gradient booster’s mean absolute error rose from **0.443 to 0.750 log₁₀(mol/L)** on a holdout of unseen scaffolds. Both test panels contained 222 unique molecules and used the same model trained on 667 others. See the [benchmark report](evaluation/README.md) for the split, duplicate audit, per-molecule predictions and reproduction command.

## Legacy model performance

| Property | Dataset | Task | Metric | Score | N |
|---|---|---|---|---|---|
| Aqueous Solubility | ESOL | Regression | R² | ~0.85 | 1,128 |
| BBB Permeability | BBBP | Classification | ROC-AUC | ~0.88 | 2,039 |
| Lipophilicity | Lipophilicity | Regression | R² | ~0.72 | 4,200 |

*5-fold cross-validation on full datasets. Actual scores may vary slightly between runs.*

## Technical Details

- **Featurization:** 2048-bit Morgan fingerprints (radius 2 = ECFP4) concatenated with 13 physicochemical descriptors (MW, LogP, TPSA, HBD, HBA, rotatable bonds, ring counts, sp3 fraction, heteroatom count)
- **Models:** Gradient Boosting (scikit-learn) — 200 estimators, max depth 5, learning rate 0.1
- **Evaluation:** 5-fold cross-validation in source row order (stratified for classification)
- **LLM layer:** System prompt + structured prediction data sent to GPT-4o-mini or Claude for medicinal chemistry interpretation

## Stack

| Layer | Tool |
|---|---|
| Chemistry | RDKit (featurization, rendering) |
| ML | scikit-learn (Gradient Boosting) |
| Data | MoleculeNet (ESOL, BBBP, Lipophilicity) |
| UI | Streamlit |
| LLM | OpenAI / Anthropic (optional) |

## Author

Built by [Robin Bhaduri](https://linkedin.com/in/robin-bhaduri-866b2339) — Oxford MChem in Pharmaceutical Chemistry, 10+ years building ML-powered products at Google and Meta.
