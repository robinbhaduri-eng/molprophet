"""MolProphet — Molecular Property Prediction for Drug Development.

Streamlit app that predicts aqueous solubility, blood-brain barrier permeability,
and lipophilicity from molecular structure, with optional LLM-powered analysis.
"""

import streamlit as st

st.set_page_config(
    page_title="MolProphet",
    page_icon="\u2697\ufe0f",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
st.markdown(
    """
<style>
    .block-container { padding-top: 2rem; }
    div[data-testid="stMetric"] {
        background: #1a1a2e;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #4ecdc4;
    }
    div[data-testid="stMetric"] label { font-size: 0.85rem; }
    .stProgress > div > div { background-color: #4ecdc4; }
</style>
""",
    unsafe_allow_html=True,
)

from src.featurize import featurize, mol_to_image
from src.predict import load_models, predict, get_feature_importance
from src.explain import explain_with_openai, explain_with_anthropic
import pandas as pd

# --- Example molecules (well-known drugs) ---
EXAMPLES = {
    "(enter your own)": "",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "Paracetamol (Acetaminophen)": "CC(=O)Nc1ccc(O)cc1",
    "Metformin": "CN(C)C(=N)NC(=N)N",
    "Diazepam (Valium)": "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1C",
    "Penicillin V": "CC1(C)S[C@@H]2[C@H](NC(=O)COc3ccccc3)C(=O)N2[C@@H]1C(=O)O",
    "Sorafenib (Nexavar)": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
}


@st.cache_resource
def get_models():
    """Load trained models (cached across reruns)."""
    return load_models()


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("### Load an Example")
    st.caption("Select a drug to auto-fill the SMILES input")
    selected_example = st.selectbox(
        "Pick a molecule:",
        list(EXAMPLES.keys()),
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### LLM Analysis")
    llm_provider = st.selectbox("Provider", ["None (skip)", "OpenAI", "Anthropic"])
    api_key = ""
    if llm_provider != "None (skip)":
        api_key = st.text_input(
            f"{llm_provider} API Key",
            type="password",
            help="Used only for this session. Not stored.",
        )

    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "**MolProphet** predicts drug-relevant molecular properties "
        "using ML models trained on [MoleculeNet](https://moleculenet.org/) benchmarks.\n\n"
        "Built with **RDKit** for molecular featurization, "
        "**scikit-learn** Gradient Boosting for prediction, "
        "and optional **LLM** analysis for medicinal chemistry insights."
    )
    st.markdown(
        "---\n"
        "*Built by [Robin Bhaduri](https://linkedin.com/in/robin-bhaduri-866b2339) "
        "— Oxford MChem (Pharmaceutical Chemistry) + 10 yrs ML product at Google & Meta.*"
    )


# ============================================================
# Main content
# ============================================================
st.title("MolProphet")
st.markdown(
    "Predict drug-relevant molecular properties from structure. "
    "Enter a [SMILES](https://en.wikipedia.org/wiki/Simplified_Molecular_Input_Line_Entry_System) "
    "string or pick an example drug from the sidebar."
)

# Load models
models = get_models()
if not models:
    st.error(
        "No trained models found. Run `python train_models.py` first to train models."
    )
    st.stop()

# --- SMILES input ---
default_smiles = EXAMPLES.get(selected_example, "")
smiles_input = st.text_input(
    "SMILES string",
    value=default_smiles,
    placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O  (Aspirin)",
)

if not smiles_input:
    st.info("Enter a SMILES string above or select an example molecule from the sidebar.")
    st.stop()

# --- Featurize ---
features, descriptors, mol = featurize(smiles_input)

if mol is None:
    st.error(
        "Invalid SMILES string. Could not parse the molecular structure. "
        "Please check your input."
    )
    st.stop()

# ============================================================
# Results layout
# ============================================================
col_mol, col_pred = st.columns([1, 2], gap="large")

# --- Left column: Structure + Lipinski ---
with col_mol:
    st.markdown("#### Molecular Structure")
    img_bytes = mol_to_image(mol, size=(400, 320))
    st.image(img_bytes, use_container_width=True)

    st.markdown("#### Lipinski's Rule of Five")
    st.caption("Empirical rules for oral drug-likeness")

    rules = [
        ("MW < 500", descriptors["MolWt"], 500, "lt", f"{descriptors['MolWt']:.0f}"),
        ("LogP < 5", descriptors["LogP"], 5, "lt", f"{descriptors['LogP']:.2f}"),
        ("H-bond donors \u2264 5", descriptors["HBD"], 6, "lt", f"{int(descriptors['HBD'])}"),
        ("H-bond acceptors \u2264 10", descriptors["HBA"], 11, "lt", f"{int(descriptors['HBA'])}"),
    ]
    violations = 0
    for label, value, threshold, op, display in rules:
        passed = value < threshold
        if not passed:
            violations += 1
        icon = "\u2705" if passed else "\u274c"
        st.markdown(f"{icon} **{label}** \u2192 {display}")

    if violations == 0:
        st.success("No violations — good oral bioavailability predicted")
    elif violations == 1:
        st.warning(f"{violations} violation — may still be viable")
    else:
        st.error(f"{violations} violations — poor oral bioavailability likely")

# --- Right column: Predictions ---
with col_pred:
    st.markdown("#### Predicted Properties")

    results = predict(models, features)

    for name, result in results.items():
        task = result.get("task", "regression")
        metrics = result.get("metrics", {})
        cv_mean = metrics.get("cv_mean", 0)
        cv_std = metrics.get("cv_std", 0)
        cv_metric = metrics.get("cv_metric_name", "")

        if task == "classification":
            prob = result["probability"]
            label = result["label"]

            st.markdown(f"**{result['name']}**")
            pcol, lcol = st.columns([3, 1])
            with pcol:
                st.progress(prob)
            with lcol:
                if prob > 0.5:
                    st.markdown(f":green[**{label}**]")
                else:
                    st.markdown(f":red[**{label}**]")
            st.caption(
                f"Probability: {prob:.1%} | "
                f"{result['description']} | "
                f"Model {cv_metric}: {cv_mean:.3f} \u00b1 {cv_std:.3f}"
            )
        else:
            st.metric(
                label=result["name"],
                value=f"{result['prediction']:.2f} {result.get('unit', '')}",
            )
            st.caption(
                f"{result['description']} | "
                f"Model {cv_metric}: {cv_mean:.3f} \u00b1 {cv_std:.3f}"
            )

        st.markdown("")

    # --- Descriptor table ---
    with st.expander("All Physicochemical Descriptors"):
        desc_cols = st.columns(3)
        for i, (dname, val) in enumerate(descriptors.items()):
            with desc_cols[i % 3]:
                if isinstance(val, float) and val != int(val):
                    st.markdown(f"**{dname}:** {val:.2f}")
                else:
                    st.markdown(f"**{dname}:** {int(val) if isinstance(val, float) else val}")

# ============================================================
# Feature Importance
# ============================================================
st.markdown("---")
st.markdown("#### What Drives Each Prediction?")
st.caption(
    "Feature importance from Gradient Boosting models — shows whether the model relies "
    "more on molecular substructure (fingerprint) or physicochemical properties (descriptors)"
)

importances = get_feature_importance(models)

fi_tabs = st.tabs([models[m]["name"] for m in importances])
for tab, (model_name, fi_data) in zip(fi_tabs, importances.items()):
    with tab:
        fi_df = pd.DataFrame({
            "Feature": fi_data["features"],
            "Importance": fi_data["importances"],
        })
        st.bar_chart(fi_df, x="Feature", y="Importance", horizontal=True, height=420)

# ============================================================
# LLM Analysis
# ============================================================
if llm_provider != "None (skip)" and api_key:
    st.markdown("---")
    st.markdown("#### Medicinal Chemistry Analysis")
    st.caption("AI-generated interpretation of the predicted properties")

    with st.spinner("Generating analysis..."):
        try:
            if "OpenAI" in llm_provider:
                explanation = explain_with_openai(
                    smiles_input, descriptors, results, api_key
                )
            else:
                explanation = explain_with_anthropic(
                    smiles_input, descriptors, results, api_key
                )
            st.markdown(explanation)
        except Exception as e:
            st.error(f"LLM error: {e}")

elif llm_provider != "None (skip)" and not api_key:
    st.markdown("---")
    st.info(
        f"Enter your {llm_provider} API key in the sidebar to get an "
        "AI-powered medicinal chemistry analysis of this molecule."
    )

# --- Footer ---
st.markdown("---")
st.caption(
    "MolProphet | Models trained on MoleculeNet benchmarks (ESOL, BBBP, Lipophilicity) | "
    "Featurization: Morgan fingerprints (ECFP4) + physicochemical descriptors | "
    "[Source Code](https://github.com/robinbhaduri-eng/molprophet)"
)
