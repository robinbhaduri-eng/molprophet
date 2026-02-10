"""MolProphet — Molecular Property Prediction for Drug Development.

Streamlit app that predicts ADMET properties and toxicity from molecular
structure, with atom-level highlighting and optional LLM-powered analysis.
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

from src.featurize import (
    featurize,
    mol_to_image,
    compute_qed,
    compute_sa_score,
    compute_atom_weights_morgan,
    compute_atom_shap_weights,
    generate_atom_highlight_image,
)
from src.predict import (
    load_models,
    predict,
    get_feature_importance,
    compute_shap_values,
)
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
    st.markdown("### Mode")
    app_mode = st.radio(
        "Select mode:",
        ["Single Molecule", "Compare Molecules"],
        label_visibility="collapsed",
    )

    st.markdown("---")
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
        "\u2014 Oxford MChem (Pharmaceutical Chemistry) + 10 yrs ML product at Google & Meta.*"
    )


# ============================================================
# Helper: analyze one molecule (reused in both modes)
# ============================================================


def analyze_molecule(smiles, models, container, show_highlights=True, compact=False):
    """Run full analysis on a single molecule and render in the given container.

    Returns (features, descriptors, mol, results) or None if invalid.
    """
    features, descriptors, mol = featurize(smiles)
    if mol is None:
        container.error("Invalid SMILES string. Could not parse.")
        return None

    # --- Structure + Drug-likeness (left) | Predictions (right) ---
    col_mol, col_pred = container.columns([1, 2], gap="large")

    with col_mol:
        st.markdown("#### Molecular Structure")
        img_bytes = mol_to_image(mol, size=(400, 320))
        st.image(img_bytes, use_container_width=True)

        # Drug-likeness scores
        st.markdown("#### Drug-Likeness")
        qed_score = compute_qed(mol)
        sa_score = compute_sa_score(mol)

        qed_col, sa_col = st.columns(2)
        with qed_col:
            st.metric("QED Score", f"{qed_score:.2f}")
            if qed_score >= 0.67:
                st.caption(":green[Favorable] drug-likeness")
            elif qed_score >= 0.49:
                st.caption(":orange[Moderate] drug-likeness")
            else:
                st.caption(":red[Unfavorable] drug-likeness")
        with sa_col:
            st.metric("SA Score", f"{sa_score:.1f} / 10")
            if sa_score <= 3:
                st.caption(":green[Easy] to synthesize")
            elif sa_score <= 6:
                st.caption(":orange[Moderate] difficulty")
            else:
                st.caption(":red[Hard] to synthesize")

        # Lipinski
        if not compact:
            st.markdown("#### Lipinski's Rule of Five")
            st.caption("Empirical rules for oral drug-likeness")
            rules = [
                ("MW < 500", descriptors["MolWt"], 500, f"{descriptors['MolWt']:.0f}"),
                ("LogP < 5", descriptors["LogP"], 5, f"{descriptors['LogP']:.2f}"),
                ("HBD \u2264 5", descriptors["HBD"], 6, f"{int(descriptors['HBD'])}"),
                ("HBA \u2264 10", descriptors["HBA"], 11, f"{int(descriptors['HBA'])}"),
            ]
            violations = 0
            for label, value, threshold, display in rules:
                passed = value < threshold
                if not passed:
                    violations += 1
                icon = "\u2705" if passed else "\u274c"
                st.markdown(f"{icon} **{label}** \u2192 {display}")
            if violations == 0:
                st.success("No violations \u2014 good oral bioavailability predicted")
            elif violations == 1:
                st.warning(f"{violations} violation \u2014 may still be viable")
            else:
                st.error(f"{violations} violations \u2014 poor oral bioavailability likely")

    # --- Predictions ---
    with col_pred:
        results = predict(models, features)

        # Separate ADMET and Toxicity results
        admet_results = {k: v for k, v in results.items() if v.get("group") == "admet"}
        tox_results = {k: v for k, v in results.items() if v.get("group") == "toxicity"}

        # ADMET Properties
        st.markdown("#### Predicted ADMET Properties")
        for name, result in admet_results.items():
            _render_prediction(result)

        # Toxicity Profile
        if tox_results:
            st.markdown("#### Toxicity Profile")
            st.caption("Tox21 assay predictions \u2014 green = inactive (safe), red = active (toxic)")
            tox_cols = st.columns(len(tox_results))
            for i, (name, result) in enumerate(tox_results.items()):
                with tox_cols[i]:
                    prob = result["probability"]
                    is_toxic = result["prediction"] == 1
                    short_name = result["name"].split("(")[1].rstrip(")") if "(" in result["name"] else result["name"]
                    if is_toxic:
                        st.markdown(f":red[\u26a0\ufe0f **{short_name}**]")
                    else:
                        st.markdown(f":green[\u2705 **{short_name}**]")
                    st.progress(prob)
                    st.caption(f"{prob:.0%} active")

        # Descriptors
        if not compact:
            with st.expander("All Physicochemical Descriptors"):
                desc_cols = st.columns(3)
                for i, (dname, val) in enumerate(descriptors.items()):
                    with desc_cols[i % 3]:
                        if isinstance(val, float) and val != int(val):
                            st.markdown(f"**{dname}:** {val:.2f}")
                        else:
                            st.markdown(f"**{dname}:** {int(val) if isinstance(val, float) else val}")

    return features, descriptors, mol, results


def _render_prediction(result):
    """Render a single prediction result."""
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
            if "safe" in label.lower() or "non-" in label.lower() or "inactive" in label.lower():
                st.markdown(f":green[**{label}**]")
            elif prob > 0.5:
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


# ============================================================
# SINGLE MOLECULE MODE
# ============================================================
if app_mode == "Single Molecule":
    default_smiles = EXAMPLES.get(selected_example, "")
    smiles_input = st.text_input(
        "SMILES string",
        value=default_smiles,
        placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O  (Aspirin)",
    )

    if not smiles_input:
        st.info("Enter a SMILES string above or select an example molecule from the sidebar.")
        st.stop()

    result_data = analyze_molecule(smiles_input, models, st.container())
    if result_data is None:
        st.stop()
    features, descriptors, mol, results = result_data

    # ==== Atom-Level Highlighting ====
    st.markdown("---")
    st.markdown("#### Which Atoms Drive Each Prediction?")
    st.caption(
        "Atom-level attribution \u2014 red atoms contribute most to the prediction, "
        "blue atoms contribute least. **Global** uses model feature importance; "
        "**This Molecule** uses SHAP values specific to this prediction."
    )

    # Filter to only ADMET models for highlighting (they're most interpretable)
    admet_models = {k: v for k, v in models.items() if v.get("group") == "admet"}
    highlight_tabs = st.tabs([admet_models[m]["name"] for m in admet_models])

    for tab, (model_name, model_data) in zip(highlight_tabs, admet_models.items()):
        with tab:
            gcol, scol = st.columns(2)
            with gcol:
                st.markdown("**Global Importance**")
                weights = compute_atom_weights_morgan(
                    mol, model_data["model"].feature_importances_
                )
                img = generate_atom_highlight_image(mol, weights, size=(350, 280))
                st.image(img, use_container_width=True)
                st.caption("Based on model's learned feature importances across all training data")

            with scol:
                st.markdown("**This Molecule (SHAP)**")
                shap_vals = compute_shap_values({model_name: model_data}, features)
                if model_name in shap_vals:
                    shap_weights = compute_atom_shap_weights(mol, shap_vals[model_name])
                    shap_img = generate_atom_highlight_image(mol, shap_weights, size=(350, 280))
                    st.image(shap_img, use_container_width=True)
                    st.caption("SHAP values specific to this molecule's prediction")
                else:
                    st.info("SHAP values not available for this model.")

    # ==== Feature Importance ====
    st.markdown("---")
    st.markdown("#### What Drives Each Prediction?")
    st.caption(
        "Feature importance from Gradient Boosting models \u2014 shows whether the model relies "
        "more on molecular substructure (fingerprint) or physicochemical properties (descriptors)"
    )

    importances = get_feature_importance(admet_models)
    fi_tabs = st.tabs([admet_models[m]["name"] for m in importances])
    for tab, (model_name, fi_data) in zip(fi_tabs, importances.items()):
        with tab:
            fi_df = pd.DataFrame({
                "Feature": fi_data["features"],
                "Importance": fi_data["importances"],
            })
            st.bar_chart(fi_df, x="Feature", y="Importance", horizontal=True, height=420)

    # ==== LLM Analysis ====
    if llm_provider != "None (skip)" and api_key:
        st.markdown("---")
        st.markdown("#### Medicinal Chemistry Analysis")
        st.caption("AI-generated interpretation of the predicted properties")
        with st.spinner("Generating analysis..."):
            try:
                if "OpenAI" in llm_provider:
                    explanation = explain_with_openai(smiles_input, descriptors, results, api_key)
                else:
                    explanation = explain_with_anthropic(smiles_input, descriptors, results, api_key)
                st.markdown(explanation)
            except Exception as e:
                st.error(f"LLM error: {e}")
    elif llm_provider != "None (skip)" and not api_key:
        st.markdown("---")
        st.info(
            f"Enter your {llm_provider} API key in the sidebar to get an "
            "AI-powered medicinal chemistry analysis of this molecule."
        )


# ============================================================
# COMPARE MOLECULES MODE
# ============================================================
else:
    st.markdown("Compare two molecules side by side \u2014 see how structural changes affect properties.")

    comp_col1, comp_col2 = st.columns(2)
    with comp_col1:
        smiles_a = st.text_input(
            "Molecule A (SMILES)",
            value=EXAMPLES.get(selected_example, ""),
            placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
            key="smiles_a",
        )
    with comp_col2:
        smiles_b = st.text_input(
            "Molecule B (SMILES)",
            value="",
            placeholder="e.g. CC(=O)Nc1ccc(O)cc1",
            key="smiles_b",
        )

    if not smiles_a or not smiles_b:
        st.info(
            "Enter SMILES strings for both molecules. "
            "Try comparing Aspirin (`CC(=O)Oc1ccccc1C(=O)O`) with "
            "Paracetamol (`CC(=O)Nc1ccc(O)cc1`) to see how a small structural "
            "change affects drug properties."
        )
        st.stop()

    # Analyze both
    st.markdown("---")

    feat_a = featurize(smiles_a)
    feat_b = featurize(smiles_b)

    if feat_a[2] is None:
        st.error("Molecule A: invalid SMILES string.")
        st.stop()
    if feat_b[2] is None:
        st.error("Molecule B: invalid SMILES string.")
        st.stop()

    features_a, desc_a, mol_a = feat_a
    features_b, desc_b, mol_b = feat_b

    results_a = predict(models, features_a)
    results_b = predict(models, features_b)

    # --- Side by side structures ---
    struct_col_a, struct_col_b = st.columns(2)
    with struct_col_a:
        st.markdown("#### Molecule A")
        st.image(mol_to_image(mol_a, size=(350, 280)), use_container_width=True)
        qed_a, sa_a = compute_qed(mol_a), compute_sa_score(mol_a)
        st.caption(f"QED: {qed_a:.2f} | SA: {sa_a:.1f}")
    with struct_col_b:
        st.markdown("#### Molecule B")
        st.image(mol_to_image(mol_b, size=(350, 280)), use_container_width=True)
        qed_b, sa_b = compute_qed(mol_b), compute_sa_score(mol_b)
        st.caption(f"QED: {qed_b:.2f} | SA: {sa_b:.1f}")

    # --- Comparison table ---
    st.markdown("#### Property Comparison")

    comp_rows = []

    # Drug-likeness
    comp_rows.append({
        "Property": "QED (Drug-Likeness)",
        "Mol A": f"{qed_a:.2f}",
        "Mol B": f"{qed_b:.2f}",
        "Delta": f"{qed_b - qed_a:+.2f}",
    })
    comp_rows.append({
        "Property": "SA Score (Synthesis)",
        "Mol A": f"{sa_a:.1f}",
        "Mol B": f"{sa_b:.1f}",
        "Delta": f"{sa_b - sa_a:+.1f}",
    })

    # Key descriptors
    for dname in ["MolWt", "LogP", "TPSA", "HBD", "HBA"]:
        va, vb = desc_a[dname], desc_b[dname]
        delta = vb - va
        fmt = ".0f" if dname in ("HBD", "HBA") else ".2f"
        comp_rows.append({
            "Property": dname,
            "Mol A": f"{va:{fmt}}",
            "Mol B": f"{vb:{fmt}}",
            "Delta": f"{delta:+{fmt}}",
        })

    # ADMET predictions
    for key in results_a:
        ra, rb = results_a[key], results_b[key]
        if ra.get("task") == "classification":
            comp_rows.append({
                "Property": ra["name"],
                "Mol A": f"{ra['label']} ({ra['probability']:.0%})",
                "Mol B": f"{rb['label']} ({rb['probability']:.0%})",
                "Delta": f"{rb['probability'] - ra['probability']:+.0%}",
            })
        else:
            delta = rb["prediction"] - ra["prediction"]
            comp_rows.append({
                "Property": ra["name"],
                "Mol A": f"{ra['prediction']:.2f} {ra.get('unit', '')}",
                "Mol B": f"{rb['prediction']:.2f} {rb.get('unit', '')}",
                "Delta": f"{delta:+.2f}",
            })

    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.caption(
        "Delta = Molecule B minus Molecule A. "
        "In medicinal chemistry, comparing matched molecular pairs reveals "
        "how structural modifications affect drug properties (SAR analysis)."
    )


# --- Footer ---
st.markdown("---")
st.caption(
    "MolProphet | Models trained on MoleculeNet benchmarks (ESOL, BBBP, Lipophilicity, Tox21) | "
    "Featurization: Morgan fingerprints (ECFP4) + physicochemical descriptors | "
    "[Source Code](https://github.com/robinbhaduri-eng/molprophet)"
)
