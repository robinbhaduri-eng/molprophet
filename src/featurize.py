"""Molecular featurization using RDKit.

Converts SMILES strings to feature vectors combining Morgan fingerprints
(ECFP4 equivalent) with physicochemical descriptors relevant to drug development.
"""

import os
import sys
import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import Descriptors, Draw
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Draw import SimilarityMaps, rdMolDraw2D
from rdkit.Chem.QED import qed as _qed
from io import BytesIO

# SA Score from RDKit contrib
try:
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False

# --- Configuration ---
FINGERPRINT_BITS = 2048
FINGERPRINT_RADIUS = 2  # radius 2 = ECFP4

# Descriptor definitions (order matters — must match at training and inference)
DESCRIPTOR_NAMES = [
    "MolWt",
    "LogP",
    "TPSA",
    "HBD",
    "HBA",
    "RotBonds",
    "Rings",
    "AromaticRings",
    "HeavyAtoms",
    "FractionCSP3",
    "NumAliphaticRings",
    "NumSaturatedRings",
    "NumHeteroatoms",
]

DESCRIPTOR_FNS = [
    Descriptors.MolWt,
    Descriptors.MolLogP,
    Descriptors.TPSA,
    Descriptors.NumHDonors,
    Descriptors.NumHAcceptors,
    Descriptors.NumRotatableBonds,
    Descriptors.RingCount,
    Descriptors.NumAromaticRings,
    Descriptors.HeavyAtomCount,
    Descriptors.FractionCSP3,
    Descriptors.NumAliphaticRings,
    Descriptors.NumSaturatedRings,
    Descriptors.NumHeteroatoms,
]


def smiles_to_mol(smiles: str):
    """Parse SMILES string to RDKit molecule object."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def compute_fingerprint(mol, radius=FINGERPRINT_RADIUS, n_bits=FINGERPRINT_BITS):
    """Compute Morgan fingerprint (ECFP4 equivalent).

    Morgan fingerprints with radius 2 capture circular substructures
    equivalent to ECFP4 — widely used in cheminformatics for molecular
    similarity and property prediction.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp = gen.GetFingerprintAsNumPy(mol)
    return fp


def compute_descriptors(mol) -> dict:
    """Compute physicochemical descriptors relevant to drug development.

    Returns a dict with descriptor names as keys. Includes Lipinski-relevant
    properties (MW, LogP, HBD, HBA) plus additional descriptors for ADMET
    prediction (TPSA, rotatable bonds, aromaticity, sp3 fraction).
    """
    return {name: fn(mol) for name, fn in zip(DESCRIPTOR_NAMES, DESCRIPTOR_FNS)}


def featurize(smiles: str):
    """Convert SMILES to feature vector + descriptor dict.

    Args:
        smiles: SMILES string representing a molecule.

    Returns:
        features: numpy array (fingerprint concatenated with descriptors), or None.
        descriptors: dict of named physicochemical descriptors, or None.
        mol: RDKit Mol object, or None.
    """
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None, None, None

    fp = compute_fingerprint(mol)
    descriptors = compute_descriptors(mol)
    desc_array = np.array(list(descriptors.values()))
    features = np.concatenate([fp, desc_array])

    return features, descriptors, mol


def mol_to_image(mol, size=(400, 300)):
    """Render molecule as PNG image bytes for display."""
    img = Draw.MolToImage(mol, size=size)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ============================================================
# Drug-likeness scores (no model training required)
# ============================================================


def compute_qed(mol) -> float:
    """Quantitative Estimate of Drug-likeness (0-1, higher = more drug-like).

    QED integrates MW, LogP, HBD, HBA, PSA, rotatable bonds, aromatic rings,
    and structural alerts into a single composite score. Developed by
    Bickerton et al. (2012) as a more nuanced alternative to Lipinski's rules.
    """
    return _qed(mol)


def compute_sa_score(mol) -> float:
    """Synthetic Accessibility Score (1-10, lower = easier to synthesize).

    Estimates how difficult it would be to synthesize a molecule based on
    fragment contributions and complexity penalties. Developed by Ertl & Schuffenhauer (2009).
    Score of 1 = very easy, 10 = very hard. Returns -1 if unavailable.
    """
    if _SA_AVAILABLE:
        return sascorer.calculateScore(mol)
    return -1.0


# ============================================================
# Atom-level highlighting
# ============================================================


def get_fingerprint_bit_info(mol, radius=FINGERPRINT_RADIUS, n_bits=FINGERPRINT_BITS):
    """Get Morgan fingerprint with atom-to-bit mapping.

    Returns:
        fp: numpy fingerprint array
        bit_info: dict mapping bit index -> list of (atom_idx, radius) tuples
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    fp = gen.GetFingerprintAsNumPy(mol, additionalOutput=ao)
    bit_info = ao.GetBitInfoMap()
    return fp, bit_info


def compute_atom_weights_morgan(mol, model_importances, n_bits=FINGERPRINT_BITS):
    """Map Morgan fingerprint feature importances back to individual atoms.

    For each atom, sums the importances of all fingerprint bits that the atom
    contributes to. This reveals which parts of the molecule the model
    considers most important for its prediction.

    Args:
        mol: RDKit mol object
        model_importances: full feature importance array from a trained model
        n_bits: number of fingerprint bits (must match training)

    Returns:
        list of per-atom weight floats, length = mol.GetNumAtoms()
    """
    fp, bit_info = get_fingerprint_bit_info(mol, n_bits=n_bits)
    fp_importances = model_importances[:n_bits]

    n_atoms = mol.GetNumAtoms()
    atom_weights = [0.0] * n_atoms

    for bit_idx, atom_radius_list in bit_info.items():
        importance = fp_importances[bit_idx]
        for atom_idx, _radius in atom_radius_list:
            atom_weights[atom_idx] += importance

    # Normalize to [-1, 1] range for coloring
    max_w = max(abs(w) for w in atom_weights) if any(atom_weights) else 1.0
    if max_w > 0:
        atom_weights = [w / max_w for w in atom_weights]

    return atom_weights


def generate_atom_highlight_image(mol, atom_weights, size=(400, 300)):
    """Render molecule with atom-level importance coloring.

    Red = high positive contribution, blue = low/negative contribution.

    Args:
        mol: RDKit mol object
        atom_weights: list of per-atom weights from compute_atom_weights_morgan()
        size: (width, height) tuple

    Returns:
        PNG image bytes
    """
    d2d = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    SimilarityMaps.GetSimilarityMapFromWeights(
        mol, atom_weights, draw2d=d2d, colorMap="RdBu_r"
    )
    d2d.FinishDrawing()
    return d2d.GetDrawingText()


def compute_atom_shap_weights(mol, shap_values, n_bits=FINGERPRINT_BITS):
    """Map SHAP values for fingerprint bits back to individual atoms.

    Unlike global feature importance (which is the same for all molecules),
    SHAP values are specific to this particular molecule's prediction.

    Args:
        mol: RDKit mol object
        shap_values: 1D array of SHAP values for one prediction (length = n_features)
        n_bits: number of fingerprint bits

    Returns:
        list of per-atom SHAP weight floats
    """
    fp, bit_info = get_fingerprint_bit_info(mol, n_bits=n_bits)
    fp_shap = shap_values[:n_bits]

    n_atoms = mol.GetNumAtoms()
    atom_weights = [0.0] * n_atoms

    for bit_idx, atom_radius_list in bit_info.items():
        sv = fp_shap[bit_idx]
        for atom_idx, _radius in atom_radius_list:
            atom_weights[atom_idx] += sv

    # Normalize
    max_w = max(abs(w) for w in atom_weights) if any(atom_weights) else 1.0
    if max_w > 0:
        atom_weights = [w / max_w for w in atom_weights]

    return atom_weights
