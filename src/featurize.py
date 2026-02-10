"""Molecular featurization using RDKit.

Converts SMILES strings to feature vectors combining Morgan fingerprints
(ECFP4 equivalent) with physicochemical descriptors relevant to drug development.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from rdkit.Chem import rdFingerprintGenerator
from io import BytesIO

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
    return Chem.MolFromSmiles(smiles)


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
