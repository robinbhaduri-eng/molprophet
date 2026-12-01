from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from evaluate_scaffolds import audit, identity, split_panels
from src import predict
from src.featurize import featurize
from train_models import build_model


@pytest.mark.parametrize("value", [None, 2, "", "  ", "C1CC", "not_a_smiles"])
def test_invalid_input(value):
    assert featurize(value) == (None, None, None)


def test_feature_contract():
    names = ["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotBonds", "Rings",
             "AromaticRings", "HeavyAtoms", "FractionCSP3", "NumAliphaticRings",
             "NumSaturatedRings", "NumHeteroatoms"]
    functions = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
                 Descriptors.NumHDonors, Descriptors.NumHAcceptors, Descriptors.NumRotatableBonds,
                 Descriptors.RingCount, Descriptors.NumAromaticRings, Descriptors.HeavyAtomCount,
                 Descriptors.FractionCSP3, Descriptors.NumAliphaticRings,
                 Descriptors.NumSaturatedRings, Descriptors.NumHeteroatoms]
    for smiles in ("CCOc1ccc2ccccc2c1", "CC1CCCCC1O", "C1=CCCCC1"):
        features, descriptors, mol = featurize(smiles)
        assert features.shape == (2061,)
        assert list(descriptors) == names
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        np.testing.assert_array_equal(features[:2048], generator.GetFingerprintAsNumPy(mol))
        np.testing.assert_allclose(features[2048:], [fn(mol) for fn in functions])


def test_audit_identity_and_conflicts():
    raw = pd.DataFrame({"smiles": ["CCO", "OCC", "[CH3:1]CO", "CC", "CC", "N",
                                  "C1CC", "F[C@H](Cl)Br", "F[C@@H](Cl)Br"],
                        "y": [1, 1, np.nan, 0, 1, np.nan, 2, 3, 4]})
    clean, report, detail = audit(raw, raw.smiles.map(identity), "y")
    assert set(clean.row) == {0, 7, 8}
    assert report["duplicate_groups"] == 2
    assert report["conflicting_groups"] == 1
    assert list(detail[detail.conflicting_labels].row) == [3, 4]
    assert identity("CC.O") != identity("CC")
    assert identity("F/C=C/F") != identity("F/C=C\\F")


def test_recorded_holdouts():
    path = Path(__file__).resolve().parents[1] / "evaluation/esol_membership.csv"
    frame = pd.read_csv(path)
    keys = frame.molecule.map(identity)
    assert keys.is_unique
    scaffolds = [MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) or "<acyclic>" for s in keys]
    assert list(frame.scaffold) == scaffolds
    assert list(split_panels(frame, 42)) == list(frame.partition)
    held = frame.partition == "scaffold_test"
    assert set(frame.scaffold[held]).isdisjoint(frame.scaffold[~held])
    assert held.sum() == (frame.partition == "random_test").sum() > 0
    assert set(frame.partition) == {"train", "random_test", "scaffold_test"}


def test_saved_model_through_app_loader(tmp_path, monkeypatch):
    X = np.stack([featurize(s)[0] for s in ("C", "CC", "CCC", "CCCC")])
    model = build_model("regression").fit(X, [1, 2, 3, 4])
    probe = featurize("CCO")[0]
    expected = model.predict([probe])[0]
    joblib.dump(model, tmp_path / "esol_model.joblib")
    monkeypatch.setattr(predict, "MODELS_DIR", tmp_path)
    loaded = predict.load_models()
    assert predict.predict(loaded, probe)["esol"]["prediction"] == expected
