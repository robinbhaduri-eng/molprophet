"""Audit MoleculeNet labels and compare two ESOL test panels with a shared fit."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from catboost import CatBoostRegressor
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.featurize import featurize, smiles_to_mol
from train_models import DATASETS, TOX21_ASSAYS, TOX21_URL, build_model

SEED = 42
CHECKSUMS = {
    "BBBP.csv": "d07a38487aeac5cee5508413e468043ef3097451d2a112701c2d60be9ec6b662",
    "Lipophilicity.csv": "aed41590cb30609d51d8e08ad3ff06495a76e80e211358801f596b10da69bacd",
    "delaney-processed.csv": "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189",
    "tox21.csv.gz": "45d09792492ce049039dd24aa27b07fc79ce20c573187d4d90bcd178c0c0d360",
}


def read_dataset(url, cache):
    path = cache / url.split("/")[-1]
    if path.exists():
        data = path.read_bytes()
    else:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[path.name]:
        raise ValueError(f"Unexpected input checksum for {path.name}")
    if not path.exists():
        path.write_bytes(data)
    return pd.read_csv(path)


def identity(smiles):
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def audit(frame, keys, column):
    rows = pd.DataFrame({"molecule": keys, "label": frame[column], "row": frame.index})
    valid = rows.dropna(subset=["molecule"])
    counts = valid.groupby("molecule").size()
    duplicates = counts[counts > 1].index
    labeled = valid[np.isfinite(valid.label)]
    conflicts = labeled.groupby("molecule").label.nunique()
    conflicts = conflicts[conflicts > 1].index
    clean = labeled[~labeled.molecule.isin(conflicts)].drop_duplicates("molecule")
    detail = valid[valid.molecule.isin(duplicates)].copy()
    detail["conflicting_labels"] = detail.molecule.isin(conflicts)
    summary = dict(raw_rows=len(rows), invalid_structure_rows=len(rows)-len(valid),
                   missing_or_nonfinite_label_rows=int((~np.isfinite(rows.label)).sum()),
                   valid_unique_structures=len(counts), duplicate_groups=len(duplicates),
                   extra_duplicate_rows=len(valid)-len(counts), conflicting_groups=len(conflicts),
                   usable_unique_labeled=len(clean))
    return clean.sort_values("molecule").reset_index(drop=True), summary, detail


def split_panels(frame, seed):
    """Reserve whole scaffolds first, then sample an equal-sized random panel."""
    rng = np.random.default_rng(seed)
    sizes = frame.groupby("scaffold").size()
    target = round(0.2 * len(frame))
    selected = []
    remaining = target
    for scaffold in rng.permutation(sizes.index):
        if sizes[scaffold] <= remaining:
            selected.append(scaffold)
            remaining -= sizes[scaffold]
        if remaining == 0:
            break
    held = frame.scaffold.isin(selected)
    if held.sum() < 2:
        raise ValueError("Too few molecules fit in the scaffold panel")
    parts = pd.Series("train", index=frame.index)
    parts.loc[held] = "scaffold_test"
    parts.loc[rng.choice(frame.index[~held], size=held.sum(), replace=False)] = "random_test"
    return parts


def evaluate(frame):
    frame = frame.copy()
    frame["scaffold"] = [MurckoScaffoldSmiles(smiles=s, includeChirality=False) or "<acyclic>"
                         for s in frame.molecule]
    frame["partition"] = split_panels(frame, SEED)
    X = np.stack([featurize(s)[0] for s in frame.molecule])
    train = frame.partition == "train"
    result = {}
    for name, model in [
        ("existing", build_model("regression")),
        ("catboost", CatBoostRegressor(iterations=200, depth=5, learning_rate=0.1,
                                      random_seed=SEED, thread_count=1, verbose=False,
                                      allow_writing_files=False)),
    ]:
        model.fit(X[train], frame.label[train])
        result[name] = {}
        for panel in ("random_test", "scaffold_test"):
            mask = frame.partition == panel
            pred = model.predict(X[mask])
            frame.loc[mask, name + "_prediction"] = pred
            y = frame.label[mask]
            result[name][panel] = dict(r2=r2_score(y, pred), mae=mean_absolute_error(y, pred),
                                       rmse=root_mean_squared_error(y, pred))
    counts = {}
    for panel, group in frame.groupby("partition"):
        counts[panel] = dict(molecules=len(group), scaffolds=group.scaffold.nunique(),
                             molecules_with_train_scaffold=int(group.scaffold.isin(frame.scaffold[train]).sum()))
    return frame, counts, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("evaluation"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    reports, details = {}, []
    sources = [(d["url"], {name: d["target_col"]}) for name, d in DATASETS.items()]
    sources.append((TOX21_URL, TOX21_ASSAYS))
    for url, targets in sources:
        raw = read_dataset(url, args.cache)
        mapping = {s: identity(s) for s in raw.smiles.unique()}
        keys = raw.smiles.map(mapping)
        for name, col in targets.items():
            clean, reports[name], duplicates = audit(raw, keys, col)
            details.append(duplicates.assign(endpoint=name))
            if name == "esol":
                esol = clean
    manifest, counts, scores = evaluate(esol)
    manifest.to_csv(args.out / "esol_membership.csv", index=False)
    pd.concat(details).to_csv(args.out / "duplicate_rows.csv", index=False)
    environment = {p: version(p) for p in ("rdkit", "scikit-learn", "catboost", "numpy", "scipy", "pandas")}
    report = dict(seed=SEED, python=platform.python_version(), versions=environment, sha256=CHECKSUMS,
                  audit=reports, panels=counts, scores=scores)
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
