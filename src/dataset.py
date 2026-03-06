import pandas as pd
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

from typing import List, Optional


# atom-types 10 common + "other"
ATOM_TYPES = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B"]
ATOM_TO_IDX = {a: i for i, a in enumerate(ATOM_TYPES)}
# dimensions
FEAT_DIM = 11


def atom_features(atom: Chem.Atom) -> List[float]:
    """
    atom feature vector:
    10 common atom types + 1 'other' channel
    """
    symbol = atom.GetSymbol()
    feat = [0.0] * FEAT_DIM
    idx = ATOM_TO_IDX.get(symbol, 10)
    feat[idx] = 1.0
    return feat


def smiles_to_graph(smiles: str, label: Optional[int] = None) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # Keep heavy-atom graph only
    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)

    edges = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edges.append([i, j])
        edges.append([j, i])

    if len(edges) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    data = Data(x=x, edge_index=edge_index)

    if label is not None:
        data.y = torch.tensor([float(label)], dtype=torch.float)

    data.smiles = smiles
    return data


def load_csv_as_graphs(
    csv_path: str,
    smiles_col: str = "smiles",
    label_col: str = "label",
):
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}

    if smiles_col.lower() not in cols:
        raise ValueError(f"CSV missing smiles column '{smiles_col}'")
    if label_col.lower() not in cols:
        raise ValueError(f"CSV missing label column '{label_col}'")

    smiles_col = cols[smiles_col.lower()]
    label_col = cols[label_col.lower()]

    dataset = []
    for smiles, label in zip(df[smiles_col].astype(str), df[label_col]):
        try:
            dataset.append(smiles_to_graph(smiles, int(label)))
        except Exception:
            continue

    return dataset


def morgan_fp(smiles: str, radius: int = 2, nbits: int = 2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)


def max_tanimoto(smiles: str, train_fps) -> float:
    fp = morgan_fp(smiles)
    if fp is None or not train_fps:
        return 0.0
    sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
    return float(max(sims)) if sims else 0.0
