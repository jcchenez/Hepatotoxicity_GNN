#!/usr/bin/env python3
"""
train.py — Hepatotoxicity (DILI) prediction with a 2D GNN (PyTorch Geometric)

Features:
- SMILES -> RDKit -> PyG graphs
- Murcko scaffold split (preferred for realistic generalization)
- Class imbalance handling via pos_weight
- Multi-seed ensemble training (different random initializations)
- Saves:
  - best model per seed: results/models/seed{seed}/best.pt
  - per-seed metrics + overall ensemble metrics: results/metrics.csv
  - validation predictions for plotting ROC/PR: results/preds_val.csv

Input CSV format (minimum):
- smiles : SMILES string
- label  : 0/1 (0 = non-toxic, 1 = toxic)

Example:
python src/train.py \
  --data data/hepatotox.csv \
  --split scaffold \
  --seeds 0 1 2 3 4 \
  --epochs 80 \
  --batch_size 128 \
  --lr 1e-3 \
  --outdir results
"""

import argparse
import os
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool


# ----------------------------
# Reproducibility
# ----------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic can slow down; okay for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------
# RDKit -> Graph
# ----------------------------
HYBRIDIZATION_TO_IDX = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
    Chem.rdchem.HybridizationType.SP3D: 3,
    Chem.rdchem.HybridizationType.SP3D2: 4,
}
BOND_TYPE_TO_IDX = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}


def atom_features(atom: Chem.rdchem.Atom) -> List[float]:
    """Lightweight but informative atom features for 2D ADMET tasks."""
    z = atom.GetAtomicNum()
    degree = atom.GetTotalDegree()
    formal_charge = atom.GetFormalCharge()
    is_aromatic = 1.0 if atom.GetIsAromatic() else 0.0
    num_h = atom.GetTotalNumHs(includeNeighbors=True)

    hyb_onehot = [0.0] * len(HYBRIDIZATION_TO_IDX)
    hyb = atom.GetHybridization()
    if hyb in HYBRIDIZATION_TO_IDX:
        hyb_onehot[HYBRIDIZATION_TO_IDX[hyb]] = 1.0

    in_ring = 1.0 if atom.IsInRing() else 0.0

    # scale some numeric features a bit to keep magnitudes reasonable
    return [
        float(z) / 100.0,
        float(degree) / 10.0,
        float(formal_charge) / 5.0,
        float(num_h) / 8.0,
        is_aromatic,
        in_ring,
        *hyb_onehot,
    ]


def bond_features(bond: Chem.rdchem.Bond) -> List[float]:
    bt_onehot = [0.0] * len(BOND_TYPE_TO_IDX)
    bt = bond.GetBondType()
    if bt in BOND_TYPE_TO_IDX:
        bt_onehot[BOND_TYPE_TO_IDX[bt]] = 1.0

    is_conj = 1.0 if bond.GetIsConjugated() else 0.0
    in_ring = 1.0 if bond.IsInRing() else 0.0

    return [*bt_onehot, is_conj, in_ring]


def smiles_to_data(smiles: str, y: int) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # Node features
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    # Edges
    edge_index = []
    edge_attr = []
    for b in mol.GetBonds():
        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()
        bf = bond_features(b)

        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append(bf)
        edge_attr.append(bf)

    if len(edge_index) == 0:
        # single-atom molecules: create empty edge tensors
        edge_index_t = torch.empty((2, 0), dtype=torch.long)
        edge_attr_t = torch.empty((0, len(BOND_TYPE_TO_IDX) + 2), dtype=torch.float)
    else:
        edge_index_t = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr_t = torch.tensor(edge_attr, dtype=torch.float)

    data = Data(
        x=x,
        edge_index=edge_index_t,
        edge_attr=edge_attr_t,
        y=torch.tensor([int(y)], dtype=torch.float),
        smiles=smiles,
    )
    return data


# ----------------------------
# Scaffold split
# ----------------------------
def murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaf, isomericSmiles=False) if scaf is not None else ""


def scaffold_split(
    df: pd.DataFrame,
    frac_train: float = 0.8,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Group by Murcko scaffold and assign whole scaffold groups to train/val."""
    rng = np.random.RandomState(seed)

    scaffolds: Dict[str, List[int]] = {}
    for idx, smi in enumerate(df["smiles"].tolist()):
        scaf = murcko_scaffold(smi)
        scaffolds.setdefault(scaf, []).append(idx)

    # Sort scaffold groups by descending size, then shuffle deterministically
    scaffold_groups = list(scaffolds.values())
    scaffold_groups.sort(key=lambda g: len(g), reverse=True)

    # To avoid always taking the same top scaffolds first, shuffle within same sizes
    # (still deterministic with seed)
    sizes = [len(g) for g in scaffold_groups]
    unique_sizes = sorted(set(sizes), reverse=True)
    new_groups = []
    for s in unique_sizes:
        bucket = [g for g in scaffold_groups if len(g) == s]
        rng.shuffle(bucket)
        new_groups.extend(bucket)
    scaffold_groups = new_groups

    n_total = len(df)
    n_train_target = int(frac_train * n_total)

    train_idx = []
    val_idx = []
    for g in scaffold_groups:
        if len(train_idx) + len(g) <= n_train_target:
            train_idx.extend(g)
        else:
            val_idx.extend(g)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    return train_df, val_df


def random_split(
    df: pd.DataFrame,
    frac_train: float = 0.8,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.RandomState(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    n_train = int(frac_train * len(df))
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


# ----------------------------
# Model: GIN (works well for molecular graphs)
# ----------------------------
class GINNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, num_layers: int = 4, dropout: float = 0.2):
        super().__init__()
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for layer in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(in_dim if layer == 0 else hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        batch = data.batch

        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = torch.relu(x)
            x = torch.dropout(x, p=self.dropout, train=self.training)

        g = global_add_pool(x, batch)  # [num_graphs, hidden_dim]
        logits = self.head(g).view(-1)  # [num_graphs]
        return logits


# ----------------------------
# Train / Eval
# ----------------------------
@torch.no_grad()
def eval_auc(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    ys = []
    ps = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        prob = torch.sigmoid(logits).detach().cpu().numpy()
        y = batch.y.view(-1).detach().cpu().numpy()
        ps.append(prob)
        ys.append(y)
    y_true = np.concatenate(ys).astype(int)
    y_score = np.concatenate(ps)
    # Handle edge case: only one class in y_true
    if len(np.unique(y_true)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y_true, y_score))
    return auc, y_true, y_score


def compute_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    """pos_weight = (#negative / #positive) for BCEWithLogitsLoss."""
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    if pos == 0:
        # avoid division by zero; effectively ignore positive class (but dataset is broken)
        return torch.tensor([1.0], dtype=torch.float)
    return torch.tensor([neg / max(pos, 1)], dtype=torch.float)


def train_one_seed(
    seed: int,
    train_data: List[Data],
    val_data: List[Data],
    args,
    device: torch.device,
) -> Dict:
    seed_everything(seed)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    in_dim = train_data[0].x.shape[1]
    model = GINNet(in_dim=in_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout).to(device)

    # pos_weight for imbalance
    y_train = np.array([int(d.y.item()) for d in train_data], dtype=int)
    pos_weight = compute_pos_weight(y_train).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auc = -1.0
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        if (epoch % args.eval_every) == 0 or epoch == args.epochs - 1:
            val_auc, _, _ = eval_auc(model, val_loader, device)
            mean_loss = float(np.mean(losses)) if losses else float("nan")
            print(f"[seed {seed}] epoch {epoch:03d} | train loss {mean_loss:.4f} | val auc {val_auc:.3f}")

            if not np.isnan(val_auc) and val_auc > best_auc:
                best_auc = val_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Save best model
    seed_dir = os.path.join(args.outdir, "models", f"seed{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    best_path = os.path.join(seed_dir, "best.pt")

    if best_state is None:
        # fallback: save current state
        torch.save(model.state_dict(), best_path)
    else:
        torch.save(best_state, best_path)
        model.load_state_dict(best_state)

    # Final eval with best model
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    val_auc, y_true, y_score = eval_auc(model, val_loader, device)

    return {
        "seed": seed,
        "best_val_auc": val_auc,
        "pos_weight": float(pos_weight.item()),
        "model_path": best_path,
        "y_true": y_true,
        "y_score": y_score,
    }


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with columns: smiles,label")
    ap.add_argument("--smiles_col", default="smiles")
    ap.add_argument("--label_col", default="label")

    ap.add_argument("--split", choices=["scaffold", "random"], default="scaffold")
    ap.add_argument("--train_frac", type=float, default=0.8)
    ap.add_argument("--split_seed", type=int, default=0, help="Seed used ONLY for splitting")

    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="Ensemble seeds")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--eval_every", type=int, default=10)

    ap.add_argument("--outdir", default="results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Load data
    df = pd.read_csv(args.data)
    if args.smiles_col not in df.columns or args.label_col not in df.columns:
        raise ValueError(f"CSV must contain columns: {args.smiles_col}, {args.label_col}")

    df = df[[args.smiles_col, args.label_col]].rename(columns={args.smiles_col: "smiles", args.label_col: "label"})
    df = df.dropna().reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    # Basic cleaning: drop invalid SMILES
    valid_rows = []
    for i, smi in enumerate(df["smiles"].tolist()):
        if Chem.MolFromSmiles(smi) is not None:
            valid_rows.append(i)
    df = df.iloc[valid_rows].reset_index(drop=True)

    print(f"Loaded {len(df)} valid molecules from {args.data}")

    # Split
    if args.split == "scaffold":
        train_df, val_df = scaffold_split(df, frac_train=args.train_frac, seed=args.split_seed)
    else:
        train_df, val_df = random_split(df, frac_train=args.train_frac, seed=args.split_seed)

    print(f"Split: {args.split} | train={len(train_df)} | val={len(val_df)}")

    # Build graphs (once)
    def build_dataset(split_df: pd.DataFrame) -> List[Data]:
        out = []
        for smi, y in tqdm(zip(split_df["smiles"].tolist(), split_df["label"].tolist()),
                           total=len(split_df), desc="Featurizing"):
            try:
                out.append(smiles_to_data(smi, y))
            except Exception:
                # skip any weird case
                continue
        return out

    train_data = build_dataset(train_df)
    val_data = build_dataset(val_df)

    if len(train_data) < 10 or len(val_data) < 10:
        raise RuntimeError("Dataset too small after featurization. Check input CSV and SMILES validity.")

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Train per seed
    all_runs = []
    for s in args.seeds:
        run = train_one_seed(s, train_data, val_data, args, device)
        all_runs.append(run)

    # Aggregate metrics
    metrics_rows = []
    for r in all_runs:
        metrics_rows.append({
            "seed": r["seed"],
            "val_auc": r["best_val_auc"],
            "pos_weight": r["pos_weight"],
            "model_path": r["model_path"],
            "split": args.split,
            "train_size": len(train_data),
            "val_size": len(val_data),
        })

    metrics_df = pd.DataFrame(metrics_rows).sort_values("seed")
    metrics_path = os.path.join(args.outdir, "metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved metrics: {metrics_path}")

    # Ensemble on validation: mean/std across seeds
    # (All runs share the same y_true ordering because val_loader uses same val_data order.)
    y_true = all_runs[0]["y_true"]
    seed_scores = np.stack([r["y_score"] for r in all_runs], axis=0)  # [K, N]
    y_mean = seed_scores.mean(axis=0)
    y_std = seed_scores.std(axis=0)

    # Ensemble AUC
    if len(np.unique(y_true)) < 2:
        ens_auc = float("nan")
    else:
        ens_auc = float(roc_auc_score(y_true, y_mean))

    # Save ensemble summary row
    summary_row = pd.DataFrame([{
        "seed": "ensemble_mean",
        "val_auc": ens_auc,
        "pos_weight": "",
        "model_path": "",
        "split": args.split,
        "train_size": len(train_data),
        "val_size": len(val_data),
    }])
    metrics_df2 = pd.concat([metrics_df, summary_row], ignore_index=True)
    metrics_df2.to_csv(metrics_path, index=False)
    print(f"Updated metrics with ensemble row: {metrics_path}")

    # Save preds for plotting ROC/PR
    preds_df = pd.DataFrame({
        "y_true": y_true.astype(int),
        "y_score": y_mean.astype(float),
        "y_std": y_std.astype(float),
        "smiles": [d.smiles for d in val_data],
    })
    preds_path = os.path.join(args.outdir, "preds_val.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"Saved validation predictions: {preds_path}")
    print(f"Ensemble val AUC: {ens_auc:.3f}")

    print("Done.")


if __name__ == "__main__":
    main()
