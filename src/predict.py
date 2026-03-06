import argparse
import glob
import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from dataset import smiles_to_graph, morgan_fp, max_tanimoto
from model import CheckpointGIN


def find_checkpoints(model_dir: str):
    paths = glob.glob(os.path.join(model_dir, "**", "best.pt"), recursive=True)
    return sorted([p for p in paths if os.path.isfile(p)])


def build_train_fps(train_csv: str, smiles_col: str = "smiles"):
    df = pd.read_csv(train_csv)
    cols = {c.lower(): c for c in df.columns}

    if smiles_col.lower() not in cols:
        raise ValueError(f"Training CSV must contain '{smiles_col}' column.")

    smiles_col = cols[smiles_col.lower()]
    fps = []

    for smiles in df[smiles_col].dropna().astype(str):
        fp = morgan_fp(smiles)
        if fp is not None:
            fps.append(fp)

    return fps


@torch.no_grad()
def predict_ensemble(models, loader, device):
    all_probs = []

    for model in models:
        model.eval()
        probs = []

        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            p = torch.sigmoid(logits).detach().cpu().numpy()
            probs.append(p)

        all_probs.append(np.concatenate(probs))

    probs_mat = np.stack(all_probs, axis=0)
    return probs_mat.mean(axis=0), probs_mat.std(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--smiles", default=None)
    parser.add_argument("--input_csv", default=None)
    parser.add_argument("--smiles_col", default="smiles")
    parser.add_argument("--out_csv", default="predictions.csv")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ad_train", default=None)
    parser.add_argument("--ad_threshold", type=float, default=0.35)
    args = parser.parse_args()

    if (args.smiles is None) == (args.input_csv is None):
        raise ValueError("Provide exactly one of --smiles or --input_csv")

    ckpts = find_checkpoints(args.model_dir)
    if len(ckpts) == 0:
        raise FileNotFoundError(f"No checkpoints found under {args.model_dir}")

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Input SMILES
    if args.smiles is not None:
        smiles_list = [args.smiles.strip()]
    else:
        df = pd.read_csv(args.input_csv)
        cols = {c.lower(): c for c in df.columns}

        if args.smiles_col.lower() not in cols:
            raise ValueError(f"Input CSV must contain '{args.smiles_col}' column.")

        smiles_col = cols[args.smiles_col.lower()]
        smiles_list = df[smiles_col].dropna().astype(str).tolist()

    # Graphs
    data_list = []
    bad = []

    for smiles in smiles_list:
        try:
            data_list.append(smiles_to_graph(smiles, label=None))
        except Exception:
            bad.append(smiles)

    if len(data_list) == 0:
        raise RuntimeError("All SMILES failed to parse.")

    input_dim = data_list[0].x.shape[1]
    if input_dim != 11:
        raise RuntimeError(
            f"Feature dimension is {input_dim}, but checkpoint expects 11."
        )

    # Load ensemble
    models = []
    for ckpt in ckpts:
        model = CheckpointGIN(
            input_dim=input_dim,
            hidden_dim=128,
            num_layers=4,
            dropout=0.2
        ).to(device)

        state = torch.load(ckpt, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]

        model.load_state_dict(state, strict=True)
        models.append(model)

    loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False)
    mean, std = predict_ensemble(models, loader, device)

    # Applicability domain
    train_fps = None
    if args.ad_train:
        train_fps = build_train_fps(args.ad_train, smiles_col="smiles")
        max_sims = np.array([max_tanimoto(d.smiles, train_fps) for d in data_list], dtype=float)
        low_support = max_sims < float(args.ad_threshold)
    else:
        max_sims = None
        low_support = None

    if args.smiles is not None:
        print(f"SMILES: {data_list[0].smiles}")
        print(f"Ensemble size: {len(models)}")
        print(f"Predicted probability (mean): {float(mean[0]):.4f}")
        print(f"Uncertainty (std): {float(std[0]):.4f}")
        if train_fps is not None:
            print(f"Max Tanimoto to train: {float(max_sims[0]):.3f}")
            print(f"Applicability domain: {'OK' if not low_support[0] else 'LOW-SUPPORT'}")
        if bad:
            print(f"Warning: {len(bad)} SMILES failed to parse (ignored).")
        return

    out = pd.DataFrame({
        "smiles": [d.smiles for d in data_list],
        "pred_mean": mean,
        "pred_std": std,
    })

    if train_fps is not None:
        out["max_train_tanimoto"] = max_sims
        out["low_support"] = low_support.astype(int)

    out.to_csv(args.out_csv, index=False)
    print(f"Saved predictions to: {args.out_csv}")

    if bad:
        print(f"Warning: {len(bad)} SMILES failed to parse (ignored).")


if __name__ == "__main__":
    main()
