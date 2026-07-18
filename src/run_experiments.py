"""Run reproducible ML/DL experiments for neural differential distinguishers.

The default configuration is intentionally modest so it runs on a laptop CPU.
For a paper submission, increase --samples, --epochs, and --repeats.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import torch
# Keep CPU execution predictable in notebook/container environments.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tinyspn import generate_pairs


@dataclass
class Metrics:
    model: str
    rounds: int
    accuracy: float
    roc_auc: float
    log_loss: float
    tn: int
    fp: int
    fn: int
    tp: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


class MLP(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 192), nn.ReLU(), nn.BatchNorm1d(192), nn.Dropout(0.10),
            nn.Linear(192, 96), nn.ReLU(), nn.BatchNorm1d(96), nn.Dropout(0.10),
            nn.Linear(96, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


class BitCNN(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, 48, kernel_size=5, padding=2), nn.ReLU(), nn.BatchNorm1d(48),
            nn.AdaptiveAvgPool1d(24)
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(48 * 24, 96), nn.ReLU(), nn.Dropout(0.10), nn.Linear(96, 1))

    def forward(self, x):
        x = x.unsqueeze(1)
        return self.head(self.conv(x)).squeeze(1)


def train_torch_model(model: nn.Module, Xtr, ytr, Xte, epochs: int, batch_size: int, lr: float, seed: int) -> np.ndarray:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    ds = TensorDataset(torch.from_numpy(Xtr.astype(np.float32)), torch.from_numpy(ytr.astype(np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(Xte), batch_size):
            xb = torch.from_numpy(Xte[start:start+batch_size].astype(np.float32)).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs)


def evaluate(model_name: str, rounds: int, y_true, prob) -> Metrics:
    y_pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return Metrics(
        model=model_name,
        rounds=rounds,
        accuracy=float(accuracy_score(y_true, y_pred)),
        roc_auc=float(roc_auc_score(y_true, prob)),
        log_loss=float(log_loss(y_true, np.clip(prob, 1e-6, 1 - 1e-6))),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="../data")
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--delta", type=lambda x: int(x, 0), default=0x0000000F)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260706)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    all_metrics = []
    predictions = []

    for r in args.rounds:
        print(f"Running round {r}...", flush=True)
        X, y, c1, c2 = generate_pairs(args.samples, r, args.delta, seed=args.seed + r)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=args.seed, stratify=y)

        # A lightweight classical baseline.
        scaler = StandardScaler(with_mean=False)
        Xtr_scaled = scaler.fit_transform(Xtr)
        Xte_scaled = scaler.transform(Xte)
        lr = LogisticRegression(max_iter=250, solver="lbfgs", C=1.0)
        lr.fit(Xtr_scaled, ytr)
        prob = lr.predict_proba(Xte_scaled)[:, 1]
        all_metrics.append(asdict(evaluate("Logistic regression", r, yte, prob)))
        print(f"  logistic done", flush=True)

        # A non-linear ML baseline.
        rf = RandomForestClassifier(n_estimators=70, max_depth=10, min_samples_leaf=2, random_state=args.seed, n_jobs=-1)
        rf.fit(Xtr, ytr)
        prob = rf.predict_proba(Xte)[:, 1]
        all_metrics.append(asdict(evaluate("Random forest", r, yte, prob)))
        print(f"  random forest done", flush=True)

        # Deep models.
        prob = train_torch_model(MLP(X.shape[1]), Xtr, ytr, Xte, args.epochs, args.batch_size, 1e-3, args.seed + r)
        all_metrics.append(asdict(evaluate("MLP", r, yte, prob)))
        print(f"  mlp done", flush=True)

        prob_cnn = train_torch_model(BitCNN(X.shape[1]), Xtr, ytr, Xte, args.epochs, args.batch_size, 1e-3, args.seed + 100 + r)
        all_metrics.append(asdict(evaluate("Bit-CNN", r, yte, prob_cnn)))
        print(f"  bit-cnn done", flush=True)

        # Save predictions for one representative round.
        if r == 4:
            predictions.append(pd.DataFrame({"rounds": r, "y_true": yte, "bit_cnn_probability": prob_cnn}))

        # Save a compact sample dataset for reproducibility demonstration.
        if r == 4:
            np.savez_compressed(os.path.join(args.out, "sample_tinyspn_round4.npz"),
                                X=X[:5000], y=y[:5000], c1=c1[:5000], c2=c2[:5000],
                                rounds=np.array([r]), delta=np.array([args.delta], dtype=np.uint32))

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(os.path.join(args.out, "round4_bitcnn_predictions.csv"), index=False)
    with open(os.path.join(args.out, "experiment_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
