from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(OUT, exist_ok=True)


def savefig(name: str):
    path = os.path.join(OUT, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_pipeline():
    fig, ax = plt.subplots(figsize=(8.8, 3.2))
    ax.axis("off")
    boxes = [
        (0.03, 0.35, "Plaintext pairs\nP, P xor Δ"),
        (0.25, 0.35, "Reduced-round\nTinySPN-32"),
        (0.47, 0.35, "Ciphertext features\nC1, C2, C1 xor C2"),
        (0.70, 0.35, "ML/DL classifier\nLR, RF, MLP, CNN"),
        (0.90, 0.35, "Audit metrics\nAUC, accuracy, calibration")
    ]
    for x, y, text in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.17, 0.32, fill=False, linewidth=1.4))
        ax.text(x + 0.085, y + 0.16, text, ha="center", va="center", fontsize=9)
    for x in [0.20, 0.42, 0.65, 0.87]:
        ax.annotate("", xy=(x + 0.03, 0.51), xytext=(x, 0.51), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text(0.5, 0.11, "Safety boundary: reduced-round / educational cipher; no deployed-system key recovery", ha="center", fontsize=9)
    savefig("figure1_pipeline.png")


def plot_round_function():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.axis("off")
    ax.text(0.06, 0.86, "32-bit state", ha="left", va="center", fontsize=10)
    xs = [0.08, 0.30, 0.52, 0.74]
    labels = ["AddRoundKey", "8 parallel\n4-bit S-boxes", "Bit permutation\nP(i)=5i mod 31", "Final whitening"]
    for x, label in zip(xs, labels):
        ax.add_patch(plt.Rectangle((x, 0.40), 0.15, 0.28, fill=False, linewidth=1.4))
        ax.text(x+0.075, 0.54, label, ha="center", va="center", fontsize=9)
    for x in [0.23, 0.45, 0.67]:
        ax.annotate("", xy=(x+0.05, 0.54), xytext=(x, 0.54), arrowprops=dict(arrowstyle="->", lw=1.2))
    for i in range(8):
        ax.add_patch(plt.Rectangle((0.31 + 0.015*i, 0.21), 0.012, 0.10, fill=False, linewidth=0.8))
    ax.text(0.5, 0.10, "TinySPN-32 is deliberately non-deployable and used only to study distinguishability decay with rounds.", ha="center", fontsize=9)
    savefig("figure2_tinyspn_round.png")


def plot_metrics():
    df = pd.read_csv(os.path.join(DATA, "metrics.csv"))
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    for model, g in df.groupby("model"):
        g = g.sort_values("rounds")
        ax.plot(g["rounds"], g["accuracy"], marker="o", label=model)
    ax.axhline(0.5, linestyle="--", linewidth=1)
    ax.set_xlabel("Number of rounds")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.45, 1.03)
    ax.legend(fontsize=8)
    savefig("figure3_accuracy_by_round.png")

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    for model, g in df.groupby("model"):
        g = g.sort_values("rounds")
        ax.plot(g["rounds"], g["roc_auc"], marker="o", label=model)
    ax.axhline(0.5, linestyle="--", linewidth=1)
    ax.set_xlabel("Number of rounds")
    ax.set_ylabel("ROC AUC")
    ax.set_ylim(0.45, 1.03)
    ax.legend(fontsize=8)
    savefig("figure4_auc_by_round.png")


def plot_confusion_and_roc():
    pred = pd.read_csv(os.path.join(DATA, "round4_bitcnn_predictions.csv"))
    y = pred["y_true"].values
    p = pred["bit_cnn_probability"].values
    cm = confusion_matrix(y, p >= 0.5, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.3, 3.8))
    im = ax.imshow(cm)
    ax.set_xticks([0, 1], ["Random", "Cipher"])
    ax.set_yticks([0, 1], ["Random", "Cipher"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, str(val), ha="center", va="center", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig("figure5_confusion_round4_bitcnn.png")

    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.plot(fpr, tpr, label=f"Bit-CNN AUC={auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=8)
    savefig("figure6_roc_round4_bitcnn.png")


def plot_feature_importance_proxy():
    df = pd.read_csv(os.path.join(DATA, "metrics.csv"))
    # A schematic information-decay plot derived from AUC of Bit-CNN.
    g = df[df["model"] == "Bit-CNN"].sort_values("rounds")
    advantage = np.maximum(0, g["roc_auc"].values - 0.5)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(g["rounds"].astype(str), advantage)
    ax.set_xlabel("Number of rounds")
    ax.set_ylabel("Distinguishing advantage, AUC - 0.5")
    ax.set_title("Empirical distinguishability decays toward the random baseline")
    savefig("figure7_advantage_decay.png")


if __name__ == "__main__":
    plot_pipeline()
    plot_round_function()
    plot_metrics()
    plot_confusion_and_roc()
    plot_feature_importance_proxy()
