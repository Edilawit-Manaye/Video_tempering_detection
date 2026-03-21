"""
Evaluate best CNN-only and CNN-LSTM on test set; compute metrics, confusion matrix, plots.
"""
import os
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from .config import CKPT_DIR, FIGURES_DIR, BATCH_SIZE, NUM_CLASSES
from .dataset import get_dataloaders
from .models import CNNOnly, CNNLSTM


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    preds, labels = [], []
    for frames, lbls in loader:
        frames = frames.to(device)
        out = model(frames)
        preds.append(out.argmax(dim=1).cpu().numpy())
        labels.append(lbls.numpy())
    return np.concatenate(preds), np.concatenate(labels)


def metrics_and_cm(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}, cm


def print_test_breakdown(y_true, y_pred, model_name):
    """Counts and % authentic (0) vs tampered (1) for true labels and model predictions."""
    n = len(y_true)
    if n == 0:
        return
    true_auth = int(np.sum(y_true == 0))
    true_tamp = int(np.sum(y_true == 1))
    pred_auth = int(np.sum(y_pred == 0))
    pred_tamp = int(np.sum(y_pred == 1))
    print(f"\n  --- Test set breakdown ({model_name}) ---")
    print(f"  Total test videos: {n}")
    print(
        f"  True labels  — Authentic (original): {true_auth} ({100.0 * true_auth / n:.1f}%), "
        f"Tampered: {true_tamp} ({100.0 * true_tamp / n:.1f}%)"
    )
    print(
        f"  Predicted    — Authentic (original): {pred_auth} ({100.0 * pred_auth / n:.1f}%), "
        f"Tampered: {pred_tamp} ({100.0 * pred_tamp / n:.1f}%)"
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn = int(cm[0, 0])
    tp_tamp = int(cm[1, 1])
    print(
        f"  Correct authentic (of {true_auth} true): {tn} "
        f"({100.0 * tn / max(true_auth, 1):.1f}%)"
    )
    print(
        f"  Correct tampered (of {true_tamp} true): {tp_tamp} "
        f"({100.0 * tp_tamp / max(true_tamp, 1):.1f}%)"
    )


def plot_confusion_matrix(cm, title, path):
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Authentic", "Tampered"])
    plt.yticks(tick_marks, ["Authentic", "Tampered"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_training_curves():
    """Plot train/val loss and accuracy from saved checkpoints."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    for name, ckpt_name in [("CNN-only", "best_cnn_only.pt"), ("CNN-LSTM", "best_cnn_lstm.pt")]:
        path = os.path.join(CKPT_DIR, ckpt_name)
        if not os.path.isfile(path):
            continue
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        hist = ckpt.get("history", {})
        if not hist:
            continue
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        epochs = range(1, len(hist["train_loss"]) + 1)
        ax1.plot(epochs, hist["train_loss"], label="Train")
        ax1.plot(epochs, hist["val_loss"], label="Val")
        ax1.set_title(f"{name} - Loss")
        ax1.legend()
        ax1.set_xlabel("Epoch")
        ax2.plot(epochs, hist["train_acc"], label="Train")
        ax2.plot(epochs, hist["val_acc"], label="Val")
        ax2.set_title(f"{name} - Accuracy")
        ax2.legend()
        ax2.set_xlabel("Epoch")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, f"curves_{name.replace('-', '_')}.png"), dpi=150)
        plt.close()
        print(f"Saved curves for {name}")


def run_evaluate():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plot_training_curves()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders(batch_size=BATCH_SIZE)

    results = {}
    for name, model_class, ckpt_name in [
        ("CNN-only", CNNOnly, "best_cnn_only.pt"),
        ("CNN-LSTM", CNNLSTM, "best_cnn_lstm.pt"),
    ]:
        ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
        if not os.path.isfile(ckpt_path):
            print(f"Skipping {name}: no checkpoint at {ckpt_path}")
            continue
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location=device)
        model = model_class(num_classes=NUM_CLASSES, dropout=0.0)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        y_pred, y_true = predict_all(model, test_loader, device)
        m, cm = metrics_and_cm(y_true, y_pred)
        results[name] = m
        print_test_breakdown(y_true, y_pred, name)
        plot_confusion_matrix(cm, f"Confusion Matrix - {name}", os.path.join(FIGURES_DIR, f"cm_{name.replace('-', '_')}.png"))
        print(f"\n{name} (binary metrics; 'precision/recall/F1' = class Tampered / fake):")
        print(f"  Accuracy:  {m['accuracy']:.4f}")
        print(f"  Precision: {m['precision']:.4f}")
        print(f"  Recall:    {m['recall']:.4f}")
        print(f"  F1:        {m['f1']:.4f}")

    # Comparison table
    if results:
        print("\n--- Comparison ---")
        for name, m in results.items():
            print(f"{name}: Acc={m['accuracy']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}")
    return results


if __name__ == "__main__":
    run_evaluate()
