"""
Train CNN-only or CNN-LSTM with early stopping; save best checkpoint and history.
"""
import os
import argparse
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .config import (
    CKPT_DIR,
    SEED,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    BACKBONE_LR_MULT,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    NUM_CLASSES,
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    SCHEDULER_MIN_LR,
)
from .dataset import get_dataloaders
from .models import CNNOnly, CNNLSTM


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_backbone_head_params(model):
    """Pretrained models use module name 'backbone'."""
    backbone_p, head_p = [], []
    for name, p in model.named_parameters():
        if name.startswith("backbone."):
            backbone_p.append(p)
        else:
            head_p.append(p)
    return backbone_p, head_p


def build_optimizer(model):
    b, h = split_backbone_head_params(model)
    return Adam(
        [
            {"params": b, "lr": LEARNING_RATE * BACKBONE_LR_MULT},
            {"params": h, "lr": LEARNING_RATE},
        ],
    )


def atomic_torch_save(obj, path):
    """Write to .tmp then replace, so a shutdown mid-save does not corrupt the checkpoint."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    if os.name == "nt":
        if os.path.isfile(path):
            os.remove(path)
        os.rename(tmp, path)
    else:
        os.replace(tmp, path)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for frames, labels in loader:
        frames = frames.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(frames)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total if total else 0.0


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for frames, labels in loader:
        frames = frames.to(device)
        labels = labels.to(device)
        logits = model(frames)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    acc = correct / total if total else 0.0
    return total_loss / len(loader), acc


def run_train(model_name="cnn_lstm", resume=False):
    set_seed(SEED)
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = get_dataloaders(batch_size=BATCH_SIZE)

    if model_name == "cnn_only":
        model = CNNOnly(num_classes=NUM_CLASSES, dropout=DROPOUT)
        ckpt_path = os.path.join(CKPT_DIR, "best_cnn_only.pt")
        last_ckpt_path = os.path.join(CKPT_DIR, "last_cnn_only.pt")
    else:
        model = CNNLSTM(num_classes=NUM_CLASSES, dropout=DROPOUT)
        ckpt_path = os.path.join(CKPT_DIR, "best_cnn_lstm.pt")
        last_ckpt_path = os.path.join(CKPT_DIR, "last_cnn_lstm.pt")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = build_optimizer(model)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=SCHEDULER_MIN_LR,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    start_epoch = 0

    def _load_ckpt(path):
        try:
            return torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=device)

    if resume and os.path.isfile(last_ckpt_path):
        try:
            ckpt = _load_ckpt(last_ckpt_path)
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = ckpt.get("epoch", 0) + 1
            history = ckpt.get("history", history)
            best_val_loss = ckpt.get("best_val_loss", best_val_loss)
            print(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")
        except (RuntimeError, OSError, EOFError) as e:
            print(f"WARNING: last checkpoint is corrupt (e.g. PC shut down during save): {e}")
            if os.path.isfile(last_ckpt_path):
                try:
                    os.remove(last_ckpt_path)
                    print(f"Removed corrupt file: {last_ckpt_path}")
                except OSError:
                    pass
            if os.path.isfile(ckpt_path):
                try:
                    ckpt = _load_ckpt(ckpt_path)
                    model.load_state_dict(ckpt["model_state_dict"])
                    vl = ckpt.get("history", {}).get("val_loss", [])
                    if vl:
                        best_val_loss = min(vl)
                    print(
                        "Warm-start: loaded weights from best checkpoint only; "
                        "optimizer reset, training from epoch 1 again."
                    )
                except (RuntimeError, OSError, EOFError) as e2:
                    print(f"Could not load best checkpoint either: {e2}")
            else:
                print("Starting CNN-LSTM training from scratch.")
    elif resume and not os.path.isfile(last_ckpt_path) and os.path.isfile(ckpt_path):
        try:
            ckpt = _load_ckpt(ckpt_path)
            model.load_state_dict(ckpt["model_state_dict"])
            vl = ckpt.get("history", {}).get("val_loss", [])
            if vl:
                best_val_loss = min(vl)
            print(
                "No last checkpoint; warm-start from best weights only "
                "(training from epoch 1, fresh optimizer)."
            )
        except (RuntimeError, OSError, EOFError) as e:
            print(f"Could not load best for warm-start: {e}")

    for epoch in range(start_epoch, EPOCHS):
        tl, ta = train_epoch(model, train_loader, criterion, optimizer, device)
        vl, va = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        scheduler.step(vl)
        lrs = [g["lr"] for g in optimizer.param_groups]
        print(
            f"Epoch {epoch+1}/{EPOCHS}  train_loss={tl:.4f} train_acc={ta:.4f}  "
            f"val_loss={vl:.4f} val_acc={va:.4f}  lr={lrs[0]:.2e}/{lrs[1]:.2e}"
        )

        if vl < best_val_loss:
            best_val_loss = vl
            patience_counter = 0
            atomic_torch_save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "val_acc": va, "history": history},
                ckpt_path,
            )
            print(f"  -> saved best to {ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

        # Save last checkpoint every epoch (for resume after shutdown)
        atomic_torch_save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "history": history,
            },
            last_ckpt_path,
        )

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="cnn_lstm", choices=["cnn_only", "cnn_lstm"])
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint after PC shutdown")
    args = parser.parse_args()
    run_train(model_name=args.model, resume=args.resume)
