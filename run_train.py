"""Train CNN-only then CNN-LSTM (or pass --model cnn_only / cnn_lstm)."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from src.train import run_train
from src.config import CKPT_DIR

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="both", choices=["cnn_only", "cnn_lstm", "both"])
    p.add_argument("--resume", action="store_true", help="Resume from last checkpoint (e.g. after PC shutdown)")
    args = p.parse_args()
    os.makedirs(CKPT_DIR, exist_ok=True)
    if args.model in ("cnn_only", "both"):
        print("Training CNN-only...")
        run_train(model_name="cnn_only", resume=args.resume)
    if args.model in ("cnn_lstm", "both"):
        print("Training CNN-LSTM...")
        run_train(model_name="cnn_lstm", resume=args.resume)
