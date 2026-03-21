"""Evaluate both models on test set; save metrics, confusion matrices, and training curves."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from src.evaluate import run_evaluate

if __name__ == "__main__":
    run_evaluate()
