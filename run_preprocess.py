"""Run preprocessing: discover videos under data/raw/real and data/raw/fake, extract frames, split."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from src.preprocess import run_preprocess

if __name__ == "__main__":
    run_preprocess()
