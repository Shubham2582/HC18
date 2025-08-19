# run_all.py
import os
import argparse
import subprocess
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from configs.config import *

def main(args):
    """
    Run the entire pipeline:
    1. Build C++ modules
    2. Prepare data
    3. Train progressively (Phase 1 -> 2 -> 3)
    4. Generate predictions
    """
    # Build C++ modules
    print("Building C++ modules...")
    ret = subprocess.call(["python", "build.py"])
    if ret != 0:
        print("Failed to build C++ modules")
        return
    
    # Prepare data
    print("Preparing data...")
    ret = subprocess.call(["python", "prepare_data.py"])
    if ret != 0:
        print("Failed to prepare data")
        return
    
    # Train Phase 1
    print("Training Phase 1...")
    ret = subprocess.call(["python", "train.py", "--phase", "1"])
    if ret != 0:
        print("Failed to train Phase 1")
        return
    
    # Train Phase 2
    print("Training Phase 2...")
    phase1_checkpoint = os.path.join(CHECKPOINT_DIR, "best_model_phase1.pth")
    ret = subprocess.call(["python", "train.py", "--phase", "2", "--resume", phase1_checkpoint])
    if ret != 0:
        print("Failed to train Phase 2")
        return
    
    # Train Phase 3
    print("Training Phase 3...")
    phase2_checkpoint = os.path.join(CHECKPOINT_DIR, "best_model_phase2.pth")
    ret = subprocess.call(["python", "train.py", "--phase", "3", "--resume", phase2_checkpoint])
    if ret != 0:
        print("Failed to train Phase 3")
        return
    
    # Generate predictions
    print("Generating predictions...")
    phase3_checkpoint = os.path.join(CHECKPOINT_DIR, "best_model_phase3.pth")
    ret = subprocess.call(["python", "predict.py", "--checkpoint", phase3_checkpoint])
    if ret != 0:
        print("Failed to generate predictions")
        return
    
    print("Pipeline completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the entire HC18 challenge pipeline")
    args = parser.parse_args()
    main(args)