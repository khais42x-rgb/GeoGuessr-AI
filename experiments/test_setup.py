import torch
import numpy as np
import PIL
import pandas as pd

print("--- 🛠️ AI ENVIRONMENT CHECK 🛠️ ---")
print(f"PyTorch version: {torch.__version__}")
print(f"Numpy version:   {np.__version__}")
print(f"Pandas version:  {pd.__version__}")
print(f"Pillow version:  {PIL.__version__}")

if torch.cuda.is_available():
    print("🚀 Hardware: NVIDIA GPU (FAST MODE)")
else:
    print("🐌 Hardware: CPU (NORMAL MODE)")

print("---------------------------------")
print("✅ YOUR AI ENGINE IS READY TO RUN!")