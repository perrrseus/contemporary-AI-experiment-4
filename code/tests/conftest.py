"""Small CPU tests; no dataset/model downloads and no formal training."""
import os
import sys
from pathlib import Path
# Also works in the required submission archive, which has no root pytest.ini.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
import torch
torch.set_num_threads(1)

