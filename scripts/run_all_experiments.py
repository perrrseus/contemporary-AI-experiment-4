"""Run the frozen ten-experiment matrix sequentially, with verified resume."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
# The documented plain-python command must not accidentally use system CPU torch.
if __name__ == '__main__':
    gpu_python = ROOT / '.venv-gpu' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if gpu_python.exists() and Path(sys.executable).resolve() != gpu_python.resolve():
        os.execv(str(gpu_python), [str(gpu_python), str(Path(__file__).resolve()), *sys.argv[1:]])
sys.path.insert(0, str(ROOT / 'code'))
from experiment_suite import main

if __name__ == '__main__':
    main()
