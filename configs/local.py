"""Runtime isolation for the portable Windows project."""
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
for name, folder in {
    "TEMP":"temp", "TMP":"temp", "TMPDIR":"temp", "PIP_CACHE_DIR":"pip",
    "XDG_CACHE_HOME":"xdg", "HF_HOME":"huggingface","TORCH_HOME":"torch",
    "npm_config_cache":"npm","MPLCONFIGDIR":"mpl","NUMBA_CACHE_DIR":"numba",
}.items():
    path = CACHE / folder
    path.mkdir(parents=True,exist_ok=True)
    os.environ[name]=str(path)
tempfile.tempdir = str(CACHE/"temp")
os.environ.update(OPENCV_OPENCL_CACHE_ENABLE="0", OPENCV_OPENCL_RUNTIME="disabled",
                  PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                  OPENCV_FFMPEG_THREADS="2")
DATA=ROOT/"data"
PROJECTS=DATA/"projects"
OUT=DATA/"output"
SAMPLES=DATA/"samples"
for folder in [PROJECTS,OUT,SAMPLES,ROOT/"logs"]:
    folder.mkdir(parents=True,exist_ok=True)
PORT=8765
