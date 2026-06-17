import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

with open(PROJECT_ROOT / "configs" / "paths.yaml") as f:
    PATH_CONFIG = yaml.safe_load(f)

DATA_DIR = Path(PATH_CONFIG["data_dir"])
MODEL_DIR = Path(PATH_CONFIG["model_dir"])
LOG_DIR = Path(PATH_CONFIG["log_dir"])