import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

with open(PROJECT_ROOT / "configs" / "paths.yaml") as f:
    PATH_CONFIG = yaml.safe_load(f)

DATA_DIR = Path(PATH_CONFIG["data_dir"])
if not DATA_DIR.is_dir():
    DATA_DIR = PROJECT_ROOT / DATA_DIR
    if not DATA_DIR.is_dir():
        raise ValueError(
                    f"{DATA_DIR} is not a valid path nor an existing folder in the {PROJECT_ROOT.name} folder"
                )
    
MODEL_DIR = Path(PATH_CONFIG["model_dir"])
if not MODEL_DIR.is_dir():
    MODEL_DIR = PROJECT_ROOT / MODEL_DIR
    if not MODEL_DIR.is_dir():
        raise ValueError(
                    f"{MODEL_DIR} is not a valid path nor an existing folder in the {PROJECT_ROOT.name} folder"
                )
    
LOG_DIR = Path(PATH_CONFIG["log_dir"])
if not LOG_DIR.is_dir():
    LOG_DIR = PROJECT_ROOT / LOG_DIR
    if not LOG_DIR.is_dir():
        raise ValueError(
                    f"{LOG_DIR} is not a valid path nor an existing folder in the {PROJECT_ROOT.name} folder"
                )