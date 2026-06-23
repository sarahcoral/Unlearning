from pathlib import Path
from unlearning.utils.config import MODEL_DIR


def resolve_model(model_path: str):
    p = Path(model_path).resolve()

    # Check if it's valid path or name
    if not p.exists():
        p = MODEL_DIR / model_path
        if not p.exists():
            raise ValueError(
                    f"{model_path} is not a valid model folder nor an existing model in the {MODEL_DIR.name} folder"
                )

    # HF snapshot directory:
    # model/snapshots/hash
    if p.parent.name == "snapshots":
        model_dir = p
        model_name = p.parent.parent.name

    # Model directory containing snapshots/
    elif (p / "snapshots").exists():
        snapshots = list((p / "snapshots").iterdir())
        if len(snapshots) != 1:
            raise ValueError(
                f"Expected exactly one snapshot in {p/'snapshots'}"
            )

        model_dir = snapshots[0]
        model_name = p.name

    # Normal directory containing config.json
    else:
        model_dir = p
        model_name = p.name
    

    # Clean HF cache names
    if model_name.startswith("models--"):
        model_name = model_name.replace("models--", "")
        model_name = model_name.split("--")[-1]

    return model_name, str(model_dir)