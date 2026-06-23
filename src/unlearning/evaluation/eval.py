import subprocess
import json
from pathlib import Path
from datetime import datetime
from unlearning import LOG_DIR
from unlearning import resolve_model

def run_eval(model_name_or_path, tasks):

    if isinstance(tasks,str):
        tasks = tasks.split(",")

    model_name, model_path = resolve_model(model_name_or_path)

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M"
    )

    run_name = (
        "eval_" 
        + "_".join(tasks)
        + "_"
        + timestamp
    )

    run_dir = (
        LOG_DIR
        / model_name
        / run_name
    )

    run_dir.mkdir(parents=True, exist_ok=True)

    output_dir = run_dir / "results"

    command = [
        "lm_eval",
        "--model", "hf",
        "--model_args",
        f"pretrained={model_path},parallelize=True",
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        "auto",
        "--output_path",
        str(output_dir),
        "--seed",
        "42"
    ]

    with open(run_dir / "command.txt", "w") as f:
        f.write(" ".join(command))

    with open(run_dir / "eval.log", "w") as log:
        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )

    with open(run_dir / "metadata.json", "w") as f:
        json.dump(
            {
                "model": model_path,
                "tasks": tasks,
                "timestamp": timestamp,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        help="Path to the model."
    )

    parser.add_argument(
        "--tasks",
        required=True,
        help="Comma-separated list of lm-eval tasks."
    )

    args = parser.parse_args()

    run_eval(
        model_path=args.model,
        tasks=args.tasks.split(","),
    )
