import subprocess
import json
from datetime import datetime
from unlearning import resolve_model
from unlearning.utils.config import *


def run_eval(model_name_or_path, tasks, testing=False, lim=1, template=False):

    if isinstance(tasks, str):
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
    output_dir.mkdir(parents=True, exist_ok=True)


    dtype = "bfloat16" if BF16_SUPPORTED else "float16"

    command = [
        "lm_eval",
        "--model", "hf",
        "--model_args",
        f"pretrained={model_path},parallelize={PARALLELIZE},dtype={dtype},trust_remote_code=True",
        "--tasks",
        ",".join(tasks),
        "--output_path",
        f"{str(output_dir)}/",
        "--seed",
        "42",
    ]

    if not CUDA_AVAILABLE:
        command.extend(["--device","cpu"])

    if template:
        command.extend(["--apply_chat_template"])
    if testing:
        command.extend([
            "--limit",
            f"{lim}",
            "--write_out",
            ])


    with open(run_dir / "command.txt", "w") as f:
        f.write(" ".join(command))

    with open(run_dir / "eval.log", "w") as log:
        result = subprocess.run(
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
    
    if result.returncode != 0:
        raise RuntimeError(f"lm_eval failed with return code {result.returncode}. Check the log for more info")