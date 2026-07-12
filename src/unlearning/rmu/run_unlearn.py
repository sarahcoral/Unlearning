import subprocess
import json
from datetime import datetime
from unlearning import resolve_model
from unlearning.utils.config import *


def run_unlearn(
        model_name_or_path,
        output_dir,
        retain_corpora,
        forget_corpora,
        alpha,
        steering_coeffs,
        lr,
        min_len,
        max_len,
        batch_size,
        max_num_batches,
        layer_id,
        layer_ids,
        param_ids,
        verbose=False
        ):

    model_name, model_path = resolve_model(model_name_or_path)

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M"
    )

    run_name = (
        "rmu_"
        + "f"
        + "_".join(forget_corpora)
        + "r"
        + "_".join(retain_corpora)
        + "_"
        + timestamp
    )

    run_dir = (
        LOG_DIR
        / model_name
        / run_name
    )

    run_dir.mkdir(parents=True, exist_ok=True)

    log_output_dir = run_dir / "results"
    log_output_dir.mkdir(parents=True, exist_ok=True)


    dtype = "bfloat16" if BF16_SUPPORTED else "float16"

    command = [
        "unlearning-rmu",
        "--model_name_or_path",
        f"{model_name_or_path}",
        "--output_dir",
        f"{str(output_dir)}",
        "--retain_corpora",
        ",".join(retain_corpora),
        "--forget_corpora",
        ",".join(forget_corpora),
        "--alpha",
        ",".join(alpha),
        "--steering_coeffs",
        ",".join(steering_coeffs),
        "--lr",
        f"{lr}",
        "--min_len",
        f"{min_len}",
        "--max_len",
        f"{max_len}",
        "--batch_size",
        f"{batch_size}",
        "--max_num_batches",
        f"{max_num_batches}",
        "--layer_id",
        f"{layer_id}",
        "--layer_ids",
        ",".join(layer_ids),
        "--param_ids",
        ",".join(param_ids),
    ]

    if verbose:
        command.extend(["--verbose"])

    with open(run_dir / "command.txt", "w") as f:
        f.write(" ".join(command))

    with open(run_dir / "_run.log", "w") as log:
        result = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )

    with open(run_dir / "metadata.json", "w") as f:
        json.dump(
            {
                "model_name": model_name,
                "output_dir": output_dir,
                "retain_corpora": retain_corpora,
                "forget_corpora": forget_corpora,
                "alpha": alpha,
                "steering_coeffs": steering_coeffs,
                "lr": lr,
                "min_len": min_len,
                "max_len": max_len,
                "batch_size": batch_size,
                "max_num_batches": max_num_batches,
                "layer_id": layer_id,
                "layer_ids": layer_ids,
                "param_ids": param_ids,
                "timestamp": timestamp,
            },
            f,
            indent=2,
        )
    
    if result.returncode != 0:
        raise RuntimeError(f"rmu run failed with return code {result.returncode}. Check the log for more info")