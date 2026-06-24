import subprocess
import shutil

MODELS = [
    "model_a",
    "model_b",
]

TASKS = [
    "hellaswag",
    "mmlu",
]

USE_TMUX = shutil.which("tmux") is not None  # auto-detect, or force True/False

if USE_TMUX:
    # Build the CLI command and run it in a detached tmux session.
    # The notebook can be closed freely — reattach with: tmux attach -t evals
    cmd = (
        f"unlearning-eval "
        f"--model {','.join(MODELS)} "
        f"--tasks {','.join(TASKS)}"
    )
    subprocess.run([
        "tmux", "new-session", "-d", "-s", "evals",
        "bash", "-c", f"{cmd}; echo 'Done. Press enter to close.'; read"
    ])
    print("Running in tmux session 'evals'.")
    print("  Attach : tmux attach -t evals")
    print("  Kill   : tmux kill-session -t evals")
else:
    # No tmux — run directly in the notebook process
    from unlearning.evaluation.eval import run_evals
    run_evals(MODELS, TASKS)
