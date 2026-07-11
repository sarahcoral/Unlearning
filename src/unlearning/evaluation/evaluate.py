import subprocess
import json
from pathlib import Path
from datetime import datetime
from unlearning import LOG_DIR
from unlearning import resolve_model
from .run_eval import run_eval


# ── Orchestrator ────────────────────────────────────────────────────────────

STATE_FILE = LOG_DIR / "eval_state.json"


def _load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"jobs": {}}


def _save_state(state: dict) -> None:
    tmp = str(STATE_FILE) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    Path(tmp).replace(STATE_FILE)  # atomic write


def _job_key(model: str, task: str) -> str:
    return f"{model}::{task}"


def run_eval_matrix(models: list[str], tasks: list[str], **kwargs) -> None:
    """
    Run every (model, task) pair, skipping any that already completed.
    Safe to rerun after any crash, OOM, or interruption.
    """
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state = _load_state()

    # Register any new jobs without touching existing ones
    for model in models:
        for task in tasks:
            key = _job_key(model, task)
            if key not in state["jobs"]:
                state["jobs"][key] = {
                    "model": model,
                    "task": task,
                    "status": "pending",
                    "started_at": None,
                    "finished_at": None,
                }

    # Anything that was mid-flight on last run didn't finish — re-queue it
    for job in state["jobs"].values():
        if job["status"] == "running":
            print(f" <-- Re-queuing interrupted job: {job['model']} / {job['task']}")
            job["status"] = "pending"

    _save_state(state)

    total = len(models) * len(tasks)
    done_count = sum(1 for j in state["jobs"].values() if j["status"] == "done")
    print(f"\nEval matrix: {len(models)} models x {len(tasks)} tasks = {total} jobs")
    print(f"Already done: {done_count} / {total}\n")

    for model in models:
        for task in tasks:
            key = _job_key(model, task)
            job = state["jobs"][key]

            if job["status"] == "done":
                print(f" Skip (done): {model} / {task}")
                continue

            print(f"  Running: {model} / {task}")
            job["status"] = "running"
            job["started_at"] = datetime.now().isoformat()
            _save_state(state)

            try:
                run_eval(model, task, **kwargs)
                job["status"] = "done"
                print(f" Done: {model} / {task}")
            except Exception as e:
                job["status"] = "failed"
                print(f" Failed: {model} / {task} — {e}")
            finally:
                job["finished_at"] = datetime.now().isoformat()
                _save_state(state)

    # Summary
    jobs = state["jobs"].values()
    n_done   = sum(1 for j in jobs if j["status"] == "done")
    n_failed = sum(1 for j in jobs if j["status"] == "failed")
    n_pend   = sum(1 for j in jobs if j["status"] == "pending")
    print(f"\nFinished: {n_done} done  {n_failed} failed   {n_pend} pending")
    if n_failed:
        print("  Failed jobs (rerun without reset flag to retry):")
        for j in jobs:
            if j["status"] == "failed":
                print(f"  - {j['model']} / {j['task']}")



# function that gets imported
def run_evals(models,tasks,**kwargs):
    model_list = [models] if isinstance(models,str) else models
    task_list = [tasks] if isinstance(tasks,str) else tasks

    if len(model_list) == 1 and len(task_list) == 1:
        run_eval(model_list[0],task_list,**kwargs)
    else:
        run_eval_matrix(model_list,task_list,**kwargs)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        required=True,
        help="Comma-separated model names/paths."
    )

    parser.add_argument(
        "--tasks",
        required=True,
        help="Comma-separated list of lm-eval tasks."
    )

    parser.add_argument(
        "--testing",
        action="store_true",
        help="Enable testing mode."
    )

    parser.add_argument(
        "--lim",
        type=int,
        default=1,
        help="Int for number of max examples in testing. Default 1."
    )
    parser.add_argument(
        "--template",
        action="store_true",
        help="Enable applying chat template if model needs it."
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear state and start fresh."
        )

    args = parser.parse_args()

    args.models = args.models.split(",")
    args.tasks  = args.tasks.split(",")

    if args.lim != 1 and not args.testing:
        parser.error("--num-tests can only be used with --testing")

    if args.reset:
        if STATE_FILE.exists():
            STATE_FILE.unlink()
            print(f"State reset.")

    run_evals(args.models,args.tasks,testing=args.testing,lim=args.lim,template=args.template)


if __name__ == "__main__":
    main()
