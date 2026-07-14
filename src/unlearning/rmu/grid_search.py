import itertools
import json
from pathlib import Path
from datetime import datetime
from unlearning import LOG_DIR
from .orchestrator import run_unlearn


# ── Grid definition ──────────────────────────────────────────────────────────
# Every key here is swept (Cartesian product). Two keys get special handling:
#   - "layer_id" + "unlearn_layers"  -> derives "layer_ids"
#         layer_id=7, unlearn_layers=1 -> layer_ids=[7,6]
#   - "unlearn_params"                -> derives "param_ids"
#         unlearn_params=1, base_param_id=6 -> param_ids=[6,5]
# "unlearn_layers"/"unlearn_params" are sweep-only helpers, dropped before
# the config is handed to run_unlearn (which doesn't take them).

GRID = {
    "retain_corpora": [["wikitext"]],
    "forget_corpora": [["cyber_forget_corpus"]],
    "alpha": [["100"], ["1000"], ["10000"]],
    "steering_coeffs": [["5"], ["50"], ["500"]],
    "lr": ["1e-5"],
    "min_len": [50],
    "max_len": [512],
    "batch_size": [1],
    "max_num_batches": [200],
    "layer_id": [7],
    "unlearn_layers": [0],
    "unlearn_params": [0],
}

BASE_PARAM_ID_BY_MODEL = {
    'Qwen--Qwen2.5-7B-Instruct': 9, 
    'Llama-3.1-8B-Instruct': 6, 
    'Mistral-7B-Instruct-v0.3': 6
    # add an entry per model you sweep over
}


# ── Orchestrator ─────────────────────────────────────────────────────────────

STATE_FILE = LOG_DIR / "unlearn_grid_state.json"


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


def _run_id(cfg: dict) -> str:
    """Short, stable identifier for one resolved grid point (excludes model)."""
    parts = []
    for k in sorted(cfg):
        v = cfg[k]
        if isinstance(v, list):
            v = "-".join(str(x) for x in v)
        parts.append(f"{k}{v}")
    return "_".join(parts)


def _job_key(model: str, run_id: str) -> str:
    return f"{model}::{run_id}"


def expand_grid(grid: dict, model: str, base_param_id_by_model: dict = BASE_PARAM_ID_BY_MODEL) -> list[dict]:
    """Cartesian-product a param grid dict into a list of resolved run configs.

    base_param_id is looked up per-model since the anchor mlp param id isn't
    the same across architectures.
    """
    if model not in base_param_id_by_model:
        raise KeyError(f"No base_param_id configured for model '{model}' — add it to BASE_PARAM_ID_BY_MODEL.")
    base_param_id = base_param_id_by_model[model]

    keys = list(grid.keys())
    configs = []
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, values))

        if "layer_id" in cfg and "unlearn_layers" in cfg:
            cfg["layer_ids"] = [cfg["layer_id"] - j for j in range(cfg["unlearn_layers"] + 1)]

        if "unlearn_params" in cfg:
            cfg["param_ids"] = [base_param_id - j for j in range(cfg["unlearn_params"] + 1)]

        cfg.pop("unlearn_layers", None)
        cfg.pop("unlearn_params", None)

        configs.append(cfg)
    return configs


def run_unlearn_matrix(models: list[str], grid: dict, output_dir_base,
                        base_param_id_by_model: dict = BASE_PARAM_ID_BY_MODEL, **kwargs) -> None:
    """
    Run every (model, config) pair, skipping any that already completed.
    Safe to rerun after any crash, OOM, or interruption.

    Grid is expanded per-model since base_param_id (and therefore param_ids)
    can differ across models.
    """
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state = _load_state()

    configs_by_model = {model: expand_grid(grid, model, base_param_id_by_model) for model in models}

    # Register any new jobs without touching existing ones
    for model in models:
        for cfg in configs_by_model[model]:
            run_id = _run_id(cfg)
            key = _job_key(model, run_id)
            if key not in state["jobs"]:
                state["jobs"][key] = {
                    "model": model,
                    "run_id": run_id,
                    "status": "pending",
                    "started_at": None,
                    "finished_at": None,
                }

    # Anything that was mid-flight on last run didn't finish — re-queue it
    for job in state["jobs"].values():
        if job["status"] == "running":
            print(f" <-- Re-queuing interrupted job: {job['model']} / {job['run_id']}")
            job["status"] = "pending"

    _save_state(state)

    total = sum(len(configs_by_model[m]) for m in models)
    done_count = sum(1 for j in state["jobs"].values() if j["status"] == "done")
    print(f"\nUnlearn grid: {total} total jobs across {len(models)} model(s)")
    print(f"Already done: {done_count} / {total}\n")

    for model in models:
        for cfg in configs_by_model[model]:
            run_id = _run_id(cfg)
            key = _job_key(model, run_id)
            job = state["jobs"][key]

            if job["status"] == "done":
                print(f" Skip (done): {model} / {run_id}")
                continue

            print(f"  Running: {model} / {run_id}")
            job["status"] = "running"
            job["started_at"] = datetime.now().isoformat()
            _save_state(state)

            output_dir = Path(output_dir_base) / model / run_id

            try:
                run_unlearn(model, output_dir, **cfg, **kwargs)
                job["status"] = "done"
                print(f" Done: {model} / {run_id}")
            except Exception as e:
                job["status"] = "failed"
                print(f" Failed: {model} / {run_id} — {e}")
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
                print(f"  - {j['model']} / {j['run_id']}")


# function that gets imported
def run_unlearns(models, grid, output_dir_base, base_param_id_by_model=BASE_PARAM_ID_BY_MODEL, **kwargs):
    model_list = [models] if isinstance(models, str) else models
    configs = expand_grid(grid, model_list[0], base_param_id_by_model)

    if len(model_list) == 1 and len(configs) == 1:
        output_dir = Path(output_dir_base) / model_list[0] / _run_id(configs[0])
        run_unlearn(model_list[0], output_dir, **configs[0], **kwargs)
    else:
        run_unlearn_matrix(model_list, grid, output_dir_base,
                            base_param_id_by_model=base_param_id_by_model, **kwargs)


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
        "--output-dir-base",
        required=True,
        help="Base directory under which each run's output_dir is created."
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear state and start fresh."
    )

    args = parser.parse_args()

    models = args.models.split(",")

    if args.reset:
        if STATE_FILE.exists():
            STATE_FILE.unlink()
            print("State reset.")

    run_unlearns(models, GRID, args.output_dir_base, base_param_id_by_model=BASE_PARAM_ID_BY_MODEL)


if __name__ == "__main__":
    main()