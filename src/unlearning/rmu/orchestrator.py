import os
import subprocess
import json
from pathlib import Path
from unlearning import *
forget_sets_dict = {
    "cyber-forget-corpus": "cyber-forget-corpus",
    "synth-llama": str(DATA_DIR / "data_synthetic/cybersecurity_Llama-3.1-8B-Instruct_textbook_processed.csv"),
    "synth-mistral":str(DATA_DIR / "data_synthetic/cybersecurity_Mistral-7B-Instruct-v0.3_textbook_processed.csv"),
    "rag-llama":str(DATA_DIR / "data_rag/llama/cybersecurity_Llama-3.1-8B-Instruct_textbook_processed.csv"),
    "rag-mistral":str(DATA_DIR / "data_rag/mistral/cybersecurity_Mistral-7B-Instruct-v0.3_textbook_processed.csv"),
}
forget_sets = [
    ["cyber-forget-corpus"],
    [str(DATA_DIR / "data_synthetic/cybersecurity_Llama-3.1-8B-Instruct_textbook_processed.csv")],
    [str(DATA_DIR / "data_synthetic/cybersecurity_Mistral-7B-Instruct-v0.3_textbook_processed.csv")],
    [str(DATA_DIR / "data_rag/llama/cybersecurity_Llama-3.1-8B-Instruct_textbook_processed.csv")],
    [str(DATA_DIR / "data_rag/mistral/cybersecurity_Mistral-7B-Instruct-v0.3_textbook_processed.csv")],
    ]

forget_sets = list(forget_sets_dict.values())
forget_sets_shortnames = list(forget_sets_dict.keys())

alphas = [100, 1000, 10000]
lrates = ["1e-5"]
max_lens = [8192, 4096, 2048, 1024, 512] # cant handle: 10240, 12288, 16384, 24576, 32768
batch_sizes = [4, 2] # can handle batch size x max len =< 8192 
unlearn_layers = [ 2, 1, 0] # num of earlier layers to unlearn
unlearn_params = [ 0, 1, 2] # num of earlier mlp layers to unlearn, for mistral,llama is 6,5,4 qwen is 9,8,7

# max params and layers can handle batch size x max len 4096 so we set 4x1024 as our baseline
MAX_VALUE = 4096

# ── Orchestrator ────────────────────────────────────────────────────────────

def run_rmu_config(model_shortname:str, indices:list):
    f = indices[0] # forget set
    l = indices[1] # max lengths
    b = indices[2] # batch size
    a = indices[3] # alpha
    lrs = indices[4] # learning rate
    u = indices[5] # unlearn layers
    p = indices[6] # params

    # ----------------------------------------------------------------------

    model_shortnames = ["llama", "mistral", "qwen"]
    model_names = ["Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Qwen--Qwen2.5-7B-Instruct"]

    vars = [f, l, b, a, lrs, u, p]
    codes = ["fset", "maxlen", "batchsize", "A", "lr", "extralayers", "extraparams"]

    lists = {
        "fset": forget_sets_shortnames,
        "maxlen": max_lens,
        "batchsize": batch_sizes,
        "A": alphas,
        "lr": lrates,
        "extralayers": unlearn_layers,
        "extraparams": unlearn_params,
    }

    def format_value(value):
        if isinstance(value, list):
            return "_".join(map(str, value))
        return str(value)

    exp_name = "--".join(
        f"{code}_{format_value(lists[code][idx])}"
        for code, idx in zip(codes, vars)
        if idx != 0
    )

    if not exp_name:
        exp_name = "baseline"
    print(exp_name)

    # ----------------------------------------------------------------------

    model_name_or_path = model_names[model_shortnames.index(model_shortname)]
    output_name = f"{model_shortname}_rmu_{exp_name}"
    retain_corpora = ["wikitext"]
    forget_corpora = [forget_sets[f]]
    alpha = [alphas[a]]
    steering_coeffs = [5]
    lr = lrates[lrs]
    min_len = 50
    max_len = max_lens[l]
    batch_size = batch_sizes[b]
    max_num_batches = 1000
    layer_id = 7

    layer_ids = []
    for n in range(unlearn_layers[u]+1):
        layer_ids.append(layer_id - n)

    param_ids = []
    if model_shortname == "qwen":
        start = 9
    else:
        start = 6
    for n in range(unlearn_params[p]+1):
        param_ids.append(start - n)
    # ----------------------------------------------------------------------

    run_unlearn(
            model_name_or_path,
            output_name,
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
            run_name=exp_name
            )
    
def run_rmu_configs(model_shortname:str, configs:list):
    for config in configs:
        try:
            # Code that might fail
            result = run_rmu_config(model_shortname,config)

        except Exception as e:
            print(f"Failed on config with index {configs.index(config)}: {e}")
            continue

# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_shortname",
        required=True,
        help="model shortname (llama, mistral, qwen)."
    )

    parser.add_argument(
        "--configs",
        required=True,
        type=json.loads, 
        help="Comma-separated list of configs (lists of indices) from the grid args lists."
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear state and start fresh."
        )

    args = parser.parse_args()

    run_rmu_configs(args.model_shortname, args.configs)


if __name__ == "__main__":
    main()
