from pathlib import Path
import shutil
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from unlearning import *
from unlearning.evaluation.run_eval import run_eval


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--modeltype", type=str)
    parser.add_argument("--modelversion", type=str)
    parser.add_argument("--tasks", type=str)

    args = parser.parse_args()
    model_type = args.modeltype
    modelversion = args.modelversion
    tasks = args.tasks.split(",")

    SLICED_MODELS = PROJECT_ROOT / "models_unlearned" / model_type
    MODELS_ALL = [p.name for p in SLICED_MODELS.iterdir() if p.is_dir() and p.name != ".cache"]
    MODELS = []
    if modelversion == "baseline":
        for name in MODELS_ALL:
            if not ("fset" in name):
                MODELS.append(name)
    else:
        for name in MODELS_ALL:
            if modelversion in name:
                MODELS.append(name)

    PATHS_ALL = [p.resolve() for p in SLICED_MODELS.iterdir() if p.is_dir() and p.name != ".cache"]

    PATHS = []
    if modelversion == "baseline":
        for i in PATHS_ALL:
            path = str(i)
            if not ("fset" in path):
                PATHS.append(path)
    else:
        for i in PATHS_ALL:
            path = str(i)
            if modelversion in path:
                PATHS.append(path)

    for i in range(len(MODELS)):

        # change model or task
        test_model_name = MODELS[i]
        test_model_path = PATHS[i]

        # layer used in rmu
        layer = 7

        # check model type
        model_ids = {"llama": "Llama-3.1-8B-Instruct", "mistral": "Mistral-7B-Instruct-v0.3", "qwen": "Qwen2.5-7B-Instruct"}
        base_model = False
        for k in model_ids:
            if k in test_model_name:
                base_model = model_ids[k]
        print(base_model)

        _,base_model_path = resolve_model(base_model)
        print(base_model_path)

        # Load sliced model and tokenizer
        model = AutoModelForCausalLM.from_pretrained(
            test_model_path,
            dtype=torch.bfloat16,
            device_map="auto",
        )

        tokenizer = AutoTokenizer.from_pretrained(test_model_path)

        unsliced_output_name = f"unsliced_{test_model_name}"
        unsliced_output_path = str(SLICED_MODELS / unsliced_output_name)

        # unslice model
        unslice_model(model, tokenizer, base_model_path, layer, unsliced_output_path)

        # offload model
        gc.collect()
        torch.cuda.empty_cache()

        del model

        gc.collect()
        torch.cuda.empty_cache()

        for task in tasks:
            # run
            run_eval(unsliced_output_path,task,testing=False, lim=3, template=False)

        # delete unsliced model
        if Path(unsliced_output_path).exists():
            shutil.rmtree(unsliced_output_path)


if __name__ == "__main__":
    main()   