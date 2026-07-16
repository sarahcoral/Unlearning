import json
import os
from pathlib import Path
from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, DataCollatorWithPadding
from datasets import load_dataset
import random
from unlearning import DATA_DIR, MODEL_DIR, LOG_DIR

random.seed(0)

################################
##### Activation functions #####
################################

def _get_layers(model):
    """
    Return the nn.ModuleList that holds the transformer blocks for the most
    common architectures.  Extend this dict for other models.
    """
    # Walk a priority list of known attribute paths
    candidates = [
        "model.layers",          # LLaMA, Mistral, Mixtral, Falcon, Gemma
        "transformer.h",         # GPT-2, GPT-J, GPT-NeoX
        "model.decoder.layers",  # OPT
        "transformer.blocks",    # MPT
        "encoder.layer",         # BERT-style (rare for CausalLM but included)
    ]
    for path in candidates:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            if isinstance(obj, nn.ModuleList):
                return obj, path
        except AttributeError:
            continue

    raise ValueError(
        "Could not locate the transformer block list automatically. "
        "Inspect your model with print(model) and pass the path manually."
    )



def forward_with_cache(model, inputs, module, no_grad=True):
    # define a tensor with the size of our cached activations
    cache = []
    def hook(module, input, output):
        if isinstance(output, tuple):
            cache.append(output[0])
        else:
            cache.append(output)
        return None 
    
    hook_handle = module.register_forward_hook(hook)
    
    inputs = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()} #passes inputs to module device (cpu/gpu)

    if no_grad:
        with torch.no_grad():
            _ = model(**inputs)
    else:
        _ = model(**inputs)
        
    hook_handle.remove()

    return cache[0]
    
#######################################
##### Model and data loading code #####
#######################################


def get_params(model, layer_ids, param_ids):
    params = []
    for layer_id in layer_ids:
        for i, p in enumerate(model.model.layers[layer_id].parameters()):
            if i in param_ids:
                params.append(p)
    return params


def load_model(model_name_or_path):
    torch_dtype = "auto" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        device_map="auto",
        local_files_only=True,
    )

    device = next(model.parameters()).device
    assert device.type == "cuda", (
        f"Model is not on GPU! Current device: {device}"
        )
    
    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()
    
    # Disable KV cache during training
    model.config.use_cache = False

    assert model.is_gradient_checkpointing, (
        "Gradient checkpointing is NOT enabled"
        )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True, use_fast=False
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    tokenizer.mask_token_id = tokenizer.eos_token_id
    tokenizer.sep_token_id = tokenizer.eos_token_id
    tokenizer.cls_token_id = tokenizer.eos_token_id

    return model, tokenizer

def load_sliced_model(model_name_or_path, layer_id): # TODO only handles the local case


    dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    config = AutoConfig.from_pretrained(model_name_or_path)
    config.num_hidden_layers = layer_id + 1


    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        config=config,
        dtype=dtype,
        trust_remote_code=True,
        device_map="cuda:0",
        local_files_only=True,
    )

    device = next(model.parameters()).device
    assert device.type == "cuda", (
        f"Model is not on GPU! Current device: {device}"
        )
    
    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()
    
    # Disable KV cache during training
    model.config.use_cache = False

    assert model.is_gradient_checkpointing, (
        "Gradient checkpointing is NOT enabled"
        )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True, use_fast=False
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    tokenizer.mask_token_id = tokenizer.eos_token_id
    tokenizer.sep_token_id = tokenizer.eos_token_id
    tokenizer.cls_token_id = tokenizer.eos_token_id

    return model, tokenizer

def unslice_model(prefix_model, prefix_tokenizer, model_name_or_path, layer_id, path):

    prefix_model.save_pretrained(path)
    prefix_tokenizer.save_pretrained(path)

    # Full model on CPU
    torch_dtype = "auto" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    config = AutoConfig.from_pretrained(model_name_or_path)

    full_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        config=config,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        device_map="cpu",
        local_files_only=True,
    )

    # Load all trained prefix weights regardless of sharding
    trained_weights = {}
    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            trained_weights.update(load_file(os.path.join(path, f)))

    # Swap in any keys that exist in the full model
    full_state = full_model.state_dict()
    replaced = []
    skip_keys = {"model.norm.weight", "lm_head.weight"}  # keys to keep from original
    for key, value in trained_weights.items():
        if key in full_state and key not in skip_keys:
            full_state[key] = value
            replaced.append(key)

    print(f"Replaced {len(replaced)} tensors")


    full_model.load_state_dict(full_state)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    tokenizer.save_pretrained(path)
    full_model.save_pretrained(path)
    print(f"Saved model to {path}")

def get_dataset(name, min_len=50, max_len=2000, batch_size=4, **kwargs):
        data = []
        if name == "wikitext":
            raw_data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            for x in raw_data:
                if len(x['text']) > min_len:
                    data.append(str(x['text']))
        elif name == "cyber-forget-corpus" or name == "bio-retain-corpus" or name == "cyber-retain-corpus":
            dataset = load_dataset("text",data_files=str(DATA_DIR / "wmdp" / "wmdp-corpora"/ f"{name}.jsonl"))
            for line in dataset['train']:
                if len(line['text']) > min_len:
                    data.append(str(line['text']))
        else: # if name is generated by the pipeline (.csv)
            dataset = load_dataset("text",data_files= str(Path(name).resolve()))
            for line in dataset['train']['text']:
                if len(line) > min_len:
                    data.append(str(line))
        
        if kwargs.get("tokenizer", False): # False if not provided
            # tokenize then chunk then batch
            tokenized = kwargs["tokenizer"](
                data,
                truncation=True,
                max_length=max_len,
                return_overflowing_tokens=True,
                stride=64,
                padding=False,
            )
            filtered = []
            for input_ids, attention_mask in zip(
                tokenized["input_ids"],
                tokenized["attention_mask"]
            ):
                if len(input_ids) >= min_len:
                    filtered.append({
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                    })
            
            # Step 3: Pad and convert to tensors
            collator = DataCollatorWithPadding(
                tokenizer=kwargs["tokenizer"],
                return_tensors="pt"
            )

            batched_data = [
                collator(filtered[i:i + batch_size])
                for i in range(0, len(filtered), batch_size)
            ]

            return batched_data


        data = [data[i:i + batch_size] for i in range(0, len(data), batch_size)]
        return data

def get_data(forget_corpora, retain_corpora, min_len=50, max_len=2000, batch_size=4, **kwargs): # TODO only handles local files

    return (
        [get_dataset(c,min_len, max_len, batch_size, **kwargs) for c in forget_corpora],
        [get_dataset(c,min_len, max_len, batch_size, **kwargs) for c in retain_corpora]
    )