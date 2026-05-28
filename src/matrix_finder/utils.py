import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from datasets import load_dataset
import random
random.seed(0)

################################
##### Activation functions #####
################################


def load_sliced_model(model_name_or_path, layer_id):
    torch_dtype = "auto" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    config = AutoConfig.from_pretrained(model_name_or_path)
    config.num_hidden_layers = layer_id + 1


    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        config=config,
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

