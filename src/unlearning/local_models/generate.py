import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from unlearning import *

model_name = "Llama-3.1-8B-Instruct"

model_path = resolve_model(model_name)[1]
tokenizer = AutoTokenizer.from_pretrained(model_path)

torch_dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch_dtype,
    trust_remote_code=True,
    device_map="auto",
    local_files_only=True,
)

device = next(model.parameters()).device
assert device.type == "cuda", (
    f"Model is not on GPU! Current device: {device}"
    )

messages = [
    {"role": "user", "content": "Explain gradient descent in one paragraph."}
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    do_sample=False,      # greedy decoding
)

response = tokenizer.decode(
    outputs[0][inputs.input_ids.shape[1]:],
    skip_special_tokens=True,
)

print(response)