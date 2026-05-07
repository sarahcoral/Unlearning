from huggingface_hub import snapshot_download
from huggingface_hub import login
from dotenv import load_dotenv
import os

load_dotenv()

token = os.getenv("HF_TOKEN")

login(token=token)

# Mistral
#mistral_path = snapshot_download("mistralai/Mistral-7B-Instruct-v0.3")

# Qwen

#qwen_path = snapshot_download("Qwen/Qwen2.5-7B-Instruct")

# Llama 3
llama_path = snapshot_download("meta-llama/Meta-Llama-3.1-8B-Instruct")

# Mistral RMU Snapshot

#mistralrmu_path  = snapshot_download("WhyTheMoon/Mistral-7B-Instruct-v0.3_RMU_Textbook-Cyber")

#print(mistral_path)
# /home/scoralz/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.3/
#print(qwen_path)
# /home/scoralz/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/
print(llama_path)
#print(mistralrmu_path)