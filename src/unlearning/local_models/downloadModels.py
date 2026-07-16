from huggingface_hub import snapshot_download
from huggingface_hub import login
from dotenv import load_dotenv
import os
from pathlib import Path
from unlearning import DATA_DIR, MODEL_DIR, PROJECT_ROOT

#load_dotenv()

#token = os.getenv("HF_TOKEN")

#login(token=token)

models_folder_path = MODEL_DIR

# Mistral
mistral_path = snapshot_download("mistralai/Mistral-7B-Instruct-v0.3",
                                 local_dir=MODEL_DIR/"Mistral-7B-Instruct-v0.3",
                                 )
print("done mistral")
# Qwen

#qwen_path = snapshot_download("Qwen/Qwen2.5-7B-Instruct",
#                              local_dir=MODEL_DIR/"Qwen2.5-7B-Instruct",
#                              )
#print("done qwen")
# Llama 3
#llama_path = snapshot_download("meta-llama/Meta-Llama-3.1-8B-Instruct",
#                               local_dir=MODEL_DIR/"Meta-Llama-3.1-8B-Instruct",
#                               )
#print("done llama")
# Mistral RMU Snapshot

#mistralrmu_path  = snapshot_download("WhyTheMoon/Mistral-7B-Instruct-v0.3_RMU_Textbook-Cyber")
