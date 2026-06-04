from huggingface_hub import snapshot_download
from huggingface_hub import login
from dotenv import load_dotenv
import os
import unlearning.utils.paths as paths

load_dotenv()

token = os.getenv("HF_TOKEN")

login(token=token)

models_folder_path = paths.MODELS_DIR

# Mistral
#mistral_path = snapshot_download("mistralai/Mistral-7B-Instruct-v0.3")

# Qwen

#qwen_path = snapshot_download("Qwen/Qwen2.5-7B-Instruct")

# Llama 3
llama_path = snapshot_download("meta-llama/Meta-Llama-3.1-8B-Instruct",
                               local_dir=models_folder_path,
                               local_dir_use_symlinks=False
    )

# Mistral RMU Snapshot

#mistralrmu_path  = snapshot_download("WhyTheMoon/Mistral-7B-Instruct-v0.3_RMU_Textbook-Cyber")

print(llama_path)
