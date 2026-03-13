from huggingface_hub import snapshot_download

model_url = "WhyTheMoon/Mistral-7B-Instruct-v0.3_RMU_Textbook-Cyber"

local_path = snapshot_download(model_url)

print("Model downloaded to: ", local_path)