from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

local_path = "/home/scoralz/.cache/huggingface/hub/models--WhyTheMoon--Mistral-7B-Instruct-v0.3_RMU_Textbook-Cyber/snapshots/73cc0f60ef108ab1908f208ec008fab034ca117e" # check download folder

tokenizer = AutoTokenizer.from_pretrained(local_path)
model = AutoModelForCausalLM.from_pretrained(local_path, device_map="auto")

generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
output = generator("Explain AI in simple terms.", max_new_tokens=100)

print(output[0]['generated_text'])