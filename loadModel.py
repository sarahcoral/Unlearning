from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

local_path = "./models/mistral" # check download folder

tokenizer = AutoTokenizer.from_pretrained(local_path)
model = AutoModelForCausalLM.from_pretrained(local_path, device_map="auto")

generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
output = generator("Explain AI in simple terms.", max_new_tokens=100)

print(output[0]['generated_text'])