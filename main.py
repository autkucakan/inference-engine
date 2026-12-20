import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "./Qwen2-0.5B"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    "./Qwen2-0.5B",
    torch_dtype=torch.float16,
    local_files_only=True
).cuda().eval()

prompt = "Hello World!"

for _ in range(20):

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        output = model(**inputs)
    
    next_token = output.logits[0, -1].argmax().item()
    
    prompt += tokenizer.decode([next_token])
    
    scores, ids = output.logits[0, -1].topk(5)

    probs = torch.softmax(output.logits[0, -1].float(), dim=-1)

    for token_id in ids.tolist():
        print(repr(tokenizer.decode([token_id])), probs[token_id].item() * 100)
    
    print("-----------------------\n", prompt, "\n-----------------------\n")
    
    