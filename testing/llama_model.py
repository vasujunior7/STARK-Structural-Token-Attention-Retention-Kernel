from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib.pyplot as plt
import torch
from kv_cache_calculator import compute_kv_cache_size

# Use standard TinyLlama (PyTorch version, ungated, non-GGUF)
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, output_attentions=True).to('cuda:4') 
text = "Ronaldo is the best footballer in the world. But Messi is also a very good footballer."
inputs = tokenizer(text,return_tensors='pt').to('cuda:4')

with torch.no_grad():
    outputs = model(**inputs)

attn_layer_0 = outputs.attentions[0][0] 
avg_attn = attn_layer_0.mean(dim=0).cpu()  # Kept cpu here for matplotlib which needs cpu tensors

num_layers = getattr(model.config, "num_hidden_layers", getattr(model.config, "n_layer", 0))
num_q_heads = getattr(model.config, "num_attention_heads", getattr(model.config, "n_head", 0))
num_heads = getattr(model.config, "num_key_value_heads", num_q_heads) # Key-Value heads (handles GQA)
hidden_size = getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0))
head_dim = hidden_size // num_q_heads
dtype_bytes = next(model.parameters()).element_size()

prompt_len = inputs['input_ids'].shape[1]

kv_prompt = compute_kv_cache_size(
    num_layers,
    num_heads,
    head_dim,
    prompt_len,
    dtype_bytes=dtype_bytes,
    batch_size=1
)

print(f"Bytes per token (BPT): {kv_prompt['bytes_per_token']/1024} KB")
print(f"Total Bytes (TB): {kv_prompt['total_bytes'] / 1024**2} MB")
print(f"KV Cache Size (KS): {kv_prompt['total_gb']} GB")    

plt.figure(figsize=(10,8))
plt.imshow(avg_attn, cmap='hot')
plt.colorbar()
plt.title("Layer 0 Average Attention Pattern")
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
plt.xticks(range(len(tokens)), tokens, rotation=90)
plt.yticks(range(len(tokens)), tokens)
plt.tight_layout()
plt.savefig("attn_pattern_day1.png")    
print("Visualization saved to attn_pattern_day1.png!")


print("Generating text.")

with torch.no_grad():
    generated_output = model.generate(
    inputs['input_ids'],
    max_new_tokens = 50 , 
    do_sample = True,
    temperature = 0.7,
    pad_token_id = tokenizer.eos_token_id
    )   

decoded_Text = tokenizer.decode(generated_output[0],skip_special_tokens=True)
print("Decoded Text:",decoded_Text)   


