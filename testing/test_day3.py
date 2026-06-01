import os
import sys

# Add root folder to path so we can import engine
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from engine.model_wrapper import ModelWrapper

# Using 'gpt2' due to low local disk space (Cached locally)
model_id = "gpt2"

wrapper = ModelWrapper(model_id, device="cpu")

result = wrapper.forward(
    "The Eiffel Tower is in Paris. Paris is the capital of France. "
    "Who built the Eiffel Tower? Gustave Eiffel built it."
)

print("\n--- RESULTS ---")
print(f"Tokens: {[t.encode('ascii', errors='replace').decode() for t in result['tokens']]}")
print(f"Importance shape: {result['importance'].shape}")
print(f"Num layers captured: {result['num_layers_captured']}")
print("\nTop 5 important tokens:")

# Highlight the top 5 most important tokens predicted by your aggregation
try:
    topk = result['importance'].topk(5)
    for score, idx in zip(topk.values, topk.indices):
        token_safe = result['tokens'][idx].encode('ascii', errors='replace').decode()
        print(f"  [{idx:3d}] '{token_safe}' -> {score:.4f}")
except Exception as e:
    print(f"Could not compute top-k: {e}")
