import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional, Dict, Any
from .attention_store import AttentionStore

class ModelWrapper:
    """
    Wraps a HuggingFace causal LM with attention extraction hooks.
    This is STARK's inference engine — sits on top of HF model.
    """
    
    def __init__(self, model_id: str, device: str = "cuda:4"):
        self.model_id = model_id
        self.device = device
        
        print(f"Loading {model_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        # Determine float type based on device
        dtype = torch.float32 if device == "cpu" else torch.float16
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            output_attentions=True,   # critical: enable attn output
        ).to(device)
        self.model.eval()
        
        # Extract layers dynamically
        num_layers = getattr(self.model.config, "num_hidden_layers", getattr(self.model.config, "n_layer", 0))
        self.attn_store = AttentionStore(num_layers=num_layers)
        
        self._register_hooks()
        print(f"Model loaded. {num_layers} layers hooked.")
    
    def _register_hooks(self):
        """Register forward hooks on attention layers."""
        # 1. Clear any existing hooks
        for h in self.attn_store._hooks:
            h.remove()
        self.attn_store._hooks.clear()
        
        num_layers = getattr(self.model.config, "num_hidden_layers", getattr(self.model.config, "n_layer", 0))
        target_layer = num_layers // 2 if num_layers > 0 else 0
        
        # 2. Iterate through the model layers and register hooks
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            # GPT-2 pattern
            for i, layer in enumerate(self.model.transformer.h):
                if i == target_layer and hasattr(layer, "attn"):
                    hook = layer.attn.register_forward_hook(self._make_hook(i))
                    self.attn_store._hooks.append(hook)
        elif hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            # Llama pattern
            for i, layer in enumerate(self.model.model.layers):
                if i == target_layer and hasattr(layer, "self_attn"):
                    hook = layer.self_attn.register_forward_hook(self._make_hook(i))
                    self.attn_store._hooks.append(hook)
        else:
            # General fallback search for attention modules
            idx = 0
            for name, module in self.model.named_modules():
                # Matches typical attention module names
                if name.endswith(".self_attn") or name.endswith(".attn"):
                    if idx == target_layer:
                        hook = module.register_forward_hook(self._make_hook(idx))
                        self.attn_store._hooks.append(hook)
                    idx += 1
    
    def _make_hook(self, layer_idx: int):
        """Create a closure hook for layer_idx."""
        def hook_fn(module, input, output):
            # output is a tuple; output[1] is attn_weights
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                self.attn_store.store(layer_idx, output[1])
        return hook_fn
    
    def forward(self, text: str) -> Dict[str, Any]:
        """
        Run forward pass, capture attention, return logits + importance scores.
        """
        self.attn_store.clear()
        
        max_length = getattr(self.model.config, "n_positions", getattr(self.model.config, "max_position_embeddings", 1024))
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(self.device)
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Get token importance dynamically from our single hooked layer
        importance = self.attn_store.get_token_importance(aggregation="mean")
        
        # Detach logits so we can delete the massive outputs object
        logits = outputs.logits.detach().cpu()
        
        # CRITICAL FIX: output_attentions=True returns 28 layers of dense N x N matrices.
        # This takes ~17GB of VRAM for 3500 tokens. We must delete it immediately.
        del outputs
        del inputs
        torch.cuda.empty_cache()
        
        return {
            "logits": logits,
            "tokens": tokens,
            "importance": importance,
            "num_layers_captured": len(self.attn_store.layer_data),
        }
    
    def remove_hooks(self):
        for h in self.attn_store._hooks:
            h.remove()
        self.attn_store._hooks.clear()
