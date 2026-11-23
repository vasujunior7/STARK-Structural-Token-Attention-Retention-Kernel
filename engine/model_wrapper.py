import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional, Dict, Any
from .attention_store import AttentionStore
from .device import resolve_device

class ModelWrapper:
    """
    Wraps a HuggingFace causal LM with attention extraction hooks.
    This is STARK's inference engine, sitting on top of the HF model.

    Attention is captured by a forward hook on ONE layer (the middle one). The model is loaded
    with eager attention, which returns per-layer weights to the hook even when
    output_attentions is off, so we no longer materialize every layer's N x N map in
    `outputs.attentions` (that was the real cause of the 16 GB OOMs).
    """

    def __init__(
        self,
        model_id: str,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        load_in_4bit: bool = False,
        output_attentions: bool = False,
        model=None,
        tokenizer=None,
    ):
        self.model_id = model_id
        self.device = resolve_device(device)
        device = self.device

        print(f"Loading {model_id}...")
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_id)

        if model is not None:
            # Injected model (used by tests with tiny random-weight models).
            self.model = model.to(device)
        else:
            if dtype is None:
                dtype = torch.float32 if device == "cpu" else torch.float16
            kwargs = dict(dtype=dtype, attn_implementation="eager", output_attentions=output_attentions)
            if load_in_4bit:
                # Tensor-by-tensor NF4 loader: avoids mmapping multi-GB shards (crashes on low-RAM Windows).
                from .lowmem_load import load_4bit_lowmem
                self.model = load_4bit_lowmem(model_id, device, compute_dtype=dtype)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).to(device)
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
        
        # If output_attentions=True was requested, outputs holds every layer's dense N x N map
        # (~17GB of VRAM for 3500 tokens). Free it immediately.
        del outputs
        del inputs
        torch.cuda.empty_cache()
        
        return {
            "logits": logits,
            "tokens": tokens,
            "importance": importance,
            "num_layers_captured": len(self.attn_store.layer_data),
        }
    
    def hooked_attention(self) -> torch.Tensor:
        """Head-averaged [seq, seq] attention of the hooked layer from the last forward pass (float32, CPU)."""
        if not self.attn_store.layer_data:
            raise RuntimeError("Hook captured no attention weights (is attn_implementation eager?)")
        layer = next(iter(self.attn_store.layer_data))
        return self.attn_store.layer_data[layer].weights[0].float().mean(0).cpu()

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        """
        Run the prompt once and keep everything a real KV-cache eviction needs:
        the full past_key_values, the hooked layer's attention and the importance scores.
        Only the last position's logits are computed (no [seq, vocab] tensor).
        """
        self.attn_store.clear()
        input_ids = input_ids.to(self.device)
        if input_ids.dim() == 1:
            input_ids = input_ids[None]
        out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        importance = self.attn_store.get_token_importance(aggregation="mean").float().cpu()
        attn = self.hooked_attention()
        self.attn_store.clear()
        return {
            "past_key_values": out.past_key_values,
            "last_logits": out.logits[0, -1].float(),
            "importance": importance,
            "attn_matrix": attn,
            "seq_len": input_ids.shape[1],
        }

    def remove_hooks(self):
        for h in self.attn_store._hooks:
            h.remove()
        self.attn_store._hooks.clear()
