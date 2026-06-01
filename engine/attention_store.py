import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

@dataclass
class LayerAttentionData:
    layer_idx: int
    weights: torch.Tensor      # [batch, heads, seq, seq]
    entropy: Optional[float] = None
    sink_tokens: Optional[List[int]] = None

class AttentionStore:
    """
    Stores attention weights captured via forward hooks.
    Provides methods to compute token importance scores.
    """
    
    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.layer_data: Dict[int, LayerAttentionData] = {}
        self._hooks = []
    
    def clear(self):
        """Clear stored attention data between forward passes."""
        self.layer_data.clear()
    
    def store(self, layer_idx: int, attn_weights: torch.Tensor):
        """
        Store attention weights for a layer.
        attn_weights: [batch, heads, seq_q, seq_k]
        """
        self.layer_data[layer_idx] = LayerAttentionData(
            layer_idx=layer_idx,
            weights=attn_weights.detach().cpu()
        )
    
    def compute_entropy(self, layer_idx: int) -> float:
        """
        Compute average attention entropy for a layer.
        High entropy = diffuse attention (local/global heads)
        Low entropy = sharp attention (semantic heads)
        """
        if layer_idx not in self.layer_data:
            raise ValueError(f"No attention weights found for layer {layer_idx}")
        
        weights = self.layer_data[layer_idx].weights
        # weights: [batch, heads, seq, seq]
        eps = 1e-9
        entropy = -torch.sum(weights * torch.log(weights + eps), dim=-1)
        return entropy.mean().item()
    
    def detect_sinks(self, layer_idx: int, threshold: float = 0.3) -> List[int]:
        """
        Detect attention sink tokens — positions that receive
        disproportionately high attention from most other tokens.
        Returns list of sink token indices.
        """
        if layer_idx not in self.layer_data:
            raise ValueError(f"No attention weights found for layer {layer_idx}")
            
        weights = self.layer_data[layer_idx].weights
        # Average weights across batch and heads -> shape [seq, seq]
        mean_weights = weights.mean(dim=(0, 1))
        # Compute the mean attention received by each key token (column mean, dim=0)
        avg_received = mean_weights.mean(dim=0)
        # Return indices where the received attention is greater than the threshold
        sinks = torch.where(avg_received > threshold)[0].tolist()
        return sinks
    
    def get_token_importance(
        self, 
        aggregation: str = "mean",
        layer_weights: Optional[List[float]] = None
    ) -> torch.Tensor:
        """
        Aggregate attention scores into per-token importance vector.
        
        aggregation: "mean" | "last_layer" | "entropy_weighted"
        layer_weights: optional per-layer weighting
        
        Returns: [seq_len] importance tensor
        """
        if not self.layer_data:
            raise ValueError("No attention data stored. Run forward pass first.")
        
        all_layers = sorted(self.layer_data.keys())
        seq_len = self.layer_data[all_layers[0]].weights.shape[-1]
        
        if aggregation == "mean":
            # 1. Average weights across all layers, batches, and heads to get [seq, seq]
            stacked = torch.stack([self.layer_data[l].weights for l in all_layers])
            mean_weights = stacked.mean(dim=(0, 1, 2))  # mean over layers, batch, heads
            # 2. Sum the columns (attention received by each token) -> shape [seq]
            importance = mean_weights.sum(dim=0)
            return importance
        
        elif aggregation == "last_layer":
            # 1. Use the weights of the last layer only
            last_layer_idx = all_layers[-1]
            weights = self.layer_data[last_layer_idx].weights
            # 2. Average across batch and heads, then sum columns
            mean_weights = weights.mean(dim=(0, 1))
            importance = mean_weights.sum(dim=0)
            return importance
        
        elif aggregation == "entropy_weighted":
            # 1. Compute entropy for each layer
            entropies = [self.compute_entropy(l) for l in all_layers]
            # 2. Calculate layer weights as inverse of entropy
            inv_entropies = [1.0 / (ent + 1e-9) for ent in entropies]
            # 3. Normalize layer weights so they sum to 1.0
            sum_inv = sum(inv_entropies)
            norm_weights = [w / sum_inv for w in inv_entropies]
            
            # 4. Perform weighted sum of attention matrices across layers, then sum columns
            weighted_attn = torch.zeros_like(self.layer_data[all_layers[0]].weights)
            for l, w in zip(all_layers, norm_weights):
                weighted_attn += w * self.layer_data[l].weights
            
            mean_weights = weighted_attn.mean(dim=(0, 1))
            importance = mean_weights.sum(dim=0)
            return importance
        
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")
