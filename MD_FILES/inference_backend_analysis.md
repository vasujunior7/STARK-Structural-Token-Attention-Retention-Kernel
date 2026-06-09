# Deep Technical Analysis: Backend Inference & Memory Eviction

This document provides a rigorous mathematical and structural analysis of KV cache memory eviction in Large Language Models. We trace the exact backend tensor operations and memory management flows for H2O, SnapKV, and our novel approach, SubKV. Finally, we provide the integration specifications for SubKV operating on top of vLLM's PagedAttention.

*(Note: If the diagrams below are not rendering in your viewer, ensure you have a Markdown viewer that supports Mermaid.js, or read the detailed text and pseudo-code directly below each diagram.)*

---

## 1. The Inference Scenario & The Bottleneck

Consider an input sequence of length $L = 10,000$ tokens:
> *"Alice is a brilliant neurosurgeon working at Johns Hopkins. [9,900 tokens of irrelevant text about the history of medicine]. What is Alice's profession?"*

During generation, the Transformer computes Attention:
$Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V$

The $K$ and $V$ matrices for $10,000$ tokens must be kept in GPU RAM. At $fp16$ precision, for a model like Llama-3 8B (32 layers, 32 heads, dim 128), storing $10,000$ tokens takes $\approx 3.2$ GB per sequence. With a batch size of 20, that's 64 GB of VRAM. A 50% budget constraint requires the system to aggressively evict $5,000$ tokens per sequence without destroying the context.

---

## 2. Technical Evaluation of Eviction Policies

### 2.1. Case A: H2O (Heavy-Hitter Oracle)

**Mathematical Philosophy:** Token importance is the sum of all attention scores it has historically received.
$s_i = \sum_{t=i}^{L} A_{t,i}$

```mermaid
sequenceDiagram
    participant LLM as Forward Pass
    participant H2O as H2O Policy
    
    LLM->>H2O: Pass Query token t
    Note over H2O: Compute Attention A[t, i] for all i < t
    H2O->>H2O: s[i] = s[i] + A[t, i]
    
    Note over H2O: Memory Limit Hit! Budget = 50%
    H2O->>H2O: Sort tokens by s[i]
    H2O->>H2O: Evict bottom 50% of tokens
```

**The Breakdown:**
1. **Accumulation:** H2O evaluates $A_{t,i}$ at every generation step. Token 0 ("Alice") receives high attention early on.
2. **Dilution:** During the 9,900 filler tokens, the filler tokens attend heavily to each other. The cumulative score $s_i$ for "neurosurgeon" stops growing because the filler doesn't care about it.
3. **Eviction:** When the budget is hit, "neurosurgeon" ranks in the bottom 50% and is deleted.
4. **Result:** The LLM hallucinates because a critical "bridge" token connecting Alice to her profession was destroyed due to low frequency.

---

### 2.2. Case B: SnapKV (Observation Window)

**Mathematical Philosophy:** The attention distribution of the *most recent* $W$ tokens (the observation window) is a reliable proxy for the importance of all historical tokens.
$s_i = \text{Pool}\left( A_{L-W:L, i} \right)$

```mermaid
sequenceDiagram
    participant LLM as Forward Pass
    participant SnapKV as SnapKV Policy
    
    Note over SnapKV: Memory Limit Hit!
    LLM->>SnapKV: Pass Attention of last W tokens
    Note over SnapKV: W = 32. "What is Alice's profession?"
    
    SnapKV->>SnapKV: Pool attention across heads
    SnapKV->>SnapKV: Select Top-K tokens based on window attention
    
    Note over SnapKV: Retains "Alice".
    Note over SnapKV: Discards "neurosurgeon" because the prompt window hasn't directly mapped to it yet.
```

**The Breakdown:**
1. **Windowing:** SnapKV isolates the last 32 tokens (the question).
2. **Pooling:** It checks how much the question attends to the previous 9,968 tokens.
3. **The Myopic Flaw:** The question directly attends to "Alice". It does *not* directly attend to "neurosurgeon" because the multi-hop reasoning chain hasn't been completed yet. SnapKV discards "neurosurgeon".
4. **Result:** Catastrophic failure in multi-hop tasks because the policy is blind to global topological structures.

---

### 2.3. Case C: SubKV (Reasoning Episode-Atomic Eviction)

**Mathematical Philosophy:** Tokens form semantic communities. We maximize the graph modularity $Q$ of the attention matrix and enforce atomic retention of these communities.

$Q = \frac{1}{2m} \sum_{i,j} \left[ A_{i,j} - \frac{k_i k_j}{2m} \right] \delta(c_i, c_j)$

```mermaid
flowchart TD
    subgraph Attention Graph Construction
        T1["Chunk 0: Alice is a neurosurgeon"]
        T2["Chunk 1: working at Johns Hopkins"]
        T3["Chunk 50: Filler History"]
        T4["Chunk 300: More Filler"]
    end

    T1 <--> T2
    T3 <--> T4
    T1 -.-> T3

    subgraph Louvain Community Detection
        EpisodeA[["EPISODE 1: Alice Bio"]]
        EpisodeB[["EPISODE 2: Medical History"]]
    end

    T1 --> EpisodeA
    T2 --> EpisodeA
    T3 --> EpisodeB
    T4 --> EpisodeB

    subgraph Episode-Atomic Eviction
        Decision1["Episode 1 (High Score) -> RETAIN 100%"]
        Decision2["Episode 2 (Low Score) -> EVICT 100%"]
    end

    EpisodeA --> Decision1
    EpisodeB --> Decision2
```

**The Breakdown:**
1. **Chunking & Graph Construction:** We divide the sequence into chunks of size $s=32$. The average attention between chunks forms a directed graph. (Done in PyTorch: `reshape().mean()`).
2. **Louvain Clustering:** We partition the graph into communities (Episodes) that maximize internal edge density over external edges. "Alice" and "neurosurgeon" are mathematically bound into the same Episode.
3. **Atomic Scoring:** We score the entire Episode by summing the importance of its constituent chunks.
4. **Atomic Eviction:** If an Episode fits the remaining budget, we keep *all* of its chunks. If it doesn't, we skip it entirely. We drop the entire "Medical History" episode and keep the entire "Alice" episode perfectly intact.

---

## 3. SubKV & vLLM Systems Integration (Hardware Level)

SubKV provides the algorithmic intelligence; **vLLM** provides the C++ memory pointers. 

vLLM's `BlockSpaceManager` uses **PagedAttention**, dividing logical sequences into physical blocks (e.g., 16 tokens per block) that can exist non-contiguously in VRAM. When VRAM runs out, vLLM needs to know *which* physical blocks to release.

Here is the exact step-by-step sequence of how SubKV integrates into vLLM's backend scheduling loop:

```mermaid
sequenceDiagram
    participant BSM as vLLM BlockSpaceManager
    participant SubKV as SubKV Python Hook
    participant GPU as GPU VRAM
    
    Note over BSM: Generation Loop Iteration
    BSM->>GPU: Request new Physical Block
    GPU-->>BSM: Error: Out of Memory
    
    Note over BSM: Instead of crashing or preempting,<br>BSM calls SubKV Compression
    
    BSM->>SubKV: invoke_eviction(seq_id, budget_ratio=0.5)
    
    Note over SubKV: 1. Extract Attention Matrix<br>2. Build Graph<br>3. Detect Episodes
    SubKV->>SubKV: Determine least critical Episodes
    SubKV->>SubKV: Map discarded tokens to Physical Block IDs
    
    SubKV-->>BSM: List of Block IDs to Free (e.g., 45, 46, 89)
    
    BSM->>GPU: free_physical_blocks([45, 46, 89])
    Note over GPU: Memory is instantly reclaimed
    
    BSM->>BSM: Update sequence logical-to-physical block table
    BSM-->>BSM: Resume Generation Loop
```

### Pseudo-Code Integration
In a production system, this looks like modifying vLLM's sequence scheduler:

```python
# Inside vLLM's scheduler.py
def _schedule_sequence(self, seq):
    if not self.block_manager.can_append_slot(seq):
        # Traditional vLLM action:
        # self.block_manager.swap_out(seq) OR preempt(seq)
        
        # --- SUBKV INTEGRATION ---
        # 1. Fetch the attention tensors for this sequence
        attn_matrix = self.attention_store.get(seq.seq_id)
        
        # 2. Call SubKV to get the exact token indices to KEEP
        keep_indices = subkv_policy.select_tokens_to_keep(
            attn_matrix=attn_matrix, 
            budget=int(seq.get_len() * 0.5)
        )
        
        # 3. Tell BlockManager to free physical blocks that don't contain keep_indices
        self.block_manager.compress_sequence(seq, keep_indices)
```

## Summary
The reason SubKV is a breakthrough is that it bridges the gap between **Semantic Structure** and **Hardware Memory Limits**. While H2O and SnapKV rely on naive mathematical counting (frequency or recency), SubKV actually understands the topological grouping of ideas (Episodes) and ensures those ideas are never fragmented when the VRAM physically drops the data.
