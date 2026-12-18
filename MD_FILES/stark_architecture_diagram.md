# STARK Architecture Diagram

```mermaid
flowchart TD
    %% Base Flow
    In([Input Tokens]) --> Tokenizer
    
    %% INGESTION
    subgraph INGESTION ["INGESTION"]
        Tokenizer["Tokenizer + Position Encoder\n\n[PHASE 0]\nBPE / SentencePiece · RoPE / ALiBi\nChunked prefill splitter"]
    end
    
    Tokenizer --> Prefill
    
    %% PREFILL
    Prefill["Prefill Engine\n\n[PHASE 1]\nFlashAttention-2 kernel\nChunked prefill · KV population pass"]
    
    Prefill --> Memory
    
    %% MEMORY
    subgraph MEMORY ["MEMORY LAYER"]
        Memory["Paged KV Cache Manager\n\n[PHASE 1]\nPhysical block pool · Table mapping\nFree block recycler · Prefix cache"]
        Batcher["Continuous Batcher / Scheduler\n\nIteration-level scheduling\nPreemption · Prefill ↔ Decode disaggregation"]
    end
    
    Memory --> Batcher
    Batcher --> Forward
    
    %% CORE
    subgraph CORE ["INFERENCE CORE"]
        Forward["Transformer Forward Pass\n\n[PHASE 1]\nGQA / MHA · FlashAttention-2 backend\nTriton paged attn kernel"]
    end
    
    Forward --> Analyzer
    
    %% STARK CORE
    subgraph STARK ["STARK CORE — NOVEL LAYER"]
        Analyzer["Attention Analyzer\n\n[PHASE 2]\nPer-head entropy classification\nAttention sink detection\nLayer-weighted score aggregation"]
        GraphBuilder["Token Graph Builder\n\n[PHASE 3]\nNodes = 64-token chunks\nAttention & semantic edges\nIncremental dirty-set updates"]
    end
    
    Analyzer --> GraphBuilder
    
    %% STRATEGIES
    subgraph STRATEGIES ["GRAPH MEMORY STRATEGIES"]
        direction TB
        Eviction["Graph Eviction\n\n[PHASE 4]\nBetweenness centrality score\nBridge node preservation"]
        Retrieval["Graph Retrieval\n\n[PHASE 4]\nBFS from activated node\nCPU offload of cold KV blocks"]
        Compression["Graph Compression\n\n[PHASE 4]\nMerge similar nodes (sim > 0.9)\nAverage KV vectors"]
    end
    
    GraphBuilder --> Eviction
    GraphBuilder --> Retrieval
    GraphBuilder --> Compression
    
    Eviction --> Decode
    Retrieval --> Decode
    Compression --> Decode
    
    %% DECODE & API
    Decode["Decode Engine\n\nAutoregressive token sampling\nTop-p / Top-k / Greedy · Speculative decoding"]
    API["Serving API\n\nFastAPI · OpenAI-compatible\nAsync request queue · Per-request KV budget config"]
    
    Decode --> API
    API --> Out([Output Tokens])

    %% Coloring (Matches the HTML structure)
    classDef blue fill:#0f2044,stroke:#1d4ed8,stroke-width:2px,color:#93c5fd;
    classDef teal fill:#0d2d2a,stroke:#0d9488,stroke-width:2px,color:#2dd4bf;
    classDef purple fill:#1a1033,stroke:#7c3aed,stroke-width:2px,color:#a78bfa;
    classDef orange fill:#1f1508,stroke:#c2410c,stroke-width:2px,color:#fb923c;
    classDef gray fill:#111827,stroke:#374151,stroke-width:2px,color:#9ca3af;
    
    class Tokenizer,Memory blue;
    class Prefill,Forward,Compression,Decode teal;
    class Analyzer,Eviction purple;
    class GraphBuilder,Retrieval orange;
    class Batcher,API gray;
```
