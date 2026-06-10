\resumeProject
    {STARK: Structural Token Attention Retention Kernel (SubKV)}
    {Tools: [Python, PyTorch, Hugging Face, NetworkX, LongBench, Qwen]}
    {}
    {{}[\href{https://github.com/vasujunior7/STARK-Structural-Token-Attention-Retention-Kernel}{\textcolor{darkblue}{\faGithub}}]}
\resumeItemListStart
    \item Engineered a graph-theoretic KV cache eviction system (SubKV) for long-context LLM inference, outperforming the NeurIPS 2024 SOTA baseline (SnapKV) by +3.5\% and H2O by +15.5\% on multi-hop reasoning tasks.
    \item Architected a live attention-weight tracking mechanism to construct a directed token-chunk graph, applying Louvain modularity maximization to detect semantic communities and execute atomicity-preserving eviction.
    \item Achieved 51.0\% accuracy on the LongBench HotpotQA dataset at a strict 50\% KV memory budget, successfully retaining 92.7\% of full-context reasoning capabilities without any model fine-tuning or pretraining.
    \item Resolved severe memory bottlenecks by implementing single middle-layer hooking, reducing attention tracking overhead by 96\% (from 16.4 GB to 686 MB) while preserving zero-shot accuracy.
    \item Optimized token-level graph construction bottlenecks by deploying chunk-level vectorized PyTorch operations, slashing per-sample overhead from several seconds to under 8ms.
\resumeItemListEnd
