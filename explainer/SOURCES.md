# STARK explainer: where the numbers come from

Video: `STARK_explainer.mp4` (not in git, 32 MB). Subtitles: `STARK_explainer.srt`. Script: `narration.py`.
Rebuild: `./build.sh <python> <kokoro_model_dir> <media_dir>`. The voice runs locally (Kokoro).

| Part | Source |
|---|---|
| KV cache size | arithmetic: 32 x 8 x 128 x 2 x 2 bytes = 131,072 bytes per token |
| SubKV method | `subkv/graph.py`, `subkv/community.py`, `subkv/evict.py`, `paper/subkv/paper.tex` |
| Reality check | `research/REPOSITORY_AUDIT.md` sections 1-6, `benchmarks/longbench_runner.py`, `evaluation_results_200_samples.md` |
| How rivals score entries | `research/KV_CACHE_SOTA.md` section 2.1 |
| Benchmark scores | `results/g0/g0_check.json` (our V100 fp16 runs) |
| Oracle, test models, gates | `paper/p1/main.tex` (measurement chain and appendices), `results/g1/DECISION.md` |
| Where / how | `paper/p1/main.tex` residual and relay tables, `results/g3b/g3b_verdict.json` |
| What carries it | `research/FINDINGS_REPORT.md` sections 5-7, `results/{llama_v2,mistral_v2,qwen_v2}` |
| Plan | `paper/notes/PUBLICATION_STRATEGY.md` section 0 |

Not from the project: the "one place versus everywhere" explanation of finding one is an interpretation, and is labelled
so on screen. The probabilities, attention weights and episode scores in the diagrams are illustrative.
