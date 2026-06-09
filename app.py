"""
STARK Live Demo — Gradio Frontend
==================================
Real-time KV cache eviction benchmark with animated visualizations.

Launch:  PYTHONPATH=. python app.py
"""

import os
import json
import torch
import gradio as gr
import plotly.graph_objects as go
from typing import Optional

# ── STARK imports ──────────────────────────────────────────────────────────────
from engine.model_wrapper import ModelWrapper
from eviction.h2o import H2OEviction
from eviction.snapkv import SnapKVEviction
from eviction.graph_evict import GraphEviction
from subkv.evict import SubKVEviction

# ── Global model cache ────────────────────────────────────────────────────────
_wrapper: Optional[ModelWrapper] = None

def get_model(device: str = "cuda:4"):
    """Load model once, cache globally."""
    global _wrapper
    if _wrapper is None:
        dev = device if torch.cuda.is_available() else "cpu"
        _wrapper = ModelWrapper("Qwen/Qwen2.5-0.5B-Instruct", device=dev)
    return _wrapper


# ── Policy factory ─────────────────────────────────────────────────────────────
POLICY_NAMES = ["Full Context", "SubKV (Ours)", "GraphEvict (Ours)", "SnapKV", "H2O"]
POLICY_COLORS = {
    "Full Context":       "#6b7280",
    "SubKV (Ours)":       "#1b9e77",
    "GraphEvict (Ours)":  "#2ca02c",
    "SnapKV":             "#7570b3",
    "H2O":                "#d95f02",
}

def make_policies():
    return {
        "Full Context":       None,
        "SubKV (Ours)":       SubKVEviction(chunk_size=32, edge_threshold=0.02, resolution=1.0),
        "GraphEvict (Ours)":  GraphEviction(alpha=0.4, beta=0.6, chunk_size=32, edge_threshold=0.02),
        "SnapKV":             SnapKVEviction(obs_window_size=32, recent_window=32),
        "H2O":                H2OEviction(recent_window=32),
    }


# ── Dataset loader ─────────────────────────────────────────────────────────────
def load_hotpotqa():
    data_file = "data/hotpotqa.jsonl"
    if not os.path.exists(data_file):
        import urllib.request, zipfile
        print("Downloading LongBench data...")
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip",
            "data.zip",
        )
        with zipfile.ZipFile("data.zip", "r") as zf:
            zf.extractall(".")
    dataset = []
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            dataset.append(json.loads(line))
    return dataset


# ── Chart builder ──────────────────────────────────────────────────────────────
def build_chart(scores: dict, total_done: int, total_target: int):
    """Build a Plotly bar chart from current scores dict."""
    names = list(scores.keys())
    accs = [
        (scores[n]["correct"] / scores[n]["total"] * 100) if scores[n]["total"] > 0 else 0
        for n in names
    ]
    colors = [POLICY_COLORS[n] for n in names]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=accs,
                marker_color=colors,
                marker_line_color="#ffffff",
                marker_line_width=1.2,
                text=[f"{a:.1f}%" for a in accs],
                textposition="outside",
                textfont=dict(color="#ffffff", size=14, family="Inter, sans-serif"),
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text=f"Live Accuracy — {total_done}/{total_target} samples processed",
            font=dict(color="#e4e4e7", size=18, family="Inter, sans-serif"),
            x=0.5,
        ),
        paper_bgcolor="#18181b",
        plot_bgcolor="#27272a",
        font=dict(color="#a1a1aa", family="Inter, sans-serif"),
        xaxis=dict(
            tickfont=dict(color="#e4e4e7", size=13),
            showgrid=False,
        ),
        yaxis=dict(
            title="Accuracy (%)",
            range=[0, 100],
            gridcolor="#3f3f46",
            gridwidth=0.5,
            tickfont=dict(color="#a1a1aa"),
        ),
        margin=dict(l=60, r=30, t=60, b=60),
        height=420,
        transition=dict(duration=400, easing="cubic-in-out"),
        bargap=0.25,
    )
    return fig


# ── Table builder ──────────────────────────────────────────────────────────────
def build_table(scores: dict):
    rows = []
    for name in POLICY_NAMES:
        s = scores[name]
        acc = (s["correct"] / s["total"] * 100) if s["total"] > 0 else 0.0
        rows.append([name, s["correct"], s["total"], f"{acc:.1f}%"])
    return rows


# ── Custom Prompt Analyzer ───────────────────────────────────────────────────
def analyze_custom_prompt(prompt: str, budget_ratio: float):
    if not prompt.strip():
        return ["Please enter a prompt."] * len(POLICY_NAMES)

    wrapper = get_model()
    policies = make_policies()

    try:
        result = wrapper.forward(prompt)
    except Exception as e:
        return [f"Error: {e}"] * len(POLICY_NAMES)

    importance = result["importance"]
    tokens = result["tokens"]
    seq_len = len(tokens)
    budget = int(seq_len * budget_ratio)

    attn_matrix = None
    if wrapper.attn_store.layer_data:
        first_layer = list(wrapper.attn_store.layer_data.keys())[0]
        raw = wrapper.attn_store.layer_data[first_layer].weights[0]
        attn_matrix = raw.float().mean(0)

    outputs = []
    for name in POLICY_NAMES:
        policy = policies[name]
        try:
            if policy is None:
                kept_text = prompt
            else:
                if attn_matrix is not None and name in ["SubKV (Ours)", "GraphEvict (Ours)"]:
                    kept_indices = policy.select_tokens_to_keep(
                        importance, budget, attn_matrix=attn_matrix
                    )
                else:
                    kept_indices = policy.select_tokens_to_keep(importance, budget)
                
                kept_indices_sorted = sorted(kept_indices.tolist())
                kept_tokens_list = [tokens[i] for i in kept_indices_sorted]
                kept_text = wrapper.tokenizer.convert_tokens_to_string(kept_tokens_list)
            outputs.append(kept_text)
        except Exception as e:
            outputs.append(f"Error evaluating policy: {e}")

    return outputs


# ── Main benchmark generator ──────────────────────────────────────────────────
def run_benchmark(num_samples: int, budget_ratio: float, progress=gr.Progress(track_tqdm=True)):
    """
    Generator that yields (table, chart, log_text) after each sample.
    This creates the live-streaming animation effect in the Gradio UI.
    """
    # Initialize scores
    scores = {name: {"correct": 0, "total": 0} for name in POLICY_NAMES}
    log_lines = []

    # Yield initial empty state
    yield (
        build_table(scores),
        build_chart(scores, 0, num_samples),
        "⏳ Loading model...\n",
    )

    # Load model
    wrapper = get_model()
    policies = make_policies()

    # Load dataset
    dataset = load_hotpotqa()
    if num_samples > 0 and num_samples < len(dataset):
        dataset = dataset[:num_samples]
    total = len(dataset)

    log_lines.append(f"✅ Model loaded: Qwen/Qwen2.5-0.5B-Instruct on {wrapper.device}")
    log_lines.append(f"📊 Running {total} samples at {budget_ratio:.0%} budget\n")

    yield (
        build_table(scores),
        build_chart(scores, 0, total),
        "\n".join(log_lines),
    )

    # Process each sample
    for idx, item in enumerate(dataset):
        context = item["context"]
        question = item["input"]
        answers = item["answers"]
        sample_num = idx + 1

        # Truncate context
        context_tokens = wrapper.tokenizer.encode(context)
        if len(context_tokens) > 3500:
            context = wrapper.tokenizer.decode(context_tokens[:3500])

        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"

        # Forward pass (once for all policies)
        try:
            result = wrapper.forward(prompt)
        except Exception as e:
            log_lines.append(f"[{sample_num}/{total}] ❌ FAILED: {e}")
            yield (
                build_table(scores),
                build_chart(scores, sample_num, total),
                "\n".join(log_lines[-30:]),  # keep last 30 lines visible
            )
            continue

        importance = result["importance"]
        tokens = result["tokens"]
        seq_len = len(tokens)
        budget = int(seq_len * budget_ratio)

        # Get attention matrix (shared by all policies)
        attn_matrix = None
        if wrapper.attn_store.layer_data:
            first_layer = list(wrapper.attn_store.layer_data.keys())[0]
            raw = wrapper.attn_store.layer_data[first_layer].weights[0]
            attn_matrix = raw.float().mean(0)  # [seq, seq], ensure float32

        # Short question label for the log
        q_short = question[:60] + "..." if len(question) > 60 else question
        sample_log = f"[{sample_num}/{total}] Q: \"{q_short}\"\n"
        status_parts = []

        # Evaluate each policy
        for name in POLICY_NAMES:
            policy = policies[name]

            try:
                if policy is None:
                    # Full context — always "correct" if answer in prompt
                    kept_text = prompt
                else:
                    if attn_matrix is not None and name in ["SubKV (Ours)", "GraphEvict (Ours)"]:
                        kept_indices = policy.select_tokens_to_keep(
                            importance, budget, attn_matrix=attn_matrix
                        )
                    else:
                        kept_indices = policy.select_tokens_to_keep(importance, budget)
                    
                    kept_indices_sorted = sorted(kept_indices.tolist())
                    kept_tokens_list = [tokens[i] for i in kept_indices_sorted]
                    kept_text = wrapper.tokenizer.convert_tokens_to_string(kept_tokens_list)

                correct = any(ans.lower().strip() in kept_text.lower() for ans in answers)
                scores[name]["total"] += 1
                if correct:
                    scores[name]["correct"] += 1
                    status_parts.append(f"  {name}: ✅")
                else:
                    status_parts.append(f"  {name}: ❌")

            except Exception as e:
                scores[name]["total"] += 1
                status_parts.append(f"  {name}: ⚠️ {e}")

        sample_log += "\n".join(status_parts)
        log_lines.append(sample_log)

        # Yield updated state — this is the live animation trigger
        yield (
            build_table(scores),
            build_chart(scores, sample_num, total),
            "\n".join(log_lines[-30:]),
        )

    # Final summary
    log_lines.append("\n" + "=" * 50)
    log_lines.append("🏁 BENCHMARK COMPLETE")
    log_lines.append("=" * 50)
    for name in POLICY_NAMES:
        s = scores[name]
        acc = (s["correct"] / s["total"] * 100) if s["total"] > 0 else 0
        log_lines.append(f"  {name}: {acc:.1f}% ({s['correct']}/{s['total']})")

    yield (
        build_table(scores),
        build_chart(scores, total, total),
        "\n".join(log_lines[-40:]),
    )


# ══════════════════════════════════════════════════════════════════════════════
# GRADIO UI
# ══════════════════════════════════════════════════════════════════════════════

# Dark theme inspired by the frontend-ui-dark-ts palette
stark_theme = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#f0fdf4", c100="#dcfce7", c200="#bbf7d0", c300="#86efac",
        c400="#4ade80", c500="#22c55e", c600="#1b9e77", c700="#15803d",
        c800="#166534", c900="#14532d", c950="#052e16",
    ),
    secondary_hue=gr.themes.colors.zinc,
    neutral_hue=gr.themes.colors.zinc,
    font=gr.themes.GoogleFont("Inter"),
    font_mono=gr.themes.GoogleFont("JetBrains Mono"),
).set(
    body_background_fill="#0a0a0f",
    body_background_fill_dark="#0a0a0f",
    block_background_fill="#18181b",
    block_background_fill_dark="#18181b",
    block_border_color="#27272a",
    block_border_color_dark="#27272a",
    block_label_text_color="#a1a1aa",
    block_label_text_color_dark="#a1a1aa",
    block_title_text_color="#e4e4e7",
    block_title_text_color_dark="#e4e4e7",
    body_text_color="#e4e4e7",
    body_text_color_dark="#e4e4e7",
    body_text_color_subdued="#71717a",
    body_text_color_subdued_dark="#71717a",
    button_primary_background_fill="#1b9e77",
    button_primary_background_fill_dark="#1b9e77",
    button_primary_background_fill_hover="#22c55e",
    button_primary_background_fill_hover_dark="#22c55e",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    input_background_fill="#27272a",
    input_background_fill_dark="#27272a",
    input_border_color="#3f3f46",
    input_border_color_dark="#3f3f46",
    border_color_primary="#1b9e77",
    border_color_primary_dark="#1b9e77",
    block_border_width="1px",
    shadow_drop="0 4px 20px rgba(0,0,0,0.4)",
    shadow_drop_lg="0 8px 40px rgba(0,0,0,0.5)",
)

# Custom CSS for glassmorphism & polish
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono&display=swap');

.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}

/* Header card with glassmorphism */
.header-card {
    background: linear-gradient(135deg, rgba(27, 158, 119, 0.12) 0%, rgba(39, 39, 42, 0.8) 100%) !important;
    border: 1px solid rgba(27, 158, 119, 0.25) !important;
    border-radius: 16px !important;
    padding: 28px 32px !important;
    backdrop-filter: blur(16px) !important;
    margin-bottom: 8px !important;
}

/* Glow effect on the run button */
.run-btn {
    font-size: 16px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    padding: 14px 32px !important;
    border-radius: 12px !important;
    box-shadow: 0 0 20px rgba(27, 158, 119, 0.3) !important;
    transition: all 0.3s ease !important;
}
.run-btn:hover {
    box-shadow: 0 0 40px rgba(27, 158, 119, 0.5) !important;
    transform: translateY(-1px) !important;
}

/* Results panel glass */
.results-panel {
    background: rgba(24, 24, 27, 0.9) !important;
    border: 1px solid #27272a !important;
    border-radius: 12px !important;
    backdrop-filter: blur(8px) !important;
}

/* Log area styling */
.log-area textarea {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    line-height: 1.6 !important;
    color: #a1a1aa !important;
    background: #0f0f14 !important;
    border: 1px solid #27272a !important;
    border-radius: 8px !important;
}

/* Table styling */
.results-table table {
    border-collapse: separate !important;
    border-spacing: 0 !important;
}
.results-table th {
    background: #1b9e77 !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 10px 16px !important;
}
.results-table td {
    padding: 8px 16px !important;
    border-bottom: 1px solid #27272a !important;
}

/* Badge style */
.badge {
    display: inline-block;
    background: rgba(27, 158, 119, 0.15);
    color: #1b9e77;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 500;
    border: 1px solid rgba(27, 158, 119, 0.3);
}
"""

# ── Build the UI ───────────────────────────────────────────────────────────────
with gr.Blocks(
    theme=stark_theme,
    css=CUSTOM_CSS,
    title="STARK — Live KV Cache Eviction Benchmark",
) as demo:
    with gr.Tabs():
        with gr.Tab("Live Benchmark"):
            # ── Header ─────────────────────────────────────────────────────────────────
            with gr.Group(elem_classes="header-card"):
                gr.Markdown(
                    """
                    # 🧠 STARK — Live KV Cache Eviction Benchmark

                    **S**tructural **T**oken **A**ttention **R**etention **K**ernel

                    Watch in real-time as our graph-theoretic eviction policies (SubKV & GraphEviction)
                    outperform state-of-the-art baselines on multi-hop reasoning tasks.

                    <span class="badge">Qwen/Qwen2.5-0.5B-Instruct</span>
                    <span class="badge">NVIDIA V100 GPU</span>
                    <span class="badge">LongBench HotpotQA</span>
                    <span class="badge">3,500 Token Limit</span>
                    """
                )

            gr.Markdown("---")

            # ── Controls ───────────────────────────────────────────────────────────────
            with gr.Row():
                with gr.Column(scale=2):
                    num_samples = gr.Slider(
                        minimum=1,
                        maximum=50,
                        value=10,
                        step=1,
                        label="Number of Samples",
                        info="How many LongBench HotpotQA samples to evaluate",
                    )
                with gr.Column(scale=2):
                    budget_slider = gr.Slider(
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.05,
                        label="Token Budget (retention ratio)",
                        info="Fraction of KV cache tokens to retain (0.5 = 50%)",
                    )
                with gr.Column(scale=1, min_width=200):
                    run_btn = gr.Button(
                        "▶  Run Live Benchmark",
                        variant="primary",
                        size="lg",
                        elem_classes="run-btn",
                    )

            gr.Markdown("---")

            # ── Results Dashboard ──────────────────────────────────────────────────────
            gr.Markdown("## 📊 Live Results Dashboard")

            with gr.Row():
                # Left: Table
                with gr.Column(scale=1):
                    results_table = gr.Dataframe(
                        headers=["Policy", "Correct", "Total", "Accuracy"],
                        datatype=["str", "number", "number", "str"],
                        value=[[name, 0, 0, "—"] for name in POLICY_NAMES],
                        label="Accuracy Leaderboard",
                        elem_classes="results-table",
                        interactive=False,
                    )

                # Right: Chart
                with gr.Column(scale=2):
                    results_chart = gr.Plot(
                        label="Live Accuracy Comparison",
                        value=build_chart(
                            {n: {"correct": 0, "total": 0} for n in POLICY_NAMES}, 0, 0
                        ),
                    )

            # ── Live Log ───────────────────────────────────────────────────────────────
            with gr.Accordion("📝 Live Evaluation Log", open=True):
                live_log = gr.Textbox(
                    value="Ready. Click ▶ Run Live Benchmark to start.\\n",
                    label="",
                    lines=12,
                    max_lines=20,
                    interactive=False,
                    elem_classes="log-area",
                )
            
            # Wire benchmark events
            run_btn.click(
                fn=run_benchmark,
                inputs=[num_samples, budget_slider],
                outputs=[results_table, results_chart, live_log],
            )

        with gr.Tab("Custom Prompt Analysis"):
            gr.Markdown("""
            ### 🔍 Custom Prompt Retention Analyzer
            Paste a long document and question below. See exactly which tokens **SubKV** keeps vs. **SnapKV** vs. **H2O**.
            *Set a low budget (e.g. 0.2) to really see the difference!*
            """)
            with gr.Row():
                with gr.Column(scale=3):
                    custom_prompt = gr.Textbox(
                        label="Input Context + Question", 
                        lines=12, 
                        placeholder="Paste a long document here..."
                    )
                with gr.Column(scale=1):
                    custom_budget = gr.Slider(
                        minimum=0.05, maximum=0.95, value=0.2, step=0.05, 
                        label="Retention Budget", 
                        info="Fraction of tokens to retain"
                    )
                    analyze_btn = gr.Button("🔍 Analyze Retention", variant="primary", elem_classes="run-btn")
            
            gr.Markdown("### Retained Text Comparison")
            custom_outputs = []
            
            with gr.Row():
                for name in POLICY_NAMES:
                    with gr.Column():
                        out_box = gr.Textbox(label=name, lines=15, interactive=False)
                        custom_outputs.append(out_box)
            
            analyze_btn.click(
                fn=analyze_custom_prompt,
                inputs=[custom_prompt, custom_budget],
                outputs=custom_outputs
            )

    # ── Footer ─────────────────────────────────────────────────────────────────
    gr.Markdown(
        """
        ---
        <center>
        <small style="color: #71717a;">
        STARK &middot; SubKV &middot; GraphEviction &middot;
        Built by Kundan Kumar &middot;
        <a href="https://github.com/vasujunior7/STARK-Structural-Token-Attention-Retention-Kernel" style="color: #1b9e77;">GitHub</a>
        </small>
        </center>
        """
    )


# ── Launch ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
    )
