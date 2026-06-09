import sys

with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Split before analyze_custom_prompt
part1, rest = content.split('def analyze_custom_prompt(', 1)
_, part2 = rest.split('def run_benchmark(', 1)
part2 = 'def run_benchmark(' + part2

graph_fn = '''
# 📊 Attention Graph Builder 📊
def build_attention_graph(tokens, attn_matrix, kept_indices, policy_name, threshold=0.03):
    import plotly.graph_objects as go
    
    kept_set = set(kept_indices)
    
    # Cap tokens for visualization to prevent browser crash
    MAX_TOKENS = 300
    if len(tokens) > MAX_TOKENS:
        tokens = tokens[:MAX_TOKENS]
        kept_set = {i for i in kept_set if i < MAX_TOKENS}
        if attn_matrix is not None:
            attn_matrix = attn_matrix[:MAX_TOKENS, :MAX_TOKENS]
            
    fig = go.Figure()
    
    # Plot nodes
    node_colors = []
    node_sizes = []
    hover_texts = []
    for i in range(len(tokens)):
        tok = tokens[i]
        if i in kept_set:
            node_colors.append(POLICY_COLORS.get(policy_name, "#4ade80"))
            node_sizes.append(14)
            hover_texts.append(f"<b>{tok}</b><br>Index: {i}<br>Status: Kept")
        else:
            node_colors.append("#3f3f46")
            node_sizes.append(8)
            hover_texts.append(f"<b>{tok}</b><br>Index: {i}<br>Status: Evicted")
            
    fig.add_trace(go.Scatter(
        x=list(range(len(tokens))),
        y=[0]*len(tokens),
        mode='markers',
        marker=dict(size=node_sizes, color=node_colors, line=dict(width=1, color="#18181b")),
        text=hover_texts,
        hoverinfo='text',
    ))
    
    shapes = []
    if attn_matrix is not None:
        edges = []
        for i in range(len(tokens)):
            for j in range(i):
                w = float(attn_matrix[i, j])
                if w > threshold:
                    edges.append((j, i, w))
        
        edges.sort(key=lambda x: x[2], reverse=True)
        edges = edges[:200]
        
        for src, dst, w in edges:
            shapes.append(dict(
                type="path",
                path=f"M {src},0 Q {(src+dst)/2},{abs(dst-src)/3} {dst},0",
                line=dict(
                    color=POLICY_COLORS.get(policy_name, "#4ade80") if (src in kept_set and dst in kept_set) else "#3f3f46", 
                    width=max(1, w*15)
                ),
                opacity=min(0.8, w * 4),
                layer="below"
            ))
            
    fig.update_layout(
        shapes=shapes,
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0, len(tokens)//4 + 1]),
        margin=dict(l=10, r=10, t=40, b=10),
        height=250,
        title=dict(text=f"{policy_name} Attention Graph", font=dict(color="#e4e4e7", size=14)),
    )
    return fig


'''

analyzer_fn = '''
# 🔬 Custom Prompt Analyzer 🔬
def analyze_custom_prompt(prompt: str, budget_ratio: float):
    if not prompt.strip():
        import plotly.graph_objects as go
        empty_fig = go.Figure()
        empty_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        empty_msg = "Please enter a prompt."
        return [item for pair in zip([empty_fig]*len(POLICY_NAMES), [empty_msg]*len(POLICY_NAMES)) for item in pair]

    wrapper = get_model()
    policies = make_policies()

    try:
        result = wrapper.forward(prompt)
    except Exception as e:
        import plotly.graph_objects as go
        empty_fig = go.Figure()
        return [item for pair in zip([empty_fig]*len(POLICY_NAMES), [f"Error: {e}"]*len(POLICY_NAMES)) for item in pair]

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
                kept_indices = list(range(seq_len))
                kept_text = prompt
            else:
                if attn_matrix is not None and name in ["SubKV (Ours)", "GraphEvict (Ours)"]:
                    kept_indices = policy.select_tokens_to_keep(
                        importance, budget, attn_matrix=attn_matrix
                    ).tolist()
                else:
                    kept_indices = policy.select_tokens_to_keep(importance, budget).tolist()
                
                kept_indices_sorted = sorted(kept_indices)
                kept_tokens_list = [tokens[i] for i in kept_indices_sorted]
                kept_text = wrapper.tokenizer.convert_tokens_to_string(kept_tokens_list)
            
            fig = build_attention_graph(tokens, attn_matrix, kept_indices, name)
            outputs.append(fig)
            outputs.append(kept_text)
        except Exception as e:
            import plotly.graph_objects as go
            empty_fig = go.Figure()
            outputs.append(empty_fig)
            outputs.append(f"Error evaluating policy: {e}")

    return outputs


'''

new_content = part1 + graph_fn + analyzer_fn + part2

# Now replace the UI layout
ui_split1, ui_rest = new_content.split('with gr.Tab("Custom Prompt Analysis"):', 1)
parts = ui_rest.split('    gr.Markdown(\n        """\n        ---', 1)
ui_split2 = '    gr.Markdown(\n        """\n        ---' + parts[1]

ui_layout = '''with gr.Tab("Custom Prompt Analysis"):
            gr.Markdown("""
            ### 🧬 Custom Prompt Retention Analyzer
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
                    analyze_btn = gr.Button("🧠 Analyze Graph Retention", variant="primary", elem_classes="run-btn")
            
            gr.Markdown("### 🪢 Live Eviction Graph & Retained Text")
            custom_outputs = []
            
            for name in POLICY_NAMES:
                with gr.Group(elem_classes="header-card"):
                    gr.Markdown(f"### {name}")
                    with gr.Row():
                        with gr.Column(scale=2):
                            p = gr.Plot(label=f"{name} Attention Graph")
                            custom_outputs.append(p)
                        with gr.Column(scale=1):
                            t = gr.Textbox(label=f"{name} Retained Text", lines=10, interactive=False)
                            custom_outputs.append(t)
            
            analyze_btn.click(
                fn=analyze_custom_prompt,
                inputs=[custom_prompt, custom_budget],
                outputs=custom_outputs
            )

    # 🏁 Footer 🏁'''

final_content = ui_split1 + ui_layout + ui_split2

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(final_content)

print("Patched successfully")
