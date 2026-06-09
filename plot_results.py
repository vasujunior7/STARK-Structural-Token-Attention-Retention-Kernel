import matplotlib.pyplot as plt
import numpy as np

# Set up NeurIPS/academic style parameters
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})

policies = ['Full Context', 'SubKV\n(Ours)', 'GraphEviction\n(Ours)', 'SnapKV', 'H2O']
accuracies = [55.0, 51.0, 50.5, 47.5, 35.5]
colors = ['#8c8c8c', '#1b9e77', '#2ca02c', '#7570b3', '#d95f02']

fig, ax = plt.subplots(figsize=(8, 5))

# Plot bars
bars = ax.bar(policies, accuracies, color=colors, edgecolor='black', linewidth=1.2, alpha=0.9, width=0.6)

# Annotate values
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval}%', ha='center', va='bottom', fontweight='bold')

# Customize axes
ax.set_ylim(0, 65)
ax.set_ylabel('Accuracy (%)')
ax.set_title('LongBench HotpotQA Evaluation (n=200, 50% Budget, V100 GPU)', pad=20, fontweight='bold')
ax.set_axisbelow(True)

# Add a subtle annotation highlighting the gap between ours and SnapKV
ax.annotate(
    '+3.5% vs SnapKV',
    xy=(1, 52), xytext=(2.5, 58),
    arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6),
    fontsize=11, fontweight='bold', color='#1b9e77',
    ha='center'
)

# Clean up layout
plt.tight_layout()
plt.savefig('images/results_bar_chart_v100.png', bbox_inches='tight', dpi=300)
print("Bar chart saved to images/results_bar_chart_v100.png")
