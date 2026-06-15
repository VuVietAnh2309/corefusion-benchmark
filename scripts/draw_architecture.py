"""
Draw proposed architecture diagram and save as PDF.
Edge-Preserving Dual-Branch Fusion framework.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(1, 1, figsize=(16, 7))
ax.set_xlim(-0.5, 16.5)
ax.set_ylim(-3.5, 3.5)
ax.set_aspect('equal')
ax.axis('off')

# Colors
C_SRC_A = '#FFE0B2'
C_SRC_B = '#BBDEFB'
C_FILTER = '#E8EAF6'
C_DETAIL = '#FFCCBC'
C_BASE = '#B3E5FC'
C_CNN = '#FFF3E0'
C_MAMBA = '#C8E6C9'
C_ATTN = '#F3E5F5'
C_META = '#FFE082'
C_OUTPUT = '#A5D6A7'
C_CONCAT = '#FFF9C4'

def draw_box(ax, x, y, w, h, text, color, fontsize=8, bold=True, border='black', lw=1.0):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.05", facecolor=color,
                         edgecolor=border, linewidth=lw)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            fontweight=weight, wrap=True)

def draw_circle(ax, x, y, r, text, color):
    circle = plt.Circle((x, y), r, facecolor=color, edgecolor='black', linewidth=0.8)
    ax.add_patch(circle)
    ax.text(x, y, text, ha='center', va='center', fontsize=9, fontweight='bold')

def draw_arrow(ax, x1, y1, x2, y2, color='black', style='->', lw=1.2, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls))

# ═══════════════════════════════════════
# Source A (top)
# ═══════════════════════════════════════
draw_box(ax, 0.5, 1.5, 1.4, 1.2, 'Source A\n(CT/PET/SPECT)', C_SRC_A, fontsize=7)

# Edge-Preserving Filter A
draw_box(ax, 2.6, 1.5, 1.6, 1.0, 'Edge-Preserving\nFilter', C_FILTER, fontsize=7)
ax.text(2.6, 0.85, 'GF / RGF / BTF', ha='center', va='center', fontsize=5.5,
        color='#283593', style='italic')

# Detail_A, Base_A
draw_box(ax, 4.5, 2.0, 1.0, 0.55, 'Detail_A', C_DETAIL, fontsize=6.5)
draw_box(ax, 4.5, 1.0, 1.0, 0.55, 'Base_A', C_BASE, fontsize=6.5)
ax.text(4.5, 2.4, 'high-freq', ha='center', fontsize=5, color='gray')
ax.text(4.5, 0.6, 'low-freq', ha='center', fontsize=5, color='gray')

# Arrows: Source A → Filter → Detail/Base
draw_arrow(ax, 1.2, 1.5, 1.8, 1.5)
draw_arrow(ax, 3.4, 1.7, 4.0, 2.0, color='#C62828')
draw_arrow(ax, 3.4, 1.3, 4.0, 1.0, color='#1565C0')

# ═══════════════════════════════════════
# Source B (bottom)
# ═══════════════════════════════════════
draw_box(ax, 0.5, -1.5, 1.4, 1.2, 'Source B\n(MRI)', C_SRC_B, fontsize=7)

# Edge-Preserving Filter B
draw_box(ax, 2.6, -1.5, 1.6, 1.0, 'Edge-Preserving\nFilter', C_FILTER, fontsize=7)
ax.text(2.6, -2.15, 'GF / RGF / BTF', ha='center', va='center', fontsize=5.5,
        color='#283593', style='italic')

# Detail_B, Base_B
draw_box(ax, 4.5, -1.0, 1.0, 0.55, 'Detail_B', C_DETAIL, fontsize=6.5)
draw_box(ax, 4.5, -2.0, 1.0, 0.55, 'Base_B', C_BASE, fontsize=6.5)
ax.text(4.5, -0.6, 'high-freq', ha='center', fontsize=5, color='gray')
ax.text(4.5, -2.4, 'low-freq', ha='center', fontsize=5, color='gray')

# Arrows: Source B → Filter → Detail/Base
draw_arrow(ax, 1.2, -1.5, 1.8, -1.5)
draw_arrow(ax, 3.4, -1.3, 4.0, -1.0, color='#C62828')
draw_arrow(ax, 3.4, -1.7, 4.0, -2.0, color='#1565C0')

# ═══════════════════════════════════════
# DETAIL BRANCH (top) — Deep Learning
# ═══════════════════════════════════════
# Dashed box background
detail_bg = FancyBboxPatch((5.6, 0.15), 7.0, 2.2,
                           boxstyle="round,pad=0.1", facecolor='#FFF5F5',
                           edgecolor='#C62828', linewidth=1.0, linestyle='--')
ax.add_patch(detail_bg)
ax.text(9.1, 2.55, 'Detail Branch — Deep Learning (Mamba)', ha='center',
        fontsize=8, fontweight='bold', color='#C62828')

# Concat
draw_circle(ax, 6.2, 1.2, 0.25, '⊕', C_CONCAT)
# CNN
draw_box(ax, 7.4, 1.2, 1.1, 0.7, 'CNN\n3×3', C_CNN, fontsize=7)
# Cross-Modal Mamba
draw_box(ax, 8.9, 1.2, 1.3, 0.7, 'Cross-Modal\nMamba', C_MAMBA, fontsize=7)
# Sobel Attention
draw_box(ax, 10.5, 1.2, 1.1, 0.7, 'Sobel\nAttention', C_ATTN, fontsize=7)
# Detail_F
draw_box(ax, 11.9, 1.2, 0.9, 0.55, 'Detail_F', C_DETAIL, fontsize=6.5)

# Arrows within detail branch
draw_arrow(ax, 5.0, 2.0, 5.95, 1.35, color='#C62828')  # Detail_A → ⊕
draw_arrow(ax, 5.0, -1.0, 5.5, -1.0, color='#C62828')  # Detail_B →
ax.annotate('', xy=(5.95, 1.05), xytext=(5.5, -1.0),
            arrowprops=dict(arrowstyle='->', color='#C62828', lw=1.2,
                            connectionstyle='arc3,rad=-0.15'))

draw_arrow(ax, 6.45, 1.2, 6.85, 1.2)
draw_arrow(ax, 7.95, 1.2, 8.25, 1.2)
draw_arrow(ax, 9.55, 1.2, 9.95, 1.2)
draw_arrow(ax, 11.05, 1.2, 11.45, 1.2)

# ═══════════════════════════════════════
# BASE BRANCH (bottom) — Meta-heuristic
# ═══════════════════════════════════════
base_bg = FancyBboxPatch((5.6, -2.85), 7.0, 2.2,
                         boxstyle="round,pad=0.1", facecolor='#F5F9FF',
                         edgecolor='#1565C0', linewidth=1.0, linestyle='--')
ax.add_patch(base_bg)
ax.text(9.1, -2.95, 'Base Branch — Meta-heuristic Optimization', ha='center',
        fontsize=8, fontweight='bold', color='#1565C0')

# Concat
draw_circle(ax, 6.2, -1.7, 0.25, '⊕', C_CONCAT)
# Meta-heuristic Optimizer
draw_box(ax, 7.8, -1.7, 1.6, 0.8, 'Meta-heuristic\nOptimizer\n(PSO / GWO)', C_META, fontsize=6.5)
# Fitness
draw_box(ax, 9.8, -1.7, 1.4, 0.8, 'Fitness:\nf(W) = αMI\n+ βSCD + γSSIM', C_ATTN, fontsize=5.5)
# Base_F
draw_box(ax, 11.9, -1.7, 0.9, 0.55, 'Base_F', C_BASE, fontsize=6.5)

# Arrows within base branch
draw_arrow(ax, 5.0, 1.0, 5.5, 1.0, color='#1565C0')  # Base_A →
ax.annotate('', xy=(5.95, -1.55), xytext=(5.5, 1.0),
            arrowprops=dict(arrowstyle='->', color='#1565C0', lw=1.2,
                            connectionstyle='arc3,rad=0.15'))
draw_arrow(ax, 5.0, -2.0, 5.95, -1.85, color='#1565C0')  # Base_B → ⊕

draw_arrow(ax, 6.45, -1.7, 7.0, -1.7)
draw_arrow(ax, 8.6, -1.7, 9.1, -1.7)
draw_arrow(ax, 10.5, -1.7, 11.45, -1.7)

# Feedback loop
draw_arrow(ax, 9.3, -2.2, 8.3, -2.2, color='gray', lw=0.8, ls='--')
ax.text(8.8, -2.45, 'optimize W', ha='center', fontsize=5, color='gray', style='italic')

# ═══════════════════════════════════════
# RECONSTRUCTION: Detail_F + Base_F → F
# ═══════════════════════════════════════
draw_circle(ax, 13.3, -0.25, 0.3, '+', C_CONCAT)
draw_box(ax, 14.5, -0.25, 1.2, 1.2, 'F\nFused', C_OUTPUT, fontsize=10, border='#1B5E20', lw=2.0)

# Detail_F → +
draw_arrow(ax, 12.35, 1.2, 13.0, -0.0, color='#C62828')
# Base_F → +
draw_arrow(ax, 12.35, -1.7, 13.0, -0.5, color='#1565C0')
# + → F
draw_arrow(ax, 13.6, -0.25, 13.9, -0.25, lw=1.8)

# Label
ax.text(13.3, 0.3, 'F = Base_F + Detail_F', ha='center', fontsize=5.5, color='gray')

# ═══════════════════════════════════════
# LEGEND
# ═══════════════════════════════════════
legend_y = -3.3
legend_items = [
    (0.5, 'Filter', C_FILTER), (2.0, 'CNN', C_CNN), (3.5, 'Mamba', C_MAMBA),
    (5.2, 'Attention', C_ATTN), (7.0, 'Optimizer', C_META), (8.8, 'Output', C_OUTPUT),
]
ax.text(-0.2, legend_y, 'Legend:', fontsize=7, fontweight='bold', va='center')
for lx, label, color in legend_items:
    draw_box(ax, lx, legend_y, 1.0, 0.35, label, color, fontsize=6, bold=False)

plt.tight_layout()
out_path = '/data/anhvv/ai_nlp_rs/research/latex/proposed_architecture.pdf'
fig.savefig(out_path, format='pdf', bbox_inches='tight', dpi=300)
print(f"Saved: {out_path}")
plt.close()
