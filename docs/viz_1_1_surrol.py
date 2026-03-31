"""
1-1 SurRoL 시각화: 시뮬레이터 이미지 + 궤적 + BBox + 통계
출력: docs/viz/ 폴더에 PNG 파일들
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'docs', 'viz')
os.makedirs(OUT, exist_ok=True)

# Style
plt.rcParams.update({
    'figure.facecolor': '#0f172a',
    'axes.facecolor': '#1e293b',
    'axes.edgecolor': '#475569',
    'text.color': '#e2e8f0',
    'axes.labelcolor': '#e2e8f0',
    'xtick.color': '#94a3b8',
    'ytick.color': '#94a3b8',
    'grid.color': '#334155',
    'grid.alpha': 0.5,
    'font.size': 11,
})

ACCENT = '#38bdf8'
GREEN = '#4ade80'
ORANGE = '#fb923c'
PINK = '#f472b6'
YELLOW = '#fbbf24'
PURPLE = '#818cf8'

# ─── 1. Simulator Image Gallery with BBoxes ───
print("[1/4] Simulator image gallery with bounding boxes...")
img_dir = os.path.join(BASE, 'data', 'surrol_images', 'images', 'train')
lbl_dir = os.path.join(BASE, 'data', 'surrol_images', 'labels', 'train')

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('SurRoL Simulator — Rendered Images with YOLO BBoxes',
             fontsize=16, fontweight='bold', color=ACCENT, y=0.98)

# Pick diverse samples
samples = [0, 15, 50, 80, 100, 130, 160, 190]
colors_cls = {0: ACCENT, 1: GREEN}
labels_cls = {0: 'instrument', 1: 'target'}

for idx, (ax, sample_i) in enumerate(zip(axes.flat, samples)):
    fname = f'train_{sample_i:04d}'
    img_path = os.path.join(img_dir, f'{fname}.jpg')
    lbl_path = os.path.join(lbl_dir, f'{fname}.txt')

    if os.path.exists(img_path):
        img = Image.open(img_path)
        ax.imshow(img)

        # Draw bboxes
        if os.path.exists(lbl_path):
            w_img, h_img = img.size
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    cls = int(parts[0])
                    cx, cy, bw, bh = [float(x) for x in parts[1:5]]
                    x1 = (cx - bw/2) * w_img
                    y1 = (cy - bh/2) * h_img
                    rect = Rectangle((x1, y1), bw*w_img, bh*h_img,
                                   linewidth=2, edgecolor=colors_cls.get(cls, ORANGE),
                                   facecolor='none', linestyle='-')
                    ax.add_patch(rect)
                    ax.text(x1, y1-3, labels_cls.get(cls, f'cls{cls}'),
                           fontsize=8, color=colors_cls.get(cls, ORANGE),
                           fontweight='bold', backgroundcolor='#0f172a80')

    ax.set_title(f'#{sample_i}', fontsize=10, color='#94a3b8')
    ax.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUT, 'surrol_gallery.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  -> surrol_gallery.png")


# ─── 2. 3D Trajectory Visualization ───
print("[2/4] 3D trajectory visualization...")
demos = np.load(os.path.join(BASE, 'data', 'act_demos.npz'))
states = demos['states']   # (50, 50, 19)
actions = demos['actions']  # (50, 50, 5)

fig = plt.figure(figsize=(14, 6))

# 3D plot
ax1 = fig.add_subplot(121, projection='3d')
ax1.set_facecolor('#1e293b')
ax1.xaxis.pane.fill = False
ax1.yaxis.pane.fill = False
ax1.zaxis.pane.fill = False

cmap = plt.cm.plasma
for ep in range(0, 50, 2):
    traj = states[ep, :, :3]
    color = cmap(ep / 50)
    ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2],
             color=color, alpha=0.6, linewidth=1.2)
    ax1.scatter(*traj[0], color=GREEN, s=15, zorder=5, alpha=0.7)
    ax1.scatter(*traj[-1], color=PINK, s=15, zorder=5, alpha=0.7)

ax1.set_xlabel('X', fontsize=10)
ax1.set_ylabel('Y', fontsize=10)
ax1.set_zlabel('Z', fontsize=10)
ax1.set_title('Oracle Trajectories (50 episodes)\nNeedlePick Task — 3D View',
              fontsize=12, color=ACCENT, fontweight='bold')

# Add legend manually
ax1.scatter([], [], color=GREEN, s=30, label='Start')
ax1.scatter([], [], color=PINK, s=30, label='End (goal)')
ax1.legend(loc='upper left', fontsize=9, facecolor='#1e293b', edgecolor='#475569')

# 2D XY projection
ax2 = fig.add_subplot(122)
for ep in range(50):
    traj = states[ep, :, :3]
    color = cmap(ep / 50)
    ax2.plot(traj[:, 0], traj[:, 1], color=color, alpha=0.5, linewidth=1)
    ax2.scatter(traj[0, 0], traj[0, 1], color=GREEN, s=12, zorder=5, alpha=0.6)
    ax2.scatter(traj[-1, 0], traj[-1, 1], color=PINK, s=12, zorder=5, alpha=0.6)

ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_title('Top-Down View (XY Projection)', fontsize=12, color=ACCENT, fontweight='bold')
ax2.set_aspect('equal')
ax2.grid(True, alpha=0.3)
ax2.scatter([], [], color=GREEN, s=30, label='Start')
ax2.scatter([], [], color=PINK, s=30, label='Goal')
ax2.legend(fontsize=9, facecolor='#1e293b', edgecolor='#475569')

sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 49))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax2, shrink=0.8)
cbar.set_label('Episode #', color='#94a3b8')
cbar.ax.yaxis.set_tick_params(color='#94a3b8')
plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#94a3b8')

plt.tight_layout()
fig.savefig(os.path.join(OUT, 'surrol_trajectories.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  -> surrol_trajectories.png")


# ─── 3. Action Distribution Analysis ───
print("[3/4] Action distribution analysis...")
fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
fig.suptitle('Oracle Action Distribution (50 episodes × 50 steps)',
             fontsize=13, fontweight='bold', color=ACCENT, y=1.02)

action_names = ['dx', 'dy', 'dz', 'dyaw', 'gripper']
action_colors = [ACCENT, GREEN, ORANGE, PURPLE, PINK]

for i, (ax, name, col) in enumerate(zip(axes, action_names, action_colors)):
    data = actions[:, :, i].flatten()
    data = data[data != 0]  # remove zero-padding
    ax.hist(data, bins=40, color=col, alpha=0.7, edgecolor='none')
    ax.axvline(0, color='#475569', linewidth=0.8, linestyle='--')
    ax.set_title(name, fontsize=11, color=col, fontweight='bold')
    ax.set_xlabel('value', fontsize=9)
    if i == 0:
        ax.set_ylabel('count', fontsize=9)
    ax.tick_params(labelsize=8)

    # Stats annotation
    ax.text(0.95, 0.95, f'μ={data.mean():.3f}\nσ={data.std():.3f}',
            transform=ax.transAxes, fontsize=8, color='#94a3b8',
            ha='right', va='top', fontfamily='monospace')

plt.tight_layout()
fig.savefig(os.path.join(OUT, 'surrol_actions.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  -> surrol_actions.png")


# ─── 4. Dataset Statistics Summary ───
print("[4/4] Dataset statistics dashboard...")
fig = plt.figure(figsize=(14, 5))
gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1.2])

# BBox size distribution
ax1 = fig.add_subplot(gs[0])
widths, heights = [], []
classes = []
for fname in sorted(os.listdir(lbl_dir)):
    fpath = os.path.join(lbl_dir, fname)
    with open(fpath) as f:
        for line in f:
            parts = line.strip().split()
            cls = int(parts[0])
            bw, bh = float(parts[3]), float(parts[4])
            widths.append(bw)
            heights.append(bh)
            classes.append(cls)

widths = np.array(widths)
heights = np.array(heights)
classes = np.array(classes)

for cls, col, lbl in [(0, ACCENT, 'instrument'), (1, GREEN, 'target')]:
    mask = classes == cls
    if mask.sum() > 0:
        ax1.scatter(widths[mask]*640, heights[mask]*480,
                   color=col, alpha=0.5, s=15, label=lbl)

ax1.set_xlabel('BBox Width (px)')
ax1.set_ylabel('BBox Height (px)')
ax1.set_title('BBox Size Distribution', fontsize=12, color=ACCENT, fontweight='bold')
ax1.legend(fontsize=9, facecolor='#1e293b', edgecolor='#475569')
ax1.grid(True, alpha=0.3)

# Objects per image
ax2 = fig.add_subplot(gs[1])
obj_counts = []
for fname in sorted(os.listdir(lbl_dir)):
    fpath = os.path.join(lbl_dir, fname)
    with open(fpath) as f:
        obj_counts.append(len(f.readlines()))

ax2.hist(obj_counts, bins=range(0, max(obj_counts)+2), color=ORANGE, alpha=0.7,
         edgecolor='none', align='left')
ax2.set_xlabel('# Objects per Image')
ax2.set_ylabel('Count')
ax2.set_title('Objects per Image', fontsize=12, color=ORANGE, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

# Summary stats table
ax3 = fig.add_subplot(gs[2])
ax3.axis('off')

stats_data = [
    ['Metric', 'Value'],
    ['Train images', '200'],
    ['Val images', '50'],
    ['Total BBoxes (train)', str(len(widths))],
    ['Class 0 (instrument)', str((classes==0).sum())],
    ['Class 1 (target)', str((classes==1).sum())],
    ['Avg BBox width', f'{widths.mean()*640:.1f} px'],
    ['Avg BBox height', f'{heights.mean()*480:.1f} px'],
    ['Demo episodes', '50'],
    ['Steps/episode', '50'],
    ['State dim', '19'],
    ['Action dim', '5 (dx,dy,dz,dyaw,grip)'],
    ['Avg path length', f'{np.mean([np.sum(np.linalg.norm(np.diff(states[e,:,:3], axis=0), axis=1)) for e in range(50)]):.3f}'],
]

table = ax3.table(cellText=stats_data[1:], colLabels=stats_data[0],
                  cellLoc='left', loc='center',
                  colWidths=[0.55, 0.45])
table.auto_set_font_size(False)
table.set_fontsize(10)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor('#475569')
    if row == 0:
        cell.set_facecolor('#334155')
        cell.set_text_props(color=ACCENT, fontweight='bold')
    else:
        cell.set_facecolor('#1e293b')
        cell.set_text_props(color='#e2e8f0')
    cell.set_height(0.07)

ax3.set_title('Dataset Summary', fontsize=12, color=YELLOW, fontweight='bold', pad=15)

plt.tight_layout()
fig.savefig(os.path.join(OUT, 'surrol_stats.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  -> surrol_stats.png")

print("\nDone! All visualizations saved to docs/viz/")
