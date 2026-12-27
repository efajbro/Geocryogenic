import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
fig.patch.set_facecolor('#0d1117')

for ax in axes:
    ax.set_facecolor('#161b22')
    ax.grid(True, linestyle='--', color='#30363d', alpha=0.7)
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('#30363d')

# ----------------- 1. SIDE VIEW (X - Z) -----------------
ax1 = axes[0]
ax1.set_title("SIDE VIEW (X-Z Elevation)", color='#58a6ff', fontsize=12, fontweight='bold')
# Ground line
ax1.axhline(0, color='#8b949e', linestyle='-', linewidth=2, label='Ground (z=0)')
# Wheels (r=0.2m, axle z=0.2m)
ax1.add_patch(plt.Circle((-0.35, 0.2), 0.2, color='#388bfd', alpha=0.9))
ax1.add_patch(plt.Circle((0.35, 0.2), 0.2, color='#388bfd', alpha=0.9))
# Chassis (x: -0.5 to 0.5, z: 0.05 to 0.35)
ax1.add_patch(patches.Rectangle((-0.5, 0.05), 1.0, 0.3, color='#1f6feb', alpha=0.85, label='Chassis (60kg)'))
# Boom arm (hinge at x=0.5, z=0.20, drum at x=1.05, z=0.18)
ax1.plot([0.5, 1.05], [0.20, 0.18], color='#d29922', linewidth=6, label='Boom Arm')
# Bucket Drum (r=0.225m, center at x=1.05, z=0.18)
ax1.add_patch(plt.Circle((1.05, 0.18), 0.225, color='#f78166', alpha=0.85, label='Drum (r=0.225m)'))
ax1.set_xlim(-0.8, 1.5)
ax1.set_ylim(-0.1, 0.6)
ax1.set_xlabel("X (Forward) [m]", color='white')
ax1.set_ylabel("Z (Height) [m]", color='white')
ax1.legend(loc='upper left', facecolor='#0d1117', edgecolor='#30363d', labelcolor='white', fontsize=8)

# ----------------- 2. TOP VIEW (X - Y) -----------------
ax2 = axes[1]
ax2.set_title("TOP VIEW (X-Y Plan)", color='#58a6ff', fontsize=12, fontweight='bold')
# Chassis (-0.5 to 0.5, y: -0.3 to 0.3)
ax2.add_patch(patches.Rectangle((-0.5, -0.3), 1.0, 0.6, color='#1f6feb', alpha=0.85))
# 4 Wheels (length=0.4m, width=0.15m)
for wx, wy in [(0.35, 0.38), (0.35, -0.38), (-0.35, 0.38), (-0.35, -0.38)]:
    ax2.add_patch(patches.Rectangle((wx - 0.2, wy - 0.075), 0.4, 0.15, color='#388bfd', alpha=0.9))
# Boom Arm
ax2.add_patch(patches.Rectangle((0.5, -0.1), 0.55, 0.2, color='#d29922', alpha=0.9))
# Left and Right Counter-Rotating Drums (length 0.45m, width 0.35m)
ax2.add_patch(patches.Rectangle((1.05 - 0.225, 0.22 - 0.175), 0.45, 0.35, color='#f78166', alpha=0.85, label='Left Drum (CW)'))
ax2.add_patch(patches.Rectangle((1.05 - 0.225, -0.22 - 0.175), 0.45, 0.35, color='#2ea043', alpha=0.85, label='Right Drum (CCW)'))
ax2.set_xlim(-0.8, 1.5)
ax2.set_ylim(-0.7, 0.7)
ax2.set_xlabel("X (Forward) [m]", color='white')
ax2.set_ylabel("Y (Lateral) [m]", color='white')
ax2.legend(loc='upper left', facecolor='#0d1117', edgecolor='#30363d', labelcolor='white', fontsize=8)

# ----------------- 3. FRONT VIEW (Y - Z) -----------------
ax3 = axes[2]
ax3.set_title("FRONT VIEW (Y-Z Profile)", color='#58a6ff', fontsize=12, fontweight='bold')
# Ground line
ax3.axhline(0, color='#8b949e', linestyle='-', linewidth=2)
# Front Wheels (y: -0.38 and +0.38)
ax3.add_patch(patches.Rectangle((0.38 - 0.075, 0.0), 0.15, 0.4, color='#388bfd', alpha=0.9))
ax3.add_patch(patches.Rectangle((-0.38 - 0.075, 0.0), 0.15, 0.4, color='#388bfd', alpha=0.9))
# Chassis front face
ax3.add_patch(patches.Rectangle((-0.3, 0.05), 0.6, 0.3, color='#1f6feb', alpha=0.85))
# Boom center
ax3.add_patch(patches.Rectangle((-0.1, 0.16), 0.2, 0.08, color='#d29922', alpha=0.9))
# Left Drum (y center 0.22) & Right Drum (y center -0.22)
ax3.add_patch(patches.Rectangle((0.22 - 0.175, 0.18 - 0.225), 0.35, 0.45, color='#f78166', alpha=0.85))
ax3.add_patch(patches.Rectangle((-0.22 - 0.175, 0.18 - 0.225), 0.35, 0.45, color='#2ea043', alpha=0.85))
ax3.set_xlim(-0.7, 0.7)
ax3.set_ylim(-0.1, 0.6)
ax3.set_xlabel("Y (Lateral) [m]", color='white')
ax3.set_ylabel("Z (Height) [m]", color='white')

out_path = os.path.abspath("rover_blueprint.png")
plt.tight_layout()
plt.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor='none')
print("\n[SUCCESS]: Saved engineering blueprint to C:\\Users\\Efaj\\rover_blueprint.png\n")