import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os

fig = plt.figure(figsize=(10, 8), dpi=150)
ax = fig.add_subplot(111, projection='3d')
ax.set_facecolor('#0d1117')
fig.patch.set_facecolor('#0d1117')

def draw_box(ax, center, size, color, alpha=0.85):
    cx, cy, cz = center
    sx, sy, sz = size
    x = [cx - sx/2, cx + sx/2]
    y = [cy - sy/2, cy + sy/2]
    z = [cz - sz/2, cz + sz/2]
    vertices = np.array([
        [[x[0], y[0], z[0]], [x[1], y[0], z[0]], [x[1], y[1], z[0]], [x[0], y[1], z[0]]],
        [[x[0], y[0], z[1]], [x[1], y[0], z[1]], [x[1], y[1], z[1]], [x[0], y[1], z[1]]],
        [[x[0], y[0], z[0]], [x[1], y[0], z[0]], [x[1], y[1], z[0]], [x[0], y[1], z[0]]],
        [[x[0], y[1], z[0]], [x[1], y[1], z[0]], [x[1], y[1], z[1]], [x[0], y[1], z[1]]],
        [[x[0], y[0], z[0]], [x[0], y[1], z[0]], [x[0], y[1], z[1]], [x[0], y[0], z[1]]],
        [[x[1], y[0], z[0]], [x[1], y[1], z[0]], [x[1], y[1], z[1]], [x[1], y[0], z[1]]]
    ])
    ax.add_collection3d(Poly3DCollection(vertices, facecolors=color, linewidths=0.8, edgecolors='#30363d', alpha=alpha))

def draw_cylinder(ax, center, radius, length, color, axis='y'):
    cx, cy, cz = center
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(-length/2, length/2, 2)
    u_grid, v_grid = np.meshgrid(u, v)
    if axis == 'y':
        x = cx + radius * np.cos(u_grid)
        y = cy + v_grid
        z = cz + radius * np.sin(u_grid)
    ax.plot_surface(x, y, z, color=color, alpha=0.9, edgecolor='none')

# 1. Ground plane
gx, gy = np.meshgrid(np.linspace(-1.2, 1.6, 5), np.linspace(-1.0, 1.0, 5))
ax.plot_surface(gx, gy, np.zeros_like(gx), color='#21262d', alpha=0.3)

# 2. Chassis (base_link) at settled height z = 0.20m
draw_box(ax, (0.0, 0.0, 0.20), (1.0, 0.6, 0.3), '#58a6ff', alpha=0.85)

# 3. 4 Traction Wheels (cylinders, r=0.20m, axle at z=0.20m, touching ground at z=0)
for wx, wy in [(0.35, 0.38), (0.35, -0.38), (-0.35, 0.38), (-0.35, -0.38)]:
    draw_cylinder(ax, (wx, wy, 0.20), 0.20, 0.15, '#388bfd', axis='y')

# 4. Boom Arm (pitched forward and down toward soil)
draw_box(ax, (0.75, 0.0, 0.22), (0.5, 0.2, 0.08), '#d29922', alpha=0.9)

# 5. Dual Counter-Rotating Bucket Drums (r=0.225m)
draw_cylinder(ax, (1.05, 0.22, 0.18), 0.225, 0.35, '#f78166', axis='y')
draw_cylinder(ax, (1.05, -0.22, 0.18), 0.225, 0.35, '#2ea043', axis='y')

ax.set_xlim([-1.2, 1.6])
ax.set_ylim([-1.0, 1.0])
ax.set_zlim([-0.1, 0.8])
ax.set_xlabel('X (Forward) [m]', color='white')
ax.set_ylabel('Y (Lateral) [m]', color='white')
ax.set_zlabel('Z (Vertical) [m]', color='white')
ax.tick_params(colors='white')
ax.set_title('GeoCryo-Dig: Dual Bucket-Drum Lunar Excavator', color='white', pad=20, fontsize=12, fontweight='bold')
ax.view_init(elev=22, azim=-55)

out_file = os.path.abspath("rover_visual.png")
plt.tight_layout()
plt.savefig(out_file, facecolor=fig.get_facecolor(), edgecolor='none')
print(f"\n[IMAGE SAVED]: Open C:\\Users\\Efaj\\rover_visual.png in Windows to see your 3D rover!\n")