from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon


# =============================================================================
# 1. PUBLICATION FIGURE STYLE
# =============================================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [
        "STIXGeneral",
        "Times New Roman",
        "DejaVu Serif",
    ],

    "mathtext.fontset": "stix",
    "mathtext.default": "it",

    "font.size": 15,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,

    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,

    "figure.dpi": 120,
    "savefig.dpi": 600,
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.0,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


SCHEMATIC_FIGSIZE = (6.4, 3.6)

TEXT_SIZE = 15
LOAD_TEXT_SIZE = 15

EDGE_LINEWIDTH = 1.4
DIMENSION_LINEWIDTH = 1.0
LOAD_LINEWIDTH = 1.4

DRAWING_COLOR = "black"
FACE_COLOR = "white"


# =============================================================================
# 2. MODEL PARAMETERS FROM THE SIMULATION
# =============================================================================

L = 8.0
B = 0.1
H = 0.2

loading_time = 0.2
f_max = (0.0, 1.0, 1.5)


# =============================================================================
# 3. SCHEMATIC GEOMETRY
# =============================================================================

fig, ax = plt.subplots(
    figsize=SCHEMATIC_FIGSIZE
)

# Display coordinates are chosen for clarity; the labels contain the true values.
x_left = 1.75
x_right = 8.25
z_bottom = 3.00
z_top = 4.10

# Projection of the beam width in the y-direction.
depth_dx = -0.50
depth_dz = 0.35

front_bottom_left = (x_left, z_bottom)
front_bottom_right = (x_right, z_bottom)
front_top_right = (x_right, z_top)
front_top_left = (x_left, z_top)

back_bottom_left = (x_left + depth_dx, z_bottom + depth_dz)
back_bottom_right = (x_right + depth_dx, z_bottom + depth_dz)
back_top_right = (x_right + depth_dx, z_top + depth_dz)
back_top_left = (x_left + depth_dx, z_top + depth_dz)


# Visible beam faces
ax.add_patch(Polygon(
    [front_bottom_left, front_bottom_right, front_top_right, front_top_left],
    closed=True,
    facecolor=FACE_COLOR,
    edgecolor=DRAWING_COLOR,
    linewidth=EDGE_LINEWIDTH,
    zorder=2,
))

ax.add_patch(Polygon(
    [front_top_left, front_top_right, back_top_right, back_top_left],
    closed=True,
    facecolor=FACE_COLOR,
    edgecolor=DRAWING_COLOR,
    linewidth=EDGE_LINEWIDTH,
    zorder=3,
))

ax.add_patch(Polygon(
    [front_bottom_right, back_bottom_right, back_top_right, front_top_right],
    closed=True,
    facecolor=FACE_COLOR,
    edgecolor=DRAWING_COLOR,
    linewidth=EDGE_LINEWIDTH,
    zorder=4,
))


# =============================================================================
# 4. CLAMPED BOUNDARY AT x = 0
# =============================================================================

wall_x = x_left + depth_dx
wall_bottom = z_bottom - 0.45
wall_top = z_top + depth_dz + 0.45

ax.plot(
    [wall_x, wall_x],
    [wall_bottom, wall_top],
    color="black",
    linewidth=EDGE_LINEWIDTH,
    zorder=6,
)

for z_value in [2.65, 2.95, 3.25, 3.55, 3.85, 4.15, 4.45, 4.75]:
    ax.plot(
        [wall_x - 0.32, wall_x],
        [z_value - 0.18, z_value],
        color="black",
        linewidth=0.8,
        zorder=6,
    )

ax.text(
    wall_x - 0.08,
    wall_top + 0.10,
    r"$\mathbf{u}=\mathbf{0}$",
    ha="right",
    va="bottom",
    fontsize=TEXT_SIZE,
)


# =============================================================================
# 5. TIME-DEPENDENT BODY FORCE
# =============================================================================

for x_value in [2.65, 3.75, 4.85, 5.95, 7.05]:
    ax.add_patch(FancyArrowPatch(
        (x_value, z_top + 0.12),
        (x_value - 0.20, z_top + 0.92),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=LOAD_LINEWIDTH,
        color=DRAWING_COLOR,
        zorder=8,
    ))

ax.text(
    4.85,
    5.35,
    r"$\mathbf{f}(t)$",
    ha="center",
    va="center",
    fontsize=LOAD_TEXT_SIZE,
    color=DRAWING_COLOR,
)


# =============================================================================
# 6. MONITORED FREE-END POINT
# =============================================================================

tip_center = (
    x_right + depth_dx / 2,
    (z_bottom + z_top) / 2 + depth_dz / 2,
)

ax.plot(
    tip_center[0],
    tip_center[1],
    marker="o",
    markersize=5.5,
    color=DRAWING_COLOR,
    zorder=10,
)


# =============================================================================
# 7. DIMENSIONS
# =============================================================================

# Beam length L
y_dim_L = 2.5

ax.plot(
    [x_left, x_left],
    [z_bottom - 0.08, y_dim_L + 0.18],
    color="black",
    linewidth=0.8,
)
ax.plot(
    [x_right, x_right],
    [z_bottom - 0.08, y_dim_L + 0.18],
    color="black",
    linewidth=0.8,
)
ax.add_patch(FancyArrowPatch(
    (x_left, y_dim_L),
    (x_right, y_dim_L),
    arrowstyle="<->",
    mutation_scale=12,
    linewidth=DIMENSION_LINEWIDTH,
    color="black",
))
ax.text(
    (x_left + x_right) / 2,
    y_dim_L + 0.12,
    rf"$L={L:g}$",
    ha="center",
    va="bottom",
    fontsize=TEXT_SIZE,
)


# Beam height H
x_dim_H = 8.85

ax.plot(
    [x_right + 0.05, x_dim_H - 0.16],
    [z_bottom, z_bottom],
    color="black",
    linewidth=0.8,
)
ax.plot(
    [x_right + 0.05, x_dim_H - 0.16],
    [z_top, z_top],
    color="black",
    linewidth=0.8,
)
ax.add_patch(FancyArrowPatch(
    (x_dim_H, z_bottom),
    (x_dim_H, z_top),
    arrowstyle="<->",
    mutation_scale=12,
    linewidth=DIMENSION_LINEWIDTH,
    color="black",
))
ax.text(
    x_dim_H + 0.14,
    (z_bottom + z_top) / 2,
    rf"$H={H:g}$",
    rotation=90,
    ha="left",
    va="center",
    fontsize=TEXT_SIZE,
)


# Beam width B, shown along the projected y-direction
width_start = (x_right + 0.12, z_top + 0.08)
width_end = (
    width_start[0] + depth_dx,
    width_start[1] + depth_dz,
)

ax.add_patch(FancyArrowPatch(
    width_start,
    width_end,
    arrowstyle="<->",
    mutation_scale=12,
    linewidth=DIMENSION_LINEWIDTH,
    color="black",
))
ax.text(
    (width_start[0] + width_end[0]) / 2 + 0.03,
    (width_start[1] + width_end[1]) / 2 + 0.20,
    rf"$B={B:g}$",
    ha="center",
    va="bottom",
    fontsize=TEXT_SIZE,
)


# =============================================================================
# 8. LAYOUT AND OUTPUT
# =============================================================================

ax.set_xlim(0.0, 9.65)
ax.set_ylim(2.20, 5.70)
ax.axis("off")

fig.subplots_adjust(
    left=0.0,
    right=1.0,
    bottom=0.0,
    top=1.0,
)

output_directory = Path(__file__).resolve().parent
output_stem = output_directory / "cantilever_beam_schematic"

for suffix in (".pdf", ".eps", ".svg", ".png"):
    fig.savefig(
        output_stem.with_suffix(suffix)
    )

plt.close(fig)

print("Elastodynamics schematic saved:")
for suffix in (".pdf", ".eps", ".svg", ".png"):
    print(output_stem.with_suffix(suffix))
