import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path


# ============================================================
# File paths
# ============================================================


output_directory = Path("/mnt/e/phd/Dynamic/Explicit_partial_Rayleigh_damping")
results_file = output_directory/"finite_element_results.csv"
runtime_file = output_directory/"runtime_summary.csv"

if not results_file.exists():
    raise FileNotFoundError(f"CSV file not found: {results_file}")

if not runtime_file.exists():
    raise FileNotFoundError(f"Runtime CSV file not found: {runtime_file}")


# ============================================================
# Publication-quality plot appearance
# ============================================================

FONT_SIZE = 15
LABEL_SIZE = 15
TITLE_SIZE = 15
TICK_SIZE = 13
LEGEND_SIZE = 13

LINE_WIDTH = 1.4
AXIS_LINE_WIDTH = 0.8

SINGLE_FIGSIZE = (6.4, 4.8)

# ============================================================
# Common axis limits for implicit and explicit results
# ============================================================

time_limits = (0.0, 2.0)
displacement_limits = (-2.5, 2.5)
energy_limits = (0.0, 0.14)

time_ticks = np.arange(0.0, 2.01, 0.5)
displacement_ticks = np.arange(-2.0, 2.01, 1.0)
energy_ticks = np.arange(0.0, 0.141, 0.02)

# Common trajectory limits for implicit and explicit results
trajectory_x_limits = (-2.5, 2.5)
trajectory_y_limits = (-1.5, 1.5)

trajectory_x_ticks = np.arange(-2.0, 2.01, 1.0)
trajectory_y_ticks = np.arange(-1.5, 1.51, 0.5)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [
        "STIXGeneral",
        "Times New Roman",
        "DejaVu Serif",
    ],

    "mathtext.fontset": "stix",
    "mathtext.default": "it",

    "font.size": FONT_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,

    "axes.linewidth": AXIS_LINE_WIDTH,
    "lines.linewidth": LINE_WIDTH,

    "xtick.direction": "in",
    "ytick.direction": "in",

    "xtick.top": True,
    "ytick.right": True,

    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,

    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,

    "legend.frameon": False,
    "legend.handlelength": 2.0,
    "legend.borderaxespad": 0.3,

    "figure.dpi": 120,
    "savefig.dpi": 600,
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.0,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_axis(ax, *, x_format=None, y_format=None):
    ax.set_box_aspect(3 / 4)
    ax.minorticks_on()
    ax.grid(False)

    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
    )

    ax.tick_params(
        axis="x",
        which="major",
        pad=8,
    )

    ax.tick_params(
        axis="y",
        which="major",
        pad=8,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINE_WIDTH)

    if x_format is not None:
        ax.xaxis.set_major_formatter(FormatStrFormatter(x_format))

    if y_format is not None:
        ax.yaxis.set_major_formatter(FormatStrFormatter(y_format))


def place_legend_above(ax, *, ncol, anchor_x=0.5):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(anchor_x, 1.02),
        ncol=ncol,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.35,
        borderaxespad=0.0,
    )


def finish_and_save(fig, stem):
    fig.subplots_adjust(
        left=0.20,
        right=0.94,
        bottom=0.17,
        top=0.80,
    )

    for suffix in (".pdf", ".eps", ".svg"):
        fig.savefig(
            Path(stem).with_suffix(suffix)
        )

    plt.close(fig)
# ============================================================
# Read CSV
# ============================================================

data = np.genfromtxt(results_file,delimiter=",",names=True,encoding="utf-8")
runtime_data = np.genfromtxt(runtime_file,delimiter=",",names=True,encoding="utf-8")

times = data["time"]

u_x = data["u_x"]
u_y = data["u_y"]
u_z = data["u_z"]

v_x = data["v_x"]
v_y = data["v_y"]
v_z = data["v_z"]

elastic_energy = data["elastic_energy"]
kinetic_energy = data["kinetic_energy"]
cumulative_damping_energy = data["cumulative_damping_energy"]
total_energy = data["total_energy"]

tau_full = data["tau"]
u_y_theory_full = data["u_y_theory"]
u_z_theory_full = data["u_z_theory"]

omega_y = float(data["omega_y"][0])
omega_z = float(data["omega_z"][0])

frequency_y = float(data["frequency_y"][0])
frequency_z = float(data["frequency_z"][0])

period_y = float(data["period_y"][0])
period_z = float(data["period_z"][0])

frequency_ratio = float(data["frequency_ratio"][0])

release_index = int(round(float(data["release_index"][0])))
release_time = float(data["release_time"][0])
loading_time = float(data["loading_time"][0])

program_runtime = float(runtime_data["program_runtime_seconds"])
method_runtime = float(runtime_data["method_runtime_seconds"])
loop_runtime = float(runtime_data["loop_runtime_seconds"])
average_per_step = float(runtime_data["average_per_step_seconds"])
# ============================================================
# Print stored values
# ============================================================

print("omega_y =",omega_y)
print("omega_z =",omega_z)

print("frequency_y =",frequency_y)
print("frequency_z =",frequency_z)

print("period_y =",period_y)
print("period_z =",period_z)

print("Frequency ratio omega_y / omega_z =",frequency_ratio)

print("Release index =",release_index)
print("Release time stored in the array =",release_time)


print("Program runtime =",program_runtime,"seconds")
print("Method runtime =",method_runtime,"seconds")
print("Loop runtime =",loop_runtime,"seconds")
print("Average per step =",average_per_step,"seconds")
# ============================================================
# Tip displacement versus time
# ============================================================

fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)

ax.plot(
    times,
    u_x,
    color="black",
    linestyle="-",
    linewidth=LINE_WIDTH,
    label=r"$u_x$",
    zorder=3,
)

ax.plot(
    times,
    u_y,
    color="tab:orange",
    linestyle="-",
    linewidth=LINE_WIDTH,
    label=r"$u_y$",
    zorder=3,
)

ax.plot(
    times,
    u_z,
    color="tab:blue",
    linestyle="-",
    linewidth=LINE_WIDTH,
    label=r"$u_z$",
    zorder=3,
)

ax.axvline(
    loading_time,
    color="0.45",
    linestyle="--",
    linewidth=1.0,
    label="Load removal",
)

ax.set_xlabel(r"Time, $t$")
ax.set_ylabel("Tip displacement")

ax.set_xlim(time_limits)
ax.set_ylim(displacement_limits)

ax.set_xticks(time_ticks)
ax.set_yticks(displacement_ticks)

style_axis(
    ax,
    x_format="%.1f",
    y_format="%.1f",
)
place_legend_above(ax, ncol=4)

finish_and_save(
    fig,
    output_directory/"explicit_tip_displacement",
)

# ============================================================
# Energy versus time
# ============================================================

fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)

ax.plot(
    times,
    elastic_energy,
    color="tab:orange",
    linestyle="-",
    linewidth=LINE_WIDTH,
    label="Elastic",
    zorder=3,
)

ax.plot(
    times,
    kinetic_energy,
    color="tab:blue",
    linestyle="-",
    linewidth=LINE_WIDTH,
    label="Kinetic",
    zorder=3,
)

ax.plot(
    times,
    cumulative_damping_energy,
    color="0.45",
    linestyle="-",
    linewidth=LINE_WIDTH,
    label="Damping",
    zorder=2,
)

ax.plot(
    times,
    total_energy,
    color="black",
    linestyle="-",
    linewidth=LINE_WIDTH,
    label="Total",
    zorder=4,
)

ax.axvline(
    loading_time,
    color="0.45",
    linestyle="--",
    linewidth=1.0,
    label="Load removal",
)

ax.set_xlabel(r"Time, $t$")
ax.set_ylabel("Energy")

ax.set_xlim(time_limits)
ax.set_ylim(energy_limits)

ax.set_xticks(time_ticks)
ax.set_yticks(energy_ticks)

style_axis(
    ax,
    x_format="%.1f",
    y_format="%.2f",
)
place_legend_above(ax, ncol=5, anchor_x=0.39)

finish_and_save(
    fig,
    output_directory/"explicit_energy",
)
# ============================================================
# Extract free-vibration part
# ============================================================

free_vibration_mask = ~np.isnan(tau_full)

tau = tau_full[free_vibration_mask]

u_y_numerical = u_y[free_vibration_mask]
u_z_numerical = u_z[free_vibration_mask]

u_y_theory = u_y_theory_full[free_vibration_mask]
u_z_theory = u_z_theory_full[free_vibration_mask]
# ============================================================
# Beam-tip trajectory in the y-z plane
# ============================================================

fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)

ax.plot(
    u_y_numerical,
    u_z_numerical,
    color="tab:orange",
    linestyle="-",
    linewidth=LINE_WIDTH,
    label="Present model",
    zorder=3,
)

ax.plot(
    u_y_theory,
    u_z_theory,
    color="black",
    linestyle="--",
    linewidth=LINE_WIDTH,
    label="Euler Bernoulli",
    zorder=1,
)

ax.set_xlabel(r"Tip displacement, $u_y$")
ax.set_ylabel(r"Tip displacement, $u_z$")

ax.set_xlim(trajectory_x_limits)
ax.set_ylim(trajectory_y_limits)

ax.set_xticks(trajectory_x_ticks)
ax.set_yticks(trajectory_y_ticks)

style_axis(
    ax,
    x_format="%.1f",
    y_format="%.1f",
)
place_legend_above(ax, ncol=2)

finish_and_save(
    fig,
    output_directory/"explicit_tip_trajectory",
)

print("Post-processing finished.")
print("Saved PDF, EPS, and SVG files for:")
print("  explicit_tip_displacement")
print("  explicit_energy")
print("  explicit_tip_trajectory")
