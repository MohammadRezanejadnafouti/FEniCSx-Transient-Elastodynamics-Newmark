import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# File paths
# ============================================================

output_directory = Path("/mnt/e/phd/Dynamic/Implicit_partial_Rayleigh_damping")
results_file = output_directory/"finite_element_results.csv"
runtime_file = output_directory/"runtime_summary.csv"

if not results_file.exists():
    raise FileNotFoundError(f"CSV file not found: {results_file}")

if not runtime_file.exists():
    raise FileNotFoundError(f"Runtime CSV file not found: {runtime_file}")


# ============================================================
# Publication-quality plot appearance
# ============================================================

font_size = 14
label_size = 14
tick_size = 12
legend_size = 12

line_width = 1.2
axis_line_width = 0.8
tick_width = 0.8

time_figure_size = (6.4, 4.0)
trajectory_figure_size = (5.6, 4.8)
# ============================================================
# Common axis limits for implicit and explicit results
# ============================================================

time_limits = (0.0, 2.0)
displacement_limits = (-2.5, 2.5)
energy_limits = (0.0, 0.14)
trajectory_x_limits = (-2.5, 2.5)
trajectory_y_limits = (-1.5, 1.5)

time_ticks = np.arange(0.0, 2.01, 0.25)
displacement_ticks = np.arange(-2.0, 2.01, 1.0)
energy_ticks = np.arange(0.0, 0.141, 0.02)
# Fixed horizontal limits for both implicit and explicit plots

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [
        "Times New Roman",
        "Times",
        "Nimbus Roman",
        "STIXGeneral",
        "DejaVu Serif",
    ],
    "mathtext.fontset": "stix",

    "font.size": font_size,
    "axes.labelsize": label_size,
    "xtick.labelsize": tick_size,
    "ytick.labelsize": tick_size,
    "legend.fontsize": legend_size,

    "axes.linewidth": axis_line_width,

    "xtick.direction": "in",
    "ytick.direction": "in",

    "xtick.top": True,
    "ytick.right": True,

    "xtick.major.width": tick_width,
    "ytick.major.width": tick_width,

    "xtick.major.size": 4,
    "ytick.major.size": 4,

    "legend.frameon": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def format_axis(ax):
    ax.grid(False)

    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(axis_line_width)


def place_legend_above(ax, ncol):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=ncol,
        frameon=False,
        borderaxespad=0.0,
        columnspacing=1.2,
        handlelength=2.2,
    )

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

fig, ax = plt.subplots(figsize=time_figure_size)

ax.plot(
    times,
    u_x,
    color="black",
    linewidth=line_width,
    label=r"$u_x$",
)

ax.plot(
    times,
    u_y,
    color="tab:red",
    linewidth=line_width,
    label=r"$u_y$",
)

ax.plot(
    times,
    u_z,
    color="tab:blue",
    linewidth=line_width,
    label=r"$u_z$",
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

format_axis(ax)
place_legend_above(ax, ncol=4)

fig.tight_layout()

fig.savefig(
    output_directory/"implicit_tip_displacement.pdf",
    bbox_inches="tight",
)

plt.close(fig)

# ============================================================
# Energy versus time
# ============================================================

fig, ax = plt.subplots(figsize=time_figure_size)

ax.plot(
    times,
    elastic_energy,
    color="tab:red",
    linewidth=line_width,
    label="Elastic",
)

ax.plot(
    times,
    kinetic_energy,
    color="tab:blue",
    linewidth=line_width,
    label="Kinetic",
)

ax.plot(
    times,
    cumulative_damping_energy,
    color="0.45",
    linewidth=line_width,
    label="Damping",
)

ax.plot(
    times,
    total_energy,
    color="black",
    linewidth=line_width,
    label="Total",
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

# Energy is non-negative, so the vertical axis starts from zero.
ax.set_xlim(time_limits)
ax.set_ylim(energy_limits)

ax.set_xticks(time_ticks)
ax.set_yticks(energy_ticks)
format_axis(ax)
place_legend_above(ax, ncol=5)

fig.tight_layout()

fig.savefig(
    output_directory/"implicit_energy.pdf",
    bbox_inches="tight",
)

plt.close(fig)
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

fig, ax = plt.subplots(figsize=trajectory_figure_size)

marker_stride = max(1, len(u_y_numerical)//24)

ax.plot(
    u_y_numerical,
    u_z_numerical,
    color="tab:blue",
    linewidth=line_width,
    marker="o",
    markersize=3.5,
    markevery=marker_stride,
    label="Finite-element",
)

ax.plot(
    u_y_theory,
    u_z_theory,
    color="tab:orange",
    linestyle="--",
    linewidth=line_width,
    label="Euler--Bernoulli",
)

ax.scatter(
    u_y_numerical[0],
    u_z_numerical[0],
    color="tab:green",
    marker="x",
    s=70,
    linewidth=1.6,
    label="Load removal",
)

ax.set_xlabel(r"Tip displacement, $u_y$")
ax.set_ylabel(r"Tip displacement, $u_z$")

ax.set_xlim(trajectory_x_limits)
ax.set_ylim(trajectory_y_limits)

ax.set_aspect(
    "equal",
    adjustable="box",
)

format_axis(ax)
place_legend_above(ax, ncol=3)

fig.tight_layout()

fig.savefig(
    output_directory/"implicit_tip_trajectory.pdf",
    bbox_inches="tight",
)

plt.close(fig)