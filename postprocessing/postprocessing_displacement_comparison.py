import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


# ============================================================
# File paths
# ============================================================

explicit_directory = Path("/mnt/e/phd/Dynamic/Explicit_partial_Rayleigh_damping")
implicit_directory = Path("/mnt/e/phd/Dynamic/Implicit_partial_Rayleigh_damping")
comparison_directory = Path("/mnt/e/phd/Dynamic/Explicit_Implicit_comparison")

explicit_file = explicit_directory / "finite_element_results.csv"
implicit_file = implicit_directory / "finite_element_results.csv"
reference_file = comparison_directory / "reference_orbit.csv"

comparison_stem = comparison_directory / "displacement_comparison"
metrics_file = comparison_directory / "displacement_metrics.csv"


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

# Two vertically stacked axes, each with a 4:3 box aspect.
COMPARISON_FIGSIZE = (6.4, 9.2)

reference_color = "black"
explicit_color = "tab:orange"
implicit_color = "tab:blue"

# Common limits
tau_limits = (0.0, 1.8)
u_y_limits = (-2.5, 2.5)
u_z_limits = (-1.5, 1.5)

tau_ticks = np.arange(0.0, 1.81, 0.3)
u_y_ticks = np.arange(-2.0, 2.01, 1.0)
u_z_ticks = np.arange(-1.0, 1.01, 0.5)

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
    "legend.borderaxespad": 0.0,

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


def save_figure(fig, stem):
    for suffix in (".pdf", ".eps", ".svg"):
        fig.savefig(
            Path(stem).with_suffix(suffix)
        )


# ============================================================
# Read only selected columns from the large FEM CSV files
# ============================================================

def load_selected_columns(file_path, column_names):
    with file_path.open("r", encoding="utf-8") as file:
        header = file.readline().strip().split(",")

    missing_columns = [name for name in column_names if name not in header]

    if missing_columns:
        raise ValueError(f"Missing columns in {file_path}: {missing_columns}")

    column_indices = tuple(header.index(name) for name in column_names)
    values = np.loadtxt(
        file_path,
        delimiter=",",
        skiprows=1,
        usecols=column_indices,
        ndmin=2,
    )

    return {name: values[:, index] for index, name in enumerate(column_names)}


# ============================================================
# Numerical integration
# ============================================================

def integrate(values, tau):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(values, tau)
    return np.trapz(values, tau)


# ============================================================
# NRMSE calculations
# ============================================================

def calculate_nrmse_1d(numerical, reference, tau):
    numerator = integrate((numerical - reference) ** 2, tau)
    denominator = integrate(reference ** 2, tau)

    if denominator <= np.finfo(float).eps:
        raise ValueError("The reference response has zero magnitude")

    return 100.0 * np.sqrt(numerator / denominator)


def calculate_nrmse_2d(u_y_numerical, u_z_numerical, u_y_reference, u_z_reference, tau):
    error_squared = (u_y_numerical - u_y_reference) ** 2 + (u_z_numerical - u_z_reference) ** 2
    reference_squared = u_y_reference ** 2 + u_z_reference ** 2

    numerator = integrate(error_squared, tau)
    denominator = integrate(reference_squared, tau)

    if denominator <= np.finfo(float).eps:
        raise ValueError("The two-dimensional reference response has zero magnitude")

    return 100.0 * np.sqrt(numerator / denominator)


# ============================================================
# Check input files
# ============================================================

comparison_directory.mkdir(parents=True, exist_ok=True)

for required_file in (explicit_file, implicit_file, reference_file):
    if not required_file.exists():
        raise FileNotFoundError(f"Required file not found: {required_file}")


# ============================================================
# Read Explicit and Implicit results
# ============================================================

required_columns = ("time", "u_y", "u_z")

print("Reading Explicit results ...", flush=True)
explicit_data = load_selected_columns(explicit_file, required_columns)

print("Reading Implicit results ...", flush=True)
implicit_data = load_selected_columns(implicit_file, required_columns)


# ============================================================
# Read the common reference
# ============================================================

reference_data = np.genfromtxt(reference_file, delimiter=",", names=True, encoding="utf-8")

reference_time = reference_data["time"]
tau = reference_data["tau"]
u_y_reference = reference_data["u_y_ref"]
u_z_reference = reference_data["u_z_ref"]


# ============================================================
# Basic checks
# ============================================================

if not np.all(np.diff(reference_time) > 0.0):
    raise ValueError("Reference time values must be strictly increasing")

if not np.all(np.diff(explicit_data["time"]) > 0.0):
    raise ValueError("Explicit time values must be strictly increasing")

if not np.all(np.diff(implicit_data["time"]) > 0.0):
    raise ValueError("Implicit time values must be strictly increasing")

common_start_time = max(explicit_data["time"][0], implicit_data["time"][0])
common_end_time = min(explicit_data["time"][-1], implicit_data["time"][-1])

if reference_time[0] < common_start_time or reference_time[-1] > common_end_time:
    raise ValueError("The reference time interval is outside the common FEM time interval")


# ============================================================
# Interpolate both FEM results onto the reference time grid
# ============================================================

u_y_explicit = np.interp(reference_time, explicit_data["time"], explicit_data["u_y"])
u_z_explicit = np.interp(reference_time, explicit_data["time"], explicit_data["u_z"])

u_y_implicit = np.interp(reference_time, implicit_data["time"], implicit_data["u_y"])
u_z_implicit = np.interp(reference_time, implicit_data["time"], implicit_data["u_z"])


# ============================================================
# Calculate NRMSE values
# ============================================================

nrmse_y_explicit = calculate_nrmse_1d(u_y_explicit, u_y_reference, tau)
nrmse_z_explicit = calculate_nrmse_1d(u_z_explicit, u_z_reference, tau)
nrmse_yz_explicit = calculate_nrmse_2d(
    u_y_explicit, u_z_explicit, u_y_reference, u_z_reference, tau
)

nrmse_y_implicit = calculate_nrmse_1d(u_y_implicit, u_y_reference, tau)
nrmse_z_implicit = calculate_nrmse_1d(u_z_implicit, u_z_reference, tau)
nrmse_yz_implicit = calculate_nrmse_2d(
    u_y_implicit, u_z_implicit, u_y_reference, u_z_reference, tau
)


# ============================================================
# Save displacement metrics
# ============================================================

with metrics_file.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["method", "nrmse_y_percent", "nrmse_z_percent", "nrmse_yz_percent"])
    writer.writerow(["Explicit", nrmse_y_explicit, nrmse_z_explicit, nrmse_yz_explicit])
    writer.writerow(["Implicit", nrmse_y_implicit, nrmse_z_implicit, nrmse_yz_implicit])


# ============================================================
# Plot displacement comparison
# ============================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=COMPARISON_FIGSIZE,
    sharex=True,
)

axes[0].plot(
    tau,
    u_y_reference,
    color=reference_color,
    linestyle="--",
    linewidth=LINE_WIDTH,
    label="Euler Bernoulli",
    zorder=3,
)
axes[0].plot(
    tau,
    u_y_explicit,
    color=explicit_color,
    linestyle="-",
    linewidth=LINE_WIDTH,
    label="Explicit FEM",
    zorder=2,
)
axes[0].plot(
    tau,
    u_y_implicit,
    color=implicit_color,
    linestyle=(0, (5.0, 1.5, 1.0, 1.5)),
    linewidth=LINE_WIDTH + 0.2,
    dash_capstyle="butt",
    label="Implicit FEM",
    zorder=4,
)

axes[0].set_ylabel(r"Tip displacement, $u_y$")
axes[0].set_xlim(tau_limits)
axes[0].set_ylim(u_y_limits)
axes[0].set_yticks(u_y_ticks)
style_axis(
    axes[0],
    y_format="%.1f",
)

axes[1].plot(
    tau,
    u_z_reference,
    color=reference_color,
    linestyle="--",
    linewidth=LINE_WIDTH,
    label="Euler Bernoulli",
    zorder=3,
)
axes[1].plot(
    tau,
    u_z_explicit,
    color=explicit_color,
    linestyle="-",
    linewidth=LINE_WIDTH,
    label="Explicit FEM",
    zorder=2,
)
axes[1].plot(
    tau,
    u_z_implicit,
    color=implicit_color,
    linestyle=(0, (5.0, 1.5, 1.0, 1.5)),
    linewidth=LINE_WIDTH + 0.2,
    dash_capstyle="butt",
    label="Implicit FEM",
    zorder=4,
)

axes[1].set_xlabel(r"Time after load removal, $\tau$")
axes[1].set_ylabel(r"Tip displacement, $u_z$")
axes[1].set_xlim(tau_limits)
axes[1].set_ylim(u_z_limits)
axes[1].set_xticks(tau_ticks)
axes[1].set_yticks(u_z_ticks)
style_axis(
    axes[1],
    x_format="%.1f",
    y_format="%.1f",
)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(0.57, 0.91),
    ncol=3,
    frameon=False,
    handlelength=1.6,
    handletextpad=0.3,
    columnspacing=0.6,
    borderaxespad=0.0,
)

fig.subplots_adjust(
    left=0.20,
    right=0.94,
    bottom=0.09,
    top=0.90,
    hspace=0.18,
)

save_figure(
    fig,
    comparison_stem,
)
plt.close(fig)


# ============================================================
# Print results
# ============================================================

print()
print("Explicit:")
print(f"NRMSE_y  = {nrmse_y_explicit:.6f} %")
print(f"NRMSE_z  = {nrmse_z_explicit:.6f} %")
print(f"NRMSE_yz = {nrmse_yz_explicit:.6f} %")

print()
print("Implicit:")
print(f"NRMSE_y  = {nrmse_y_implicit:.6f} %")
print(f"NRMSE_z  = {nrmse_z_implicit:.6f} %")
print(f"NRMSE_yz = {nrmse_yz_implicit:.6f} %")

print()
print("Displacement comparison saved as PDF, EPS, and SVG:")
for suffix in (".pdf", ".eps", ".svg"):
    print(comparison_stem.with_suffix(suffix))
print("Displacement metrics saved to:", metrics_file)
