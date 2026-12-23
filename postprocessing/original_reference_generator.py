import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# User inputs
# ============================================================

explicit_directory = Path("/mnt/e/phd/Dynamic/Explicit_partial_Rayleigh_damping")
implicit_directory = Path("/mnt/e/phd/Dynamic/Implicit_partial_Rayleigh_damping")
output_directory = Path("/mnt/e/phd/Dynamic/Explicit_Implicit_comparison")

explicit_file = explicit_directory/"finite_element_results.csv"
implicit_file = implicit_directory/"finite_element_results.csv"

# This must match f_max_value in both main files. The values are body-force
# densities because the weak form contains integral(w dot f) dx.
f_max_value = np.array([0.0,1.0,1.5],dtype=float)

# Common single-mode Euler-Bernoulli benchmark
alpha_1 = 1.875104
number_of_reference_points = 5001
number_of_mode_shape_points = 20001


# ============================================================
# Plot appearance
# ============================================================

font_name = "DejaVu Sans"
font_size = 11
title_size = 13
line_width = 1.7
explicit_color = "#D55E00"
implicit_color = "#0072B2"

plt.rcParams["font.family"] = font_name
plt.rcParams["font.size"] = font_size
plt.rcParams["axes.titlesize"] = title_size
plt.rcParams["axes.labelsize"] = font_size
plt.rcParams["legend.fontsize"] = font_size
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================================================
# CSV readers and checks
# ============================================================

def read_header_and_metadata(path):
    with path.open("r",newline="",encoding="utf-8") as stream:
        reader = csv.reader(stream)
        names = next(reader)
        first_row = next(reader)
    metadata = {name:float(value) for name,value in zip(names,first_row)}
    return names,metadata


def load_columns(path,column_names):
    names,metadata = read_header_and_metadata(path)
    missing = [name for name in column_names if name not in names]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    usecols = tuple(names.index(name) for name in column_names)
    values = np.loadtxt(path,delimiter=",",skiprows=1,usecols=usecols,ndmin=2)
    data = {name:values[:,index] for index,name in enumerate(column_names)}
    return data,metadata


def require_matching_metadata(explicit_metadata,implicit_metadata,names):
    for name in names:
        explicit_value = explicit_metadata[name]
        implicit_value = implicit_metadata[name]
        if not np.isclose(explicit_value,implicit_value,rtol=1e-10,atol=1e-12):
            raise ValueError(f"The two simulations use different {name}: explicit={explicit_value}, implicit={implicit_value}")


def check_time_history(name,data):
    time_values = data["time"]
    if time_values.size < 2:
        raise ValueError(f"{name} contains fewer than two time samples")
    if not np.all(np.isfinite(time_values)) or not np.all(np.diff(time_values) > 0.0):
        raise ValueError(f"{name} time values must be finite and strictly increasing")
    if not np.all(np.isfinite(data["u_y"])) or not np.all(np.isfinite(data["u_z"])):
        raise ValueError(f"{name} displacement values contain NaN or infinity")


def integrate(values,coordinates):
    if hasattr(np,"trapezoid"):
        return np.trapezoid(values,coordinates)
    return np.trapz(values,coordinates)


# ============================================================
# Common analytical reference
# ============================================================

def common_euler_bernoulli_reference(tau,metadata):
    length = metadata["length"]
    width = metadata["width"]
    thickness = metadata["thickness"]
    E_value = metadata["E"]
    rho_value = metadata["rho"]
    eta_M_value = metadata["eta_M"]
    loading_time = metadata["loading_time"]

    area = width*thickness
    I_y = width*thickness**3/12.0
    I_z = thickness*width**3/12.0
    omega_y = alpha_1**2*np.sqrt(E_value*I_y/(rho_value*area*length**4))
    omega_z = alpha_1**2*np.sqrt(E_value*I_z/(rho_value*area*length**4))

    x = np.linspace(0.0,length,number_of_mode_shape_points)
    xi = alpha_1*x/length
    sigma_1 = (np.cosh(alpha_1)+np.cos(alpha_1))/(np.sinh(alpha_1)+np.sin(alpha_1))
    mode_shape = np.cosh(xi)-np.cos(xi)-sigma_1*(np.sinh(xi)-np.sin(xi))
    mode_shape = mode_shape/mode_shape[-1]
    integral_phi = integrate(mode_shape,x)
    integral_phi_squared = integrate(mode_shape**2,x)
    modal_mass = rho_value*area*integral_phi_squared

    def response_after_release(omega,force_density):
        decay = 0.5*eta_M_value
        if decay >= omega:
            raise ValueError("The common Euler-Bernoulli benchmark requires underdamped motion")
        omega_d = np.sqrt(omega**2-decay**2)
        generalized_force = force_density*area*integral_phi
        forcing_slope = generalized_force/(modal_mass*loading_time)
        particular_slope = forcing_slope/omega**2
        particular_intercept = -eta_M_value*forcing_slope/omega**4
        homogeneous_cosine = -particular_intercept
        homogeneous_sine = (decay*homogeneous_cosine-particular_slope)/omega_d
        exponential_at_release = np.exp(-decay*loading_time)
        cosine_at_release = np.cos(omega_d*loading_time)
        sine_at_release = np.sin(omega_d*loading_time)
        displacement_at_release = exponential_at_release*(homogeneous_cosine*cosine_at_release+homogeneous_sine*sine_at_release)+particular_slope*loading_time+particular_intercept
        velocity_at_release = exponential_at_release*((-decay*homogeneous_cosine+omega_d*homogeneous_sine)*cosine_at_release+(-decay*homogeneous_sine-omega_d*homogeneous_cosine)*sine_at_release)+particular_slope
        response = np.exp(-decay*tau)*(displacement_at_release*np.cos(omega_d*tau)+(velocity_at_release+decay*displacement_at_release)*np.sin(omega_d*tau)/omega_d)
        return response,displacement_at_release,velocity_at_release

    u_y_reference,u_y_release_reference,v_y_release_reference = response_after_release(omega_z,f_max_value[1])
    u_z_reference,u_z_release_reference,v_z_release_reference = response_after_release(omega_y,f_max_value[2])
    reference_information = {"omega_y":omega_y,"omega_z":omega_z,"orbit_period":2.0*np.pi/omega_z,"u_y_release":u_y_release_reference,"u_z_release":u_z_release_reference,"v_y_release":v_y_release_reference,"v_z_release":v_z_release_reference}
    return u_y_reference,u_z_reference,reference_information


# ============================================================
# Error metrics
# ============================================================

def calculate_metrics(method,scope,tau,error,reference_radius):
    if tau.size < 2:
        raise ValueError(f"Not enough samples for {method}, {scope}")
    duration = tau[-1]-tau[0]
    if duration <= 0.0:
        raise ValueError(f"Non-positive time interval for {method}, {scope}")
    rmse = np.sqrt(integrate(error**2,tau)/duration)
    mae = integrate(np.abs(error),tau)/duration
    p95 = np.percentile(error,95.0)
    maximum = np.max(error)
    reference_rms_radius = np.sqrt(integrate(reference_radius**2,tau)/duration)
    if reference_rms_radius <= np.finfo(float).eps:
        raise ValueError(f"Reference RMS radius is zero for {scope}")
    return {"method":method,"scope":scope,"tau_start_seconds":tau[0],"tau_end_seconds":tau[-1],"n_points":tau.size,"rmse_2d":rmse,"mae_2d":mae,"p95_2d":p95,"max_2d":maximum,"reference_rms_radius":reference_rms_radius,"nrmse_percent":100.0*rmse/reference_rms_radius,"nmae_percent":100.0*mae/reference_rms_radius,"p95_percent":100.0*p95/reference_rms_radius,"max_percent":100.0*maximum/reference_rms_radius}


def metric_rows_for_method(method,tau,error,reference_radius,orbit_period):
    rows = [calculate_metrics(method,"overall",tau,error,reference_radius)]
    tolerance = 10.0*np.finfo(float).eps*max(1.0,tau[-1])
    number_of_complete_cycles = int(np.floor((tau[-1]+tolerance)/orbit_period))

    def add_segment(scope,start,end):
        number_of_points = max(2,int(np.ceil((end-start)/(tau[1]-tau[0])))+1)
        segment_tau = np.linspace(start,end,number_of_points)
        segment_error = np.interp(segment_tau,tau,error)
        segment_reference_radius = np.interp(segment_tau,tau,reference_radius)
        rows.append(calculate_metrics(method,scope,segment_tau,segment_error,segment_reference_radius))

    for cycle_index in range(number_of_complete_cycles):
        start = cycle_index*orbit_period
        end = (cycle_index+1)*orbit_period
        add_segment(f"cycle_{cycle_index+1}",start,end)

    partial_start = number_of_complete_cycles*orbit_period
    if tau[-1]-partial_start > tolerance:
        add_segment("partial_cycle",partial_start,tau[-1])

    return rows


def save_metrics(path,rows):
    fieldnames = ["method","scope","tau_start_seconds","tau_end_seconds","n_points","rmse_2d","mae_2d","p95_2d","max_2d","reference_rms_radius","nrmse_percent","nmae_percent","p95_percent","max_percent"]
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Read and align both simulations
# ============================================================

output_directory.mkdir(parents=True,exist_ok=True)

for required_file in (explicit_file,implicit_file):
    if not required_file.exists():
        raise FileNotFoundError(f"CSV file not found: {required_file}")

required_columns = ("time","u_y","u_z")
print("Reading the Explicit CSV columns needed for comparison ...",flush=True)
explicit_data,explicit_metadata = load_columns(explicit_file,required_columns)
print("Reading the Implicit CSV columns needed for comparison ...",flush=True)
implicit_data,implicit_metadata = load_columns(implicit_file,required_columns)

check_time_history("Explicit data",explicit_data)
check_time_history("Implicit data",implicit_data)

matching_fields = ("length","width","thickness","E","rho","nu","eta_M","eta_K","loading_time","release_time","omega_y","omega_z")
require_matching_metadata(explicit_metadata,implicit_metadata,matching_fields)

if not np.isclose(explicit_metadata["eta_K"],0.0,rtol=0.0,atol=1e-15):
    raise ValueError("This common benchmark currently assumes eta_K = 0")

release_time = implicit_metadata["release_time"]
comparison_end_time = min(explicit_data["time"][-1],implicit_data["time"][-1])

if release_time < max(explicit_data["time"][0],implicit_data["time"][0]) or comparison_end_time <= release_time:
    raise ValueError("The two files do not contain a common free-vibration interval")

tau = np.linspace(0.0,comparison_end_time-release_time,number_of_reference_points)
common_time = release_time+tau

u_y_explicit = np.interp(common_time,explicit_data["time"],explicit_data["u_y"])
u_z_explicit = np.interp(common_time,explicit_data["time"],explicit_data["u_z"])
u_y_implicit = np.interp(common_time,implicit_data["time"],implicit_data["u_y"])
u_z_implicit = np.interp(common_time,implicit_data["time"],implicit_data["u_z"])

u_y_reference,u_z_reference,reference_information = common_euler_bernoulli_reference(tau,implicit_metadata)

if not np.all(np.isfinite(u_y_reference)) or not np.all(np.isfinite(u_z_reference)):
    raise ValueError("The common reference contains NaN or infinity")

if not np.isclose(reference_information["omega_y"],implicit_metadata["omega_y"],rtol=1e-10,atol=1e-12) or not np.isclose(reference_information["omega_z"],implicit_metadata["omega_z"],rtol=1e-10,atol=1e-12):
    raise ValueError("The analytical frequencies do not match the frequencies stored in the simulations")

reference_radius = np.sqrt(u_y_reference**2+u_z_reference**2)
reference_rms_radius = np.sqrt(integrate(reference_radius**2,tau)/(tau[-1]-tau[0]))
explicit_error = np.sqrt((u_y_explicit-u_y_reference)**2+(u_z_explicit-u_z_reference)**2)
implicit_error = np.sqrt((u_y_implicit-u_y_reference)**2+(u_z_implicit-u_z_reference)**2)

reference_table = np.column_stack((common_time,tau,u_y_reference,u_z_reference))
np.savetxt(output_directory/"reference_orbit.csv",reference_table,delimiter=",",header="time,tau,u_y_ref,u_z_ref",comments="",fmt="%.16e")

metric_rows = metric_rows_for_method("Explicit",tau,explicit_error,reference_radius,reference_information["orbit_period"])
metric_rows.extend(metric_rows_for_method("Implicit",tau,implicit_error,reference_radius,reference_information["orbit_period"]))
save_metrics(output_directory/"orbit_metrics.csv",metric_rows)


# ============================================================
# Error history
# ============================================================

fig,ax = plt.subplots(figsize=(9,5))
ax.plot(tau,100.0*explicit_error/reference_rms_radius,color=explicit_color,linewidth=line_width,label="Explicit")
ax.plot(tau,100.0*implicit_error/reference_rms_radius,color=implicit_color,linewidth=line_width,label="Implicit")
ax.set_xlabel("Time after load removal")
ax.set_ylabel("2D tip-position error / reference RMS radius (%)")
ax.set_title("Tip-orbit error relative to the common Euler-Bernoulli benchmark")
ax.grid(True,alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(output_directory/"orbit_error_history.pdf",bbox_inches="tight")
plt.close(fig)


# ============================================================
# Error by orbit cycle
# ============================================================

explicit_cycle_rows = [row for row in metric_rows if row["method"] == "Explicit" and row["scope"] != "overall"]
implicit_cycle_rows = [row for row in metric_rows if row["method"] == "Implicit" and row["scope"] != "overall"]

if [row["scope"] for row in explicit_cycle_rows] != [row["scope"] for row in implicit_cycle_rows]:
    raise RuntimeError("Explicit and Implicit cycle scopes are inconsistent")

cycle_labels = [row["scope"].replace("cycle_","Cycle ").replace("partial_cycle","Partial") for row in explicit_cycle_rows]
cycle_positions = np.arange(len(cycle_labels),dtype=float)
bar_width = 0.36

fig,ax = plt.subplots(figsize=(8,5))
explicit_bars = ax.bar(cycle_positions-0.5*bar_width,[row["nrmse_percent"] for row in explicit_cycle_rows],width=bar_width,color=explicit_color,label="Explicit")
implicit_bars = ax.bar(cycle_positions+0.5*bar_width,[row["nrmse_percent"] for row in implicit_cycle_rows],width=bar_width,color=implicit_color,label="Implicit")
ax.set_xticks(cycle_positions,cycle_labels)
ax.set_xlabel("Orbit segment")
ax.set_ylabel("2D NRMSE (%)")
ax.set_title("Tip-orbit error by cycle")
ax.grid(True,axis="y",alpha=0.3)
ax.legend()
ax.bar_label(explicit_bars,fmt="%.2f",padding=3,fontsize=9)
ax.bar_label(implicit_bars,fmt="%.2f",padding=3,fontsize=9)
fig.tight_layout()
fig.savefig(output_directory/"orbit_error_per_cycle.pdf",bbox_inches="tight")
plt.close(fig)


# ============================================================
# Overall numerical metrics
# ============================================================

explicit_overall = next(row for row in metric_rows if row["method"] == "Explicit" and row["scope"] == "overall")
implicit_overall = next(row for row in metric_rows if row["method"] == "Implicit" and row["scope"] == "overall")
metric_names = ("NRMSE","NMAE","P95","Maximum")
metric_columns = ("nrmse_percent","nmae_percent","p95_percent","max_percent")
metric_positions = np.arange(len(metric_names),dtype=float)

fig,ax = plt.subplots(figsize=(8,5))
explicit_bars = ax.bar(metric_positions-0.5*bar_width,[explicit_overall[name] for name in metric_columns],width=bar_width,color=explicit_color,label="Explicit")
implicit_bars = ax.bar(metric_positions+0.5*bar_width,[implicit_overall[name] for name in metric_columns],width=bar_width,color=implicit_color,label="Implicit")
ax.set_xticks(metric_positions,metric_names)
ax.set_ylabel("Error relative to reference RMS radius (%)")
ax.set_title("Overall tip-orbit error metrics")
ax.grid(True,axis="y",alpha=0.3)
ax.legend()
ax.bar_label(explicit_bars,fmt="%.2f",padding=3,fontsize=9)
ax.bar_label(implicit_bars,fmt="%.2f",padding=3,fontsize=9)
fig.tight_layout()
fig.savefig(output_directory/"orbit_metrics.pdf",bbox_inches="tight")
plt.close(fig)


# ============================================================
# Text summary
# ============================================================

print("Common reference: damped single-mode Euler-Bernoulli beam under the same linear ramp load")
print("Reference release state: u_y =",reference_information["u_y_release"],", u_z =",reference_information["u_z_release"])
print("Reference release state: v_y =",reference_information["v_y_release"],", v_z =",reference_information["v_z_release"])
print("Orbit period =",reference_information["orbit_period"],"seconds")
print("Complete cycles =",sum(row["scope"].startswith("cycle_") for row in explicit_cycle_rows))
print("Explicit overall 2D NRMSE =",explicit_overall["nrmse_percent"],"percent")
print("Implicit overall 2D NRMSE =",implicit_overall["nrmse_percent"],"percent")
print("Comparison outputs saved in:",output_directory)
