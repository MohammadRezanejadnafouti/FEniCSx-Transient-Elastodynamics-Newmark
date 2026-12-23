import numpy as np 
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import fem , mesh
from dolfinx.mesh import create_box , CellType
from pathlib import Path
import dolfinx.fem.petsc
import time


# Beam Geometry
length = 8.0
width = 0.1
thickness = 0.2

# Mesh
number_of_elements_x = 16
number_of_elements_y = 2
number_of_elements_z = 2
element_degree = 2

# Material properties
E_value = 21e4
nu_value = 0.3
ro_value = 7.8e-3

# Time integration
total_time = 2.0
number_of_step = 400
beta = 0.25
gamma = 0.5

# Rayleigh damping
eta_M_val = 1e-4
eta_K_val = 0.0

# Loading
loading_time = 0.2
f_max_value = [0.0,1.0,1.5]

# Theoretical model
alpha_1 = 1.875104

# Output
output_directory = Path("/mnt/e/phd/Dynamic/Implicit_partial_Rayleigh_damping")
output_file = output_directory/"finite_element_results.csv"
runtime_file = output_directory/"runtime_summary.csv"

program_start = time.perf_counter()
dt_value = total_time / number_of_step 

mesh_elements = [number_of_elements_x,number_of_elements_y,number_of_elements_z]
f_max = np.array(f_max_value,dtype=PETSc.ScalarType)

domain = create_box(MPI.COMM_WORLD,[[0,-width/2,-thickness/2],[length,width/2,thickness/2]],mesh_elements,CellType.hexahedron)

# Beam Property
E = fem.Constant(domain,PETSc.ScalarType(E_value))
nu = fem.Constant(domain,PETSc.ScalarType(nu_value))
ro = fem.Constant(domain,PETSc.ScalarType(ro_value))
lamda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
mu = E / (2.0 * (1.0 + nu))

gdim = domain.geometry.dim
tdim = domain.topology.dim
fdim = tdim - 1
dx = ufl.Measure('dx', domain=domain)
ds = ufl.Measure("ds", domain=domain)

V = fem.functionspace(domain,("Lagrange",element_degree,(gdim,)))

def epsilon(u):
    return ufl.sym(ufl.grad(u))
def sigma(u):
    return lamda * ufl.tr(epsilon(u)) * ufl.Identity(gdim) + 2 * mu * epsilon(u)

# B.C
zero_vec = np.zeros(gdim, dtype=PETSc.ScalarType)
def fixed_left(x):
    return np.isclose(x[0], 0.0)
fixed_facet = mesh.locate_entities_boundary(domain, fdim, fixed_left)
fixed_dofs = fem.locate_dofs_topological(V, fdim, fixed_facet)
bc_fixed = fem.dirichletbc(zero_vec, fixed_dofs, V)
bcs = [bc_fixed]


# Weak Form
eta_M = fem.Constant(domain, PETSc.ScalarType(eta_M_val))
eta_K = fem.Constant(domain, PETSc.ScalarType(eta_K_val))
f = fem.Constant(domain, np.zeros(gdim, dtype=PETSc.ScalarType))#[N/m^3] # equal to ro * f [kg/m^3]*[m/s^2]     in weak form 
t_bar = fem.Constant(domain, np.zeros(gdim, dtype=PETSc.ScalarType)) #traction t_bar 

def mass_matrix(w,a):
    return ro * ufl.dot(w, a) * dx
def damping_matrix(w,v):
    return eta_M  * ro * ufl.dot(w, v) * dx + eta_K * ufl.inner(epsilon(w), sigma(v)) * dx
def stiffness_matrix(w,u):
    return ufl.inner(epsilon(w), sigma(u)) * dx
def volumetric_force(w,f_input): # ro * ufl.inner(w ,f) * dx in weak form
    return ufl.dot(w ,f_input) * dx
def external_force(w,t_bar_input):
    return ufl.dot(w ,t_bar_input) * ds  

u_old = fem.Function(V, name="old_displacement")
v_old = fem.Function(V, name="old_velocity")
a_old = fem.Function(V, name="old_acceleration")

u_new = fem.Function(V, name="new_displacement")
v_new = fem.Function(V, name="new_velocity")
a_new = fem.Function(V, name="new_acceleration")

# Implicit setup
implicit_method_start = time.perf_counter()
dt = fem.Constant(domain,  PETSc.ScalarType(dt_value))

coff_1 = 1/ (beta * dt ** 2)
coff_2 = gamma / (beta * dt)
coff_3 = 1 / (beta * dt)
coff_4 = 1 / (2 * beta) - 1
coff_5 = gamma/beta - 1
coff_6 = dt * (gamma/(2*beta) - 1)

u_trial = ufl.TrialFunction(V)
w_test = ufl.TestFunction(V)

F = volumetric_force(w_test, f)+ external_force(w_test, t_bar)

K_eff = coff_1 * mass_matrix(w_test,u_trial) + coff_2 * damping_matrix(w_test,u_trial) + stiffness_matrix(w_test,u_trial)
F_eff = (F 
        + mass_matrix(w_test,coff_1 * u_old + coff_3 * v_old + coff_4 * a_old) 
        + damping_matrix(w_test,coff_2 * u_old + coff_5 * v_old + coff_6 * a_old))

problem = fem.petsc.LinearProblem(
    K_eff,
    F_eff,
    u = u_new,
    bcs = bcs,
    petsc_options_prefix="newmark",
    petsc_options={
        "ksp_type": "preonly",
        "pc_type": "lu"})

a_new_ufl = coff_1 * (u_new - u_old) - coff_3 * v_old - coff_4 * a_old
v_new_ufl = coff_2 * (u_new - u_old) - coff_5 * v_old - coff_6 * a_old

a_update = fem.Expression(a_new_ufl, V.element.interpolation_points)
v_update = fem.Expression(v_new_ufl, V.element.interpolation_points)
#--
a_release_trial = ufl.TrialFunction(V)
M_release = mass_matrix(w_test,a_release_trial)
R_release = -damping_matrix(w_test,v_new)-stiffness_matrix(w_test,u_new)
release_acceleration_problem = fem.petsc.LinearProblem(M_release,R_release,u=a_new,bcs=bcs,petsc_options_prefix="release_acceleration",petsc_options={"ksp_type":"preonly","pc_type":"lu"})
#--
# Energy 
elastic_energy_form = fem.form(0.5 * stiffness_matrix(u_new, u_new))
kinetic_energy_form = fem.form(0.5 * mass_matrix(v_new, v_new))
damping_power_form = fem.form(damping_matrix(v_new, v_new))


times = np.linspace(0,total_time,number_of_step+1)
#--
release_index = int(np.argmin(np.abs(times-loading_time)))

if not np.isclose(times[release_index],loading_time,rtol=0.0,atol=1e-12):
    raise ValueError("loading_time is not located exactly on the implicit time grid")
#--
tip_displacement = np.zeros((number_of_step+1, gdim))
########## Tip Trajectory ########## 
tip_velocity = np.zeros((number_of_step + 1, gdim))
########## Tip Trajectory ########## 

energies = np.zeros((number_of_step + 1, 3))

def beam_tip(x):
    return ((np.isclose(x[0], length)) & np.isclose(x[1], 0) & np.isclose(x[2], 0))

block_tip = fem.locate_dofs_geometrical(V, beam_tip)[0]
block_size = V.dofmap.index_map_bs
tip_dofs = np.arange(block_tip * block_size , (block_tip + 1) * block_size )
  
implicit_loop_start = time.perf_counter()

for n in range(number_of_step):
    t_new = times[n + 1]
    
    if t_new <= loading_time:
        load_factor = t_new / loading_time
    else:
        load_factor = 0
    f.value[:] = f_max * load_factor
    
    # Solve    
    problem.solve()
    u_new.x.scatter_forward()
    
    a_new.interpolate(a_update)
    v_new.interpolate(v_update)
    a_new.x.scatter_forward()
    v_new.x.scatter_forward()
    #--
    if n+1 == release_index:
        f.value[:] = 0.0
        release_acceleration_problem.solve()
        a_new.x.scatter_forward()
    #--
    # Store tip displacement
    tip_displacement[n + 1 , :] = u_new.x.array[tip_dofs]
    
########## Tip Trajectory ##########
# Store tip velocity     
    tip_velocity[n + 1, :] = (v_new.x.array[tip_dofs])
########## Tip Trajectory ########## 
    
    # Assemble local energy contributions
    elastic_local = fem.assemble_scalar(elastic_energy_form)
    kinetic_local = fem.assemble_scalar(kinetic_energy_form)
    damping_power_local = fem.assemble_scalar(damping_power_form)

    # Sum contributions from all MPI processes
    elastic_energy = domain.comm.allreduce(elastic_local,op=MPI.SUM,)
    kinetic_energy = domain.comm.allreduce(kinetic_local,op=MPI.SUM,)
    damping_power = domain.comm.allreduce(damping_power_local,op=MPI.SUM,)

    # Store energies
    energies[n + 1, 0] = np.real(elastic_energy)
    energies[n + 1, 1] = np.real(kinetic_energy)
    energies[n + 1, 2] = (energies[n, 2]+ dt_value * np.real(damping_power))
        
    # Next Step
    u_old.x.array[:] = u_new.x.array
    v_old.x.array[:] = v_new.x.array
    a_old.x.array[:] = a_new.x.array
    
    u_old.x.scatter_forward()
    v_old.x.scatter_forward()
    a_old.x.scatter_forward()
implicit_loop_time = time.perf_counter()-implicit_loop_start
implicit_method_time = time.perf_counter()-implicit_method_start
total_energy = (energies[:, 0]+ energies[:, 1]+ energies[:, 2])
print(f"Implicit loop runtime = {implicit_loop_time:.6f} seconds")
print(f"Implicit average per step = {implicit_loop_time/number_of_step:.6e} seconds")
print(f"Implicit method runtime = {implicit_method_time:.6f} seconds")

########## Tip Trajectory ########## 
# -------------------------------------------
# Theoretical first bending frequencies
# -------------------------------------------

cross_section_area = width * thickness

I_y = width * thickness**3 / 12.0
I_z = thickness * width**3 / 12.0


omega_y = (alpha_1**2* np.sqrt(E_value* I_y/ (ro_value* cross_section_area* length**4)))
omega_z = (alpha_1**2* np.sqrt(  E_value * I_z / (ro_value  * cross_section_area * length**4)))

frequency_y = omega_y / (2.0 * np.pi)
frequency_z = omega_z / (2.0 * np.pi)

period_y = 2.0 * np.pi / omega_y
period_z = 2.0 * np.pi / omega_z


# -------------------------------------------
# Beginning of free vibration
# -------------------------------------------
free_times = times[release_index:]

tau = (free_times- times[release_index])
u_y_release = tip_displacement[release_index,1]
u_z_release = tip_displacement[ release_index,2]
v_y_release = tip_velocity[ release_index, 1]
v_z_release = tip_velocity[release_index, 2]
u_y_theory = ( u_y_release * np.cos(omega_z * tau)+(v_y_release/ omega_z)* np.sin(omega_z * tau))
u_z_theory = (u_z_release* np.cos(omega_y * tau)+(  v_z_release / omega_y)* np.sin(omega_y * tau))

# Convert theoretical arrays to the same length as times

release_time = times[release_index]
frequency_ratio = omega_y/omega_z

tau_full = np.full(times.shape,np.nan,dtype=float)
u_y_theory_full = np.full(times.shape,np.nan,dtype=float)
u_z_theory_full = np.full(times.shape,np.nan,dtype=float)

tau_full[release_index:] = tau
u_y_theory_full[release_index:] = u_y_theory
u_z_theory_full[release_index:] = u_z_theory
# ============================================================
# Save all results in one CSV file
# ============================================================

output_directory.mkdir(parents=True,exist_ok=True)

constant_column = lambda value: np.full(times.shape,float(value),dtype=float)

results_table = np.column_stack((times,tip_displacement[:,0],tip_displacement[:,1],tip_displacement[:,2],tip_velocity[:,0],tip_velocity[:,1],tip_velocity[:,2],energies[:,0],energies[:,1],energies[:,2],total_energy,tau_full,u_y_theory_full,u_z_theory_full,constant_column(omega_y),constant_column(omega_z),constant_column(frequency_y),constant_column(frequency_z),constant_column(period_y),constant_column(period_z),constant_column(frequency_ratio),constant_column(release_index),constant_column(release_time),constant_column(loading_time),constant_column(length),constant_column(width),constant_column(thickness),constant_column(E_value),constant_column(ro_value),constant_column(nu_value),constant_column(eta_M_val),constant_column(eta_K_val),constant_column(beta),constant_column(gamma),constant_column(dt_value)))

header = "time,u_x,u_y,u_z,v_x,v_y,v_z,elastic_energy,kinetic_energy,cumulative_damping_energy,total_energy,tau,u_y_theory,u_z_theory,omega_y,omega_z,frequency_y,frequency_z,period_y,period_z,frequency_ratio,release_index,release_time,loading_time,length,width,thickness,E,rho,nu,eta_M,eta_K,beta,gamma,dt"

if domain.comm.rank == 0:
    np.savetxt(output_file,results_table,delimiter=",",header=header,comments="",fmt="%.16e")
    print("Results saved to:",output_file)
    
program_time = time.perf_counter()-program_start
average_per_step = implicit_loop_time/number_of_step

runtime_table = np.array([[program_time,implicit_method_time,implicit_loop_time,average_per_step]],dtype=float)
runtime_header = "program_runtime_seconds,method_runtime_seconds,loop_runtime_seconds,average_per_step_seconds"

if domain.comm.rank == 0:
    np.savetxt(runtime_file,runtime_table,delimiter=",",header=runtime_header,comments="",fmt="%.16e")
    print("Runtime summary saved to:",runtime_file)

program_minutes,program_seconds = divmod(program_time,60.0)

print(f"Implicit program runtime = {int(program_minutes)} minutes and {program_seconds:.2f} seconds")
print(f"Implicit method runtime = {implicit_method_time:.6f} seconds")
print(f"Implicit loop runtime = {implicit_loop_time:.6f} seconds")
print(f"Implicit average per step = {average_per_step:.6e} seconds")