import time
from pathlib import Path

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import eigsh
import ufl
from dolfinx import fem,mesh,geometry
from dolfinx.mesh import CellType,create_box
import dolfinx.fem.petsc
import sys
# Beam geometry
length = 8.0
width = 0.1
thickness = 0.2

# Mesh
number_of_elements_x = 16
number_of_elements_y = 2
number_of_elements_z = 2
element_degree = 1

# Material properties
E_value = 21e4
nu_value = 0.3
ro_value = 7.8e-3

# Time integration: explicit Newmark 
total_time = 2.0
beta = 0.0
gamma = 0.5
stability_safety = 0.90

# Rayleigh damping: C_L = eta_M * M_L 
eta_M_val = 1e-4
eta_K_val = 0.0

# Loading
# f_max_value 
loading_time = 0.2
f_max_value = [0.0,1.0,1.5]

# Theoretical Euler-Bernoulli model
alpha_1 = 1.875104

# Output
output_directory = Path("/mnt/e/phd/Dynamic/Explicit_partial_Rayleigh_damping")
output_file = output_directory/"finite_element_results.csv"
runtime_file = output_directory/"runtime_summary.csv"
output_directory.mkdir(parents=True,exist_ok=True)

# Program starts
program_start = time.perf_counter()

mesh_elements = [number_of_elements_x,number_of_elements_y,number_of_elements_z]
f_max = np.asarray(f_max_value,dtype=PETSc.ScalarType)
domain = create_box(MPI.COMM_WORLD,[[0.0,-width/2.0,-thickness/2.0],[length,width/2.0,thickness/2.0]],mesh_elements,CellType.hexahedron)

E = fem.Constant(domain,PETSc.ScalarType(E_value))
nu = fem.Constant(domain,PETSc.ScalarType(nu_value))
ro = fem.Constant(domain,PETSc.ScalarType(ro_value))
lamda = E*nu/((1.0+nu)*(1.0-2.0*nu))
mu = E/(2.0*(1.0+nu))

gdim = domain.geometry.dim
tdim = domain.topology.dim
fdim = tdim-1

dx = ufl.Measure("dx",domain=domain)
ds = ufl.Measure("ds",domain=domain)
V = fem.functionspace(domain,("Lagrange",element_degree,(gdim,)))

def epsilon(u):
    return ufl.sym(ufl.grad(u))

def sigma(u):
    return lamda*ufl.tr(epsilon(u))*ufl.Identity(gdim)+2.0*mu*epsilon(u)

def mass_matrix(w,a):
    return ro*ufl.dot(w,a)*dx

def stiffness_matrix(w,u):
    return ufl.inner(epsilon(w),sigma(u))*dx

def volumetric_force(w,f_input):
    return ufl.dot(w,f_input)*dx

def external_force(w,t_bar_input):
    return ufl.dot(w,t_bar_input)*ds

# Boundary condition and state variables
zero_vec = np.zeros(gdim,dtype=PETSc.ScalarType)

def fixed_left(x):
    return np.isclose(x[0],0.0)

fixed_facets = mesh.locate_entities_boundary(domain,fdim,fixed_left)
fixed_dofs = fem.locate_dofs_topological(V,fdim,fixed_facets)
bc_fixed = fem.dirichletbc(zero_vec,fixed_dofs,V)

f = fem.Constant(domain,np.zeros(gdim,dtype=PETSc.ScalarType))
t_bar = fem.Constant(domain,np.zeros(gdim,dtype=PETSc.ScalarType))

u_old = fem.Function(V,name="old_displacement")
v_old = fem.Function(V,name="old_velocity")
a_old = fem.Function(V,name="old_acceleration")
u_new = fem.Function(V,name="new_displacement")
v_new = fem.Function(V,name="new_velocity")
a_new = fem.Function(V,name="new_acceleration")

# Explicit setup: assemble K and lump M once
explicit_method_start = time.perf_counter()

u_trial = ufl.TrialFunction(V)
w_test = ufl.TestFunction(V)
force_expression = volumetric_force(w_test,f) + external_force(w_test,t_bar)
mass_form = fem.form(mass_matrix(w_test,u_trial))
stiffness_form = fem.form(stiffness_matrix(w_test,u_trial))
force_form = fem.form(force_expression)

K = fem.petsc.assemble_matrix(stiffness_form)
K.assemble()
M = fem.petsc.assemble_matrix(mass_form)
M.assemble()

m_lumped = M.createVecLeft()
M.getRowSum(m_lumped)
#M.destroy()

if np.min(np.real(m_lumped.array)) <= 0.0:
    raise ValueError("Row-sum lumping produced a non-positive mass entry")

fixed_dofs_unrolled, _ = bc_fixed.dof_indices()
fixed_dofs_unrolled = np.asarray(fixed_dofs_unrolled,dtype=PETSc.IntType)

# Critical time step and aligned time grid
row_offsets,column_indices,stiffness_values = K.getValuesCSR()
K_scipy = csr_matrix((stiffness_values,column_indices,row_offsets),shape=K.getSize())
all_dofs = np.arange(K.getSize()[0],dtype=PETSc.IntType)
free_dofs = np.setdiff1d(all_dofs,fixed_dofs_unrolled)

K_free = K_scipy[free_dofs][:,free_dofs]
m_free = np.asarray(np.real(m_lumped.array[free_dofs]),dtype=float)

if np.min(m_free) <= 0.0:
    raise ValueError("The free lumped masses must be positive")

D_inverse_sqrt = diags(1.0/np.sqrt(m_free))
dynamic_matrix = D_inverse_sqrt@K_free@D_inverse_sqrt
dynamic_matrix = 0.5*(dynamic_matrix+dynamic_matrix.getH())
lambda_max = float(np.real(eigsh(dynamic_matrix,k=1,which="LA",return_eigenvectors=False,tol=1e-8)[0]))

if not np.isfinite(lambda_max) or lambda_max <= 0.0:
    raise RuntimeError("The largest generalized eigenvalue is not positive and finite")

omega_max = np.sqrt(lambda_max)
dt_critical = 2.0/omega_max
stable_dt_limit = stability_safety*dt_critical

# loading_time must be an exact node of the uniform time grid. With the current
# data total_time/loading_time=10, so the selected number of steps is a multiple of 10.
time_interval_ratio = total_time/loading_time
alignment_multiple = int(round(time_interval_ratio))

if not np.isclose(time_interval_ratio,alignment_multiple,rtol=0.0,atol=1e-12):
    raise ValueError("Exact load-time alignment requires total_time/loading_time to be an integer")

minimum_number_of_steps = int(np.ceil(total_time/stable_dt_limit))
number_of_step = int(np.ceil(minimum_number_of_steps/alignment_multiple))*alignment_multiple
dt_value = total_time/number_of_step
release_index = int(round(loading_time/dt_value))
omega_dt = omega_max*dt_value

if dt_value > stable_dt_limit*(1.0+1e-12):
    raise RuntimeError("The automatically selected time step violates the requested safety limit")

times = np.arange(number_of_step+1,dtype=float)*dt_value
times[-1] = total_time

if not np.isclose(times[release_index],loading_time,rtol=0.0,atol=1e-12):
    raise RuntimeError("loading_time is not aligned with the generated time grid")

print("omega_max =",omega_max)
print("critical time step =",dt_critical)
print("safe time-step limit =",stable_dt_limit)
print("safety factor =",stability_safety)
print("selected time step =",dt_value)
print("minimum stable steps =",minimum_number_of_steps)
print("selected number of steps =",number_of_step)
print("omega_max*dt =",omega_dt)

# Constant maximum-load vector and work vectors
f.value[:] = f_max
F_max = fem.petsc.assemble_vector(force_form)
F_max.array[fixed_dofs_unrolled] = 0.0
f.value[:] = 0.0

Ku = K.createVecLeft()
rhs = K.createVecLeft()
m_effective = m_lumped.copy()
m_effective.scale(1.0+gamma*eta_M_val*dt_value)

tip_displacement = np.zeros((number_of_step+1,gdim))
tip_velocity = np.zeros((number_of_step+1,gdim))
energies = np.zeros((number_of_step+1,3))

# def beam_tip(x):
#     return np.isclose(x[0],length)&np.isclose(x[1],0.0)&np.isclose(x[2],0.0)

# tip_blocks = fem.locate_dofs_geometrical(V,beam_tip)

# if tip_blocks.size != 1:
#     raise RuntimeError(f"Expected one beam-tip block DOF, found {tip_blocks.size}")

# block_size = V.dofmap.index_map_bs

# if block_size != gdim:
#     raise RuntimeError("Unexpected block size in the displacement function space")

# tip_dofs = int(tip_blocks[0])*block_size+np.arange(block_size,dtype=PETSc.IntType)

tip_point = np.array([[length,0.0,0.0]],dtype=np.float64)
bounding_box_tree = geometry.bb_tree(domain,tdim)
candidate_cells = geometry.compute_collisions_points(bounding_box_tree,tip_point)
colliding_cells = geometry.compute_colliding_cells(domain,candidate_cells,tip_point)

if len(colliding_cells.links(0)) == 0:
    raise RuntimeError("The beam-tip point was not found inside the mesh")

tip_cell = np.array([colliding_cells.links(0)[0]],dtype=np.int32)

def evaluate_tip(function):
    values = np.asarray(function.eval(tip_point,tip_cell))
    return np.real(values.reshape(-1,gdim)[0])

def load_factor_at_step(step):
    return step/release_index if step <= release_index else 0.0

# Initial state and acceleration

u_old.x.array[fixed_dofs_unrolled] = 0.0
v_old.x.array[fixed_dofs_unrolled] = 0.0
K.mult(u_old.x.petsc_vec,Ku)
initial_load_factor = load_factor_at_step(0)
rhs.array[:] = initial_load_factor*F_max.array-Ku.array-eta_M_val*m_lumped.array*v_old.x.array
rhs.array[fixed_dofs_unrolled] = 0.0
a_old.x.petsc_vec.pointwiseDivide(rhs,m_lumped)
a_old.x.array[fixed_dofs_unrolled] = 0.0

# tip_displacement[0,:] = np.real(u_old.x.array[tip_dofs])
# tip_velocity[0,:] = np.real(v_old.x.array[tip_dofs])
tip_displacement[0,:] = evaluate_tip(u_old)
tip_velocity[0,:] = evaluate_tip(v_old)

energies[0,0] = 0.5*np.real(np.vdot(u_old.x.array,Ku.array))
energies[0,1] = 0.5*np.real(np.vdot(v_old.x.array,m_lumped.array*v_old.x.array))
damping_power_old = 2.0*eta_M_val*energies[0,1]
v_predictor = np.zeros_like(v_old.x.array)

# Explicit Newmark / central-difference loop

explicit_loop_start = time.perf_counter()

for n in range(number_of_step):
    step = n+1
    load_factor = load_factor_at_step(step)

    u_new.x.array[:] = u_old.x.array+dt_value*v_old.x.array+0.5*dt_value**2*a_old.x.array
    u_new.x.array[fixed_dofs_unrolled] = 0.0
    K.mult(u_new.x.petsc_vec,Ku)

    v_predictor[:] = v_old.x.array+(1.0-gamma)*dt_value*a_old.x.array
    rhs.array[:] = load_factor*F_max.array-Ku.array-eta_M_val*m_lumped.array*v_predictor
    rhs.array[fixed_dofs_unrolled] = 0.0
    a_new.x.petsc_vec.pointwiseDivide(rhs,m_effective)
    a_new.x.array[fixed_dofs_unrolled] = 0.0

    v_new.x.array[:] = v_predictor+gamma*dt_value*a_new.x.array
    v_new.x.array[fixed_dofs_unrolled] = 0.0

    # tip_displacement[step,:] = np.real(u_new.x.array[tip_dofs])
    # tip_velocity[step,:] = np.real(v_new.x.array[tip_dofs])
    tip_displacement[step,:] = evaluate_tip(u_new)
    tip_velocity[step,:] = evaluate_tip(v_new)
    
    elastic_energy = 0.5*np.real(np.vdot(u_new.x.array,Ku.array))
    kinetic_energy = 0.5*np.real(np.vdot(v_new.x.array,m_lumped.array*v_new.x.array))
    damping_power = 2.0*eta_M_val*kinetic_energy

    energies[step,0] = elastic_energy
    energies[step,1] = kinetic_energy
    energies[step,2] = energies[n,2]+0.5*dt_value*(damping_power_old+damping_power)
    damping_power_old = damping_power

    # At t=loading_time, u and v remain continuous but acceleration jumps when
    # the load is removed. Recompute the right-limit acceleration using F=0.
    if step == release_index:
        rhs.array[:] = -Ku.array-eta_M_val*m_lumped.array*v_new.x.array
        rhs.array[fixed_dofs_unrolled] = 0.0
        a_new.x.petsc_vec.pointwiseDivide(rhs,m_lumped)
        a_new.x.array[fixed_dofs_unrolled] = 0.0

    # Swap buffers instead of copying three full vectors at every step.
    u_old,u_new = u_new,u_old
    v_old,v_new = v_new,v_old
    a_old,a_new = a_new,a_old

explicit_loop_time = time.perf_counter()-explicit_loop_start
explicit_method_time = time.perf_counter()-explicit_method_start
total_energy = energies[:,0]+energies[:,1]+energies[:,2]

print(f"Explicit loop runtime = {explicit_loop_time:.6f} seconds")
print(f"Explicit average per step = {explicit_loop_time/number_of_step:.6e} seconds")
print(f"Explicit method runtime = {explicit_method_time:.6f} seconds")

# Theoretical first bending frequencies and trajectory

cross_section_area = width*thickness
I_y = width*thickness**3/12.0
I_z = thickness*width**3/12.0
omega_y = alpha_1**2*np.sqrt(E_value*I_y/(ro_value*cross_section_area*length**4))
omega_z = alpha_1**2*np.sqrt(E_value*I_z/(ro_value*cross_section_area*length**4))
frequency_y = omega_y/(2.0*np.pi)
frequency_z = omega_z/(2.0*np.pi)
period_y = 2.0*np.pi/omega_y
period_z = 2.0*np.pi/omega_z

# This is the same undamped Euler-Bernoulli reference used in the implicit run.
free_times = times[release_index:]
release_time = times[release_index]
tau = free_times-release_time
u_y_release = tip_displacement[release_index,1]
u_z_release = tip_displacement[release_index,2]
v_y_release = tip_velocity[release_index,1]
v_z_release = tip_velocity[release_index,2]
u_y_theory = u_y_release*np.cos(omega_z*tau)+(v_y_release/omega_z)*np.sin(omega_z*tau)
u_z_theory = u_z_release*np.cos(omega_y*tau)+(v_z_release/omega_y)*np.sin(omega_y*tau)

frequency_ratio = omega_y/omega_z
tau_full = np.full(times.shape,np.nan,dtype=float)
u_y_theory_full = np.full(times.shape,np.nan,dtype=float)
u_z_theory_full = np.full(times.shape,np.nan,dtype=float)
tau_full[release_index:] = tau
u_y_theory_full[release_index:] = u_y_theory
u_z_theory_full[release_index:] = u_z_theory

# Save all results in one CSV file

output_directory.mkdir(parents=True,exist_ok=True)
constant_column = lambda value: np.full(times.shape,float(value),dtype=float)

results_table = np.column_stack((times,tip_displacement[:,0],tip_displacement[:,1],tip_displacement[:,2],tip_velocity[:,0],tip_velocity[:,1],tip_velocity[:,2],energies[:,0],energies[:,1],energies[:,2],total_energy,tau_full,u_y_theory_full,u_z_theory_full,constant_column(omega_y),constant_column(omega_z),constant_column(frequency_y),constant_column(frequency_z),constant_column(period_y),constant_column(period_z),constant_column(frequency_ratio),constant_column(release_index),constant_column(release_time),constant_column(loading_time),constant_column(length),constant_column(width),constant_column(thickness),constant_column(E_value),constant_column(ro_value),constant_column(nu_value),constant_column(eta_M_val),constant_column(eta_K_val),constant_column(beta),constant_column(gamma),constant_column(dt_value),constant_column(omega_max),constant_column(dt_critical),constant_column(stable_dt_limit),constant_column(stability_safety),constant_column(omega_dt),constant_column(number_of_step)))
header = "time,u_x,u_y,u_z,v_x,v_y,v_z,elastic_energy,kinetic_energy,cumulative_damping_energy,total_energy,tau,u_y_theory,u_z_theory,omega_y,omega_z,frequency_y,frequency_z,period_y,period_z,frequency_ratio,release_index,release_time,loading_time,length,width,thickness,E,rho,nu,eta_M,eta_K,beta,gamma,dt,omega_max,dt_critical,stable_dt_limit,stability_safety,omega_dt,number_of_step"

if domain.comm.rank == 0:
    np.savetxt(output_file,results_table,delimiter=",",header=header,comments="",fmt="%.16e")
    print("Results saved to:",output_file)


program_time = time.perf_counter()-program_start
average_per_step = explicit_loop_time/number_of_step

runtime_table = np.array([[program_time,explicit_method_time,explicit_loop_time,average_per_step]],dtype=float)
runtime_header = "program_runtime_seconds,method_runtime_seconds,loop_runtime_seconds,average_per_step_seconds"

if domain.comm.rank == 0:
    np.savetxt(runtime_file,runtime_table,delimiter=",",header=runtime_header,comments="",fmt="%.16e")
    print("Runtime summary saved to:",runtime_file)

program_minutes,program_seconds = divmod(program_time,60.0)

print(f"Explicit program runtime = {int(program_minutes)} minutes and {program_seconds:.2f} seconds")
print(f"Explicit method runtime = {explicit_method_time:.6f} seconds")
print(f"Explicit loop runtime = {explicit_loop_time:.6f} seconds")
print(f"Explicit average per step = {average_per_step:.6e} seconds")

if domain.comm.size != 1:
    raise RuntimeError("Dense mass-matrix printing is supported only with mpirun -n 1")

cell_block_dofs = len(V.dofmap.cell_dofs(0))
block_size = V.dofmap.index_map_bs
element_displacement_dofs = cell_block_dofs*block_size
global_displacement_dofs = V.dofmap.index_map.size_global*block_size

print("Number of elements =",number_of_elements_x*number_of_elements_y*number_of_elements_z)
print("Element block DOFs =",cell_block_dofs)
print("Element displacement DOFs =",element_displacement_dofs)
print("Global displacement DOFs =",global_displacement_dofs)
print("Consistent mass matrix shape =",M.getSize())
print("Lumped mass matrix shape =",(m_lumped.getSize(),m_lumped.getSize()))

mass_row_offsets,mass_column_indices,mass_values = M.getValuesCSR()
M_consistent_dense = csr_matrix((mass_values,mass_column_indices,mass_row_offsets),shape=M.getSize()).toarray()
M_consistent_dense = np.real_if_close(M_consistent_dense).real

print("\n===== CONSISTENT MASS MATRIX M =====",flush=True)
np.savetxt(sys.stdout,M_consistent_dense,fmt="%.1e")
sys.stdout.flush()

del M_consistent_dense

M_lumped_dense = np.diag(np.real_if_close(m_lumped.array.copy()).real)

print("\n===== LUMPED MASS MATRIX M_L =====",flush=True)
np.savetxt(sys.stdout,M_lumped_dense,fmt="%.1e")
sys.stdout.flush()

del M_lumped_dense
M.destroy()