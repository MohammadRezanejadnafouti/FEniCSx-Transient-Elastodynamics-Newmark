# Transient Elastodynamics with Implicit and Explicit Newmark Integration

**FEniCSx | Three-dimensional cantilever beam | Consistent and lumped mass | Euler–Bernoulli comparison**

A computational study of transient linear elasticity using two members of the Newmark family: the implicit average-acceleration method and the explicit central-difference method. A three-dimensional cantilever beam is subjected to a ramped body force, followed by free vibration. The numerical tip response is compared with a common first-mode Euler–Bernoulli beam reference, including the effects of mesh resolution, interpolation order, mass lumping, and time-step restrictions.

The benchmark setup is based on Jérémy Bleyer's FEniCSx numerical tour and the time-integration theory is informed by Thomas J. R. Hughes's finite element textbook. This repository assembles archived solver scripts and previously computed results. The original simulations have **not** been rerun.

## 1. Cantilever benchmark

![Original cantilever beam geometry and loading schematic](figures/cantilever_beam_schematic.png)

A rectangular beam occupies $0\le x\le L$, $-B/2\le y\le B/2$, and $-H/2\le z\le H/2$. The left end is fully clamped. All other surfaces are traction-free. The beam starts at rest, and a uniform vector body force per unit volume is ramped up until $t_r=0.2$ s, then removed. Displacement is monitored at the center of the free end $(L,0,0)$.

| Parameter | Numerical value |
|---|---:|
| Length, $L$ | 8.0 |
| Width along $y$, $B$ | 0.1 |
| Thickness along $z$, $H$ | 0.2 |
| Young's modulus, $E$ | $2.1\times10^5$ |
| Poisson's ratio, $\nu$ | 0.30 |
| Mass density, $\rho$ | $7.8\times10^{-3}$ |
| Body-force maximum, $\mathbf{f}_{\max}$ | $(0,1,1.5)^T$ |
| Mass-proportional damping coefficient, $\eta_M$ | $10^{-4}$ |
| Stiffness-proportional damping coefficient, $\eta_K$ | 0 |
| Load removal time | 0.2 s |
| Final time | 2.0 s |
| Main mesh | $16\times2\times2$ hexahedra (64 cells) |
| Main interpolation | Q2, continuous quadratic |
| Initial displacement and velocity | Zero |

Numerical geometry, material and loading values are preserved as in the source scripts and reference tutorial. Their engineering units are not all consistently documented in the archived figures; the table avoids imposing an unverified SI conversion.

The body-force history is

$$
\mathbf{f}(t)=
\begin{cases}
\frac{t}{t_r}\mathbf{f}_{\max}, & 0\le t\le t_r,\\
\mathbf{0}, & t>t_r.
\end{cases}
$$

The main comparison deliberately uses only mass-proportional damping. It does not include stiffness-proportional damping. The original archive also contains earlier full-Rayleigh-damping experiments; those are not mixed into this comparison.

## 2. Governing equations

The balance of momentum and the isotropic small-strain constitutive law are

$$
\rho\ddot{\mathbf{u}}=\nabla\cdot\boldsymbol{\sigma}+\mathbf{f},
\qquad
\boldsymbol{\varepsilon}(\mathbf{u})=
\frac{1}{2}\left(\nabla\mathbf{u}+(\nabla\mathbf{u})^T\right),
$$

$$
\boldsymbol{\sigma}=\lambda\,\mathrm{tr}(\boldsymbol{\varepsilon})\mathbf{I}+2\mu\boldsymbol{\varepsilon},
\quad
\lambda=\frac{E\nu}{(1+\nu)(1-2\nu)},
\quad
\mu=\frac{E}{2(1+\nu)}.
$$

Finite element spatial discretization gives the semi-discrete equation

$$
\mathbf{M}\mathbf{a}+\mathbf{C}\mathbf{v}+\mathbf{K}\mathbf{u}=\mathbf{F}(t),
$$

where $\mathbf{u}$, $\mathbf{v}$ and $\mathbf{a}$ are displacement, velocity and acceleration vectors; $\mathbf{M}$, $\mathbf{C}$ and $\mathbf{K}$ are mass, damping and stiffness matrices. Rayleigh damping is

$$
\mathbf{C}=\eta_M\mathbf{M}+\eta_K\mathbf{K}.
$$

The implicit model uses the consistent mass matrix; the explicit model uses a row-sum lumped mass matrix $\mathbf{M}_L$. Their mass-proportional damping operators are correspondingly $\eta_M\mathbf{M}$ and $\eta_M\mathbf{M}_L$.

## 3. Newmark time integration

Both methods advance the same kinematic relations,

$$
\mathbf{u}_{n+1}=\mathbf{u}_n+\Delta t\mathbf{v}_n+
\Delta t^2\left[\left(\frac12-\beta\right)\mathbf{a}_n+\beta\mathbf{a}_{n+1}\right],
$$

$$
\mathbf{v}_{n+1}=\mathbf{v}_n+\Delta t\left[(1-\gamma)\mathbf{a}_n+\gamma\mathbf{a}_{n+1}\right].
$$

### 3.1 Implicit average-acceleration method

For $\beta=1/4$ and $\gamma=1/2$, the code solves a global effective-stiffness problem:

$$
\mathbf{K}_{\mathrm{eff}}=\mathbf{K}+
\frac{1}{\beta\Delta t^2}\mathbf{M}+
\frac{\gamma}{\beta\Delta t}\mathbf{C}.
$$

Define

$$
c_1=\frac{1}{\beta\Delta t^2},\quad c_2=\frac{\gamma}{\beta\Delta t},
\quad c_3=\frac{1}{\beta\Delta t},\quad c_4=\frac{1}{2\beta}-1,
$$

$$
c_5=\frac{\gamma}{\beta}-1,\qquad
c_6=\Delta t\left(\frac{\gamma}{2\beta}-1\right).
$$

The implemented load vector is

$$
\mathbf{F}_{\mathrm{eff}}=\mathbf{F}_{n+1}
+\mathbf{M}(c_1\mathbf{u}_n+c_3\mathbf{v}_n+c_4\mathbf{a}_n)
+\mathbf{C}(c_2\mathbf{u}_n+c_5\mathbf{v}_n+c_6\mathbf{a}_n).
$$

The numerical solution proceeds by solving for $\mathbf{u}_{n+1}$, then updating acceleration and velocity using the Newmark relations. The archived code uses PETSc direct LU solution of the linear variational problem. The average-acceleration method is unconditionally stable for the linear system with appropriate conditions; this is not equivalent to unconditional accuracy.

### 3.2 Explicit central-difference method

For $\beta=0$ and $\gamma=1/2$, the code predicts the new displacement and an intermediate velocity,

$$
\mathbf{u}_{n+1}=\mathbf{u}_n+\Delta t\mathbf{v}_n+
\frac{\Delta t^2}{2}\mathbf{a}_n,
\qquad
\mathbf{v}^{*}=\mathbf{v}_n+(1-\gamma)\Delta t\mathbf{a}_n.
$$

With mass-proportional damping only, the acceleration update is diagonal:

$$
(1+\gamma\eta_M\Delta t)\mathbf{M}_L\mathbf{a}_{n+1}
=\mathbf{F}_{n+1}-\mathbf{K}\mathbf{u}_{n+1}
-\eta_M\mathbf{M}_L\mathbf{v}^{*}.
$$

Finally,

$$
\mathbf{v}_{n+1}=\mathbf{v}^{*}+\gamma\Delta t\mathbf{a}_{n+1}.
$$

The consistent mass is assembled and row-summed once; the acceleration update uses pointwise division by the effective lumped mass, without a global linear solve at each step. The code checks positive lumped masses, removes constrained degrees of freedom for the eigenvalue calculation, and estimates the largest angular frequency from

$$
\omega_{\max}^{2}=\lambda_{\max}
\left(\mathbf{M}_{L,f}^{-1/2}\mathbf{K}_f\mathbf{M}_{L,f}^{-1/2}\right),
$$

where subscript $f$ denotes free degrees of freedom. It selects a conservative step using the undamped central-difference limit

$$
\Delta t_{\mathrm{crit}}=\frac{2}{\omega_{\max}},
\qquad
\Delta t\le 0.9\Delta t_{\mathrm{crit}}.
$$

The step count is rounded upward so the load-removal time is exactly a time-grid point. For the primary explicit Q2 mesh, $\omega_{\max}\approx600991.12$ rad/s, the critical step is approximately $3.328\times10^{-6}$ s, and the selected step is $2.9950432\times10^{-6}$ s.

The archived source variants recompute acceleration immediately after the force is removed, while preserving displacement and velocity continuity. This models the acceleration jump at release with the right-limit zero external force.

## 4. Euler–Bernoulli reference

The common comparison uses a reduced first-bending-mode Euler–Bernoulli reference, rather than a second 3D finite element solution. The cross-section area and centroidal second moments are

$$
A=BH,\qquad I_y=\frac{BH^3}{12},\qquad I_z=\frac{HB^3}{12}.
$$

Using the first clamped-free eigenvalue $\alpha_1\approx1.875104$, the two angular frequencies are

$$
\omega_y=\alpha_1^2\sqrt{\frac{EI_y}{\rho A L^4}},
\qquad
\omega_z=\alpha_1^2\sqrt{\frac{EI_z}{\rho A L^4}}.
$$

Displacement in $y$ corresponds to bending about the $z$ axis and vice versa. The archived values are approximately 8.229 and 16.458 rad/s for the $y$ and $z$ displacement responses, respectively. Their frequency ratio is two. The common reference generator projects the uniform ramped body force onto the normalized first cantilever mode, computes the modal state at release from the ramp response, and evaluates damped free vibration thereafter.

This common reference differs from the per-run undamped, FEM-release-state-initialized curves also stored by the original solvers. The common reference CSV is preserved unchanged. The primary comparison uses the common reference, not the per-run references.

## 5. Numerical results

### 5.1 Displacement comparison

![Original comparison of explicit and implicit free-end displacement against the common Euler–Bernoulli reference](figures/displacement_comparison.png)

The plotted figure is an unchanged raster preview of the original PDF; both [PDF](figures/displacement_comparison.pdf) and [SVG](figures/displacement_comparison.svg) are retained. The horizontal axis is time after force removal, $\tau=t-t_r$.

The two finite element histories are linearly interpolated onto the 5,001-point common reference grid over $0\le\tau\le1.8$ s. The combined normalized root mean square error is

$$
\mathrm{NRMSE}_{yz}=100\sqrt{
\frac{\int[(u_y-u_{y,\mathrm{ref}})^2+(u_z-u_{z,\mathrm{ref}})^2]\,d\tau}
{\int[u_{y,\mathrm{ref}}^2+u_{z,\mathrm{ref}}^2]\,d\tau}}.
$$

The individual component errors use the same definition with one component.

| Method (Q2, 16×2×2) | NRMSE in y | NRMSE in z | Combined NRMSE |
|---|---:|---:|---:|
| Implicit | 4.647% | 6.275% | 5.115% |
| Explicit | 4.763% | 7.224% | 5.501% |

These errors were recalculated directly from the original full histories and reproduce the archived comparison CSV. They measure agreement with the reduced beam reference, not experimental accuracy. The methods differ in both time integration and the mass representation.

### 5.2 Tip trajectory

| Implicit | Explicit |
|---|---|
| ![Implicit trajectory in the y-z plane](figures/implicit_tip_trajectory.png) | ![Explicit trajectory in the y-z plane](figures/explicit_tip_trajectory.png) |

The two transverse bending frequencies produce a nontrivial free-end orbit. The original trajectory plots may use each solver's release-state-initialized theoretical curve; the NRMSE values above instead use the common first-mode reference.

### 5.3 Energy histories

$$
\mathcal{E}_{\mathrm{el}}=\frac12\mathbf{u}^T\mathbf{K}\mathbf{u},
\quad
\mathcal{E}_{\mathrm{kin}}=\frac12\mathbf{v}^T\mathbf{M}\mathbf{v},
\quad
\mathcal{P}_{\mathrm{damp}}=\mathbf{v}^T\mathbf{C}\mathbf{v}.
$$

For the explicit model the corresponding lumped mass and lumped damping are used. During free vibration after release, the elastic and kinetic energies exchange, while their sum plus cumulative damping dissipation is expected to remain constant up to numerical error. The total plotted quantity does not subtract the external work during the forced ramp.

| Implicit | Explicit |
|---|---|
| ![Implicit energy history](figures/implicit_energy.png) | ![Explicit energy history](figures/explicit_energy.png) |

The implicit and explicit energy histories use different discrete damping-integration rules (right endpoint and trapezoidal, respectively), so energy accounting is not identical. The archived primary histories show very small net total-energy changes from release to the final time. These end-to-end differences do not establish a bound on intermediate energy error.

### 5.4 Computational cost

| Quantity | Implicit Q2 | Explicit Q2 |
|---|---:|---:|
| Mesh | 16×2×2 | 16×2×2 |
| Time step [s] | 0.005 | $2.99504\times10^{-6}$ |
| Step count | 400 | 667,770 |
| Loop runtime [s] | 23.19 | 157.64 |
| Average loop time per step [s] | 0.0579747 | 0.000236066 |
| Program runtime [s] | 23.44 | 195.00 |

The archived explicit loop step is approximately 246 times cheaper, but the explicit method takes about 1,669 times more increments, giving a longer total runtime for this test. These values use the archived Q2 16-element explicit subfolder whose log agrees with its runtime summary, and the corresponding main implicit archive. Hardware, MPI process counts and identical execution conditions were not documented; this is a historical timing comparison, not a controlled performance benchmark. The visualization variant has an independent runtime summary and a nonmatching log, which are retained separately and excluded from this table.

## 6. Mesh and interpolation-order study

| Method | Hexahedral mesh | Degree | Combined NRMSE |
|---|---|---|---:|
| Implicit | 16×2×2 | Q2 | 5.115% |
| Explicit | 16×2×2 | Q2 | 5.501% |
| Implicit | 8×2×2 | Q2 | 11.737% |
| Explicit | 8×2×2 | Q2 | 12.160% |
| Explicit | 16×2×2 | Q1 | 101.529% |
| Explicit | 8×2×2 | Q1 | 100.193% |
| Explicit | 1×1×1 | Q1 | 100.000% |

The results show substantial accuracy improvement with quadratic interpolation. The very poor Q1 bending response is consistent with shear locking in slender beams using standard low-order hexahedra without a locking remedy, as discussed in the source tutorial. This observation is not a formal isolation of the locking contribution from time integration and mass-lumping effects.

The original comparison figures for the Q1 cases compare Q1 **explicit** responses against Q2 implicit responses; no Q1 implicit result is inferred. The eight-element implicit output is archived, but no separate matching eight-element implicit solver was identified. A copy of the 16-element solver is not mislabeled as the eight-element original.

The [case summary](data/case_summary.csv) includes the archived time steps, energy diagnostics, peak absolute tip displacements, historical runtime values and independently computed errors. All four available original mesh-comparison metric files were reproduced by recalculating the errors from the full archived histories.

## 7. Repository organization and provenance

~~~text
FEniCSx-Transient-Elastodynamics-Newmark/
├── implicit/
│   └── Q2_16x2x2/
├── explicit/
│   ├── Q2_16x2x2/
│   └── Q2_16x2x2_visualization/
├── mesh_study/
├── postprocessing/
├── data/
├── figures/
├── README.md
├── THIRD_PARTY_NOTICE.md
└── .gitignore
~~~

| Case | Source |
|---|---|
| Main implicit Q2 | [main_imp.py](implicit/Q2_16x2x2/main_imp.py) |
| Main explicit Q2 | [main_exp.py](explicit/Q2_16x2x2/main_exp.py) |
| Explicit Q2 with ParaView output | [main_exp.py](explicit/Q2_16x2x2_visualization/main_exp.py) |
| Original comparison postprocessor | [postprocessing_displacement_comparison.py](postprocessing/postprocessing_displacement_comparison.py) |
| Original common reference generator | [original_reference_generator.py](postprocessing/original_reference_generator.py) |
| Complete compact data analysis | [verify_archived_metrics.py](postprocessing/verify_archived_metrics.py) |

The original source and selected original small assets are preserved byte-for-byte; [the SHA-256 manifest](data/original_file_sha256.csv) records original archive member names and content hashes. Some archived solver files have modification dates later than the corresponding numerical outputs. The matching numerical parameters and reconstructed results support the case associations but do not prove that every archived script is the exact revision executed. The source files are therefore presented as archived associated implementations, not as freshly validated, bitwise-reproducible release code.

**Lightweight data policy.** Raw explicit CSVs contain up to 667,771 rows and are hundreds of megabytes each. The compact package retains the original implicit histories, original selected logs and PDFs, and derived explicit history samples (up to about 5,000 rows plus exact release and final states). The derived reference-grid CSVs contain the linearly interpolated FEM displacements and original reference values used for the exact NRMSE calculations. The sampled histories are not used to recompute those errors. The full original Dynamic.zip archive remains the authoritative source for omitted high-resolution histories, dense orbit PDFs, field time series, and exploratory experiments. Original file sizes and archive CRC32 values for all processed full histories are recorded in the case summary.

The source scripts retain their original absolute paths. Review and change the output/input path variables to directories on your system before trying to run them. In particular, the old postprocessors expect the unavailable-in-this-package full explicit CSVs with their original filename. Do not overwrite archived results. The standalone archived-metrics checker needs only NumPy and the included reference-grid data; it does not require FEniCSx or execute a finite element solve.

### Running the original solvers (optional)

A compatible Python/FEniCSx environment is required, including DOLFINx, UFL, mpi4py, petsc4py/PETSc, NumPy and SciPy. Postprocessing uses Matplotlib. The meshes are generated directly using DOLFINx, so no external mesh files are needed for these cases. The exact dependency versions were not archived. Start with serial execution: some explicit operations extract PETSc CSR data directly into SciPy and have not been verified for distributed MPI matrices.

After changing original absolute paths, the main commands are:

~~~bash
python implicit/Q2_16x2x2/main_imp.py
python explicit/Q2_16x2x2/main_exp.py
~~~

To independently check the compact archived metrics without rerunning the simulation:

~~~bash
python postprocessing/verify_archived_metrics.py
~~~

Syntax and archive data were checked while preparing this package; no fresh solver execution or FEniCSx version compatibility test was performed.

## 8. References

1. Bleyer, J. *Transient elastodynamics with Newmark time integration*. Numerical Tours of Computational Mechanics with FEniCSx. https://bleyerj.github.io/comet-fenicsx/tours/dynamics/elastodynamics_newmark/elastodynamics_newmark.html
2. Hughes, T. J. R. (2000). *The Finite Element Method: Linear Static and Dynamic Finite Element Analysis*. Dover Publications. ISBN 978-0-486-41181-1. Originally published in 1987 by Prentice-Hall.
3. Newmark, N. M. (1959). A method of computation for structural dynamics. *Journal of the Engineering Mechanics Division*, 85(3), 67–94.

See [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) for tutorial attribution and licensing considerations.

## Author

**Mohammad Rezanejadnafouti**  
Ph.D. Student, Civil Engineering  
Department of Civil and Environmental Engineering  
Case Western Reserve University  
Email: mxr861@case.edu
