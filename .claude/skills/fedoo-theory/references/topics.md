# Topic notes beyond a single weak form

## Finite-strain tangents (what to check, what failed)
- The three consistent pairs: (UL, Cauchy residual on current mesh, Lie tangent + initial
  stress in Cauchy), (TL, PK2 residual with initial-displacement operator, `dS/dE` + initial
  stress in PK2), (small strain, engineering). Mixing measures between residual and
  geometric term is the classical error; the 3D geometric term itself was truncated to 2D
  until 2026-08-31 (`ndim == "3D"` string test).
- Verification: directional FD of the assembled vector at 10 % stretch, free DOFs,
  `< 1e-6` (hex8 box, `NEOHC/ELISO/EPICP × log/log_r × TL/UL`); the hypoelastic native laws
  used to give 4.5e-2 before the `τ/J` fix, now 1e-8. Quadratic Newton (≤ 5 iterations on
  the NEOHC cantilever) is the cheap proxy. `ElastoPlasticity` keeps a continuum tangent
  (FD 0.7 versus 3e-8 for simcoon's algorithmic one): document, do not "fix" by clamping.
- `corate` sensitivity: `log_r` versus `log` showed no systematic difference on the tube
  benchmark (within multithread noise); keep `log_r`.
- Heterogeneous laws: `F` is owned by the weak form and shared by phases; `_nlgeom` must be
  forwarded to sub-assemblies (bug fixed 2026-09-18).

## Incompressibility and mixed formulations
- Decision tree: nearly incompressible displacement-only → `"mean_dilatation"` (symmetric,
  consistent with the geometric term) or `"sri"`/`"fbar"` (hex8/quad4 only, F-bar
  non-symmetric); hard incompressibility or confined poro skeleton → mixed u-p with
  Taylor-Hood; equal-order stabilization (Bochev-Dohrmann, FIC) is optional, not needed.
- ArtiSynth equivalence: soft `ELEMENT` incompressibility ≡ mean dilatation with alias
  sub-elements; `NODAL` (tet4) deferred (needs a `Gᵀ diag(k) G` term and a widened stencil);
  ArtiSynth `U = K/2 (J−1)²` versus simcoon `κ (J ln J − J + 1)`.
- Mean dilatation and F-bar are unavailable in TL and 2Daxi today; a plan that needs them
  must derive the reference-configuration projection first.
- A deliberately singular LBB solve corrupts the in-process MUMPS state: outcome
  state-dependent (error −10 or checkerboard with 1.8x extrema).

## Poromechanics
- Two-field `PoroMechanicsSimple` is the default (free-traction boundaries, compressible
  drained skeleton, Taylor-Hood); three-field `PoroMechanics` only for a quasi-incompressible
  skeleton with confined boundaries.
- Diagnostics that decided the Mandel bug: a linear problem converging with a constant
  contraction factor `ρ > 0` means the solved matrix is not the Jacobian (Picard, not
  Newton); measure `‖K_pu‖/‖K_up‖` against `1/dt`; instrument per-field norms, the global
  Displacement criterion is blind to `‖dU_u‖ ~ 1e-3` next to `‖dU_p‖ ~ 1e3`.
- Analytical references and tolerances: Terzaghi (1D, step load, `p_0 = α M σ_0 / M_oed`
  style undrained value, series `Σ (2/M_m)(−1)^m e^{−M_m² T}`), Mandel (Abousleiman /
  Cheng-Detournay, roots of `tan a_n = (1−ν)/(ν_u−ν) a_n`, non-monotone Mandel-Cryer peak at
  `T ≈ 0.06` for `ν_u = 0.498`), undrained sealed column `p = −α M δ/L` exact.
- Permeability laws `HolmesMow`, `KozenyCarman` receive `J` under nlgeom; `k(J) < 0.6 k_0` at
  10 % confined compression is the regression value.

## Dynamics
- Energy checks: explicit central difference conserves `KE + elastic` to `O(dt²)` on a free
  bar (`< 1.1×` max, drift `< 0.1`); implicit generalized-α dissipates high modes by design,
  compare against the Newmark trapezoidal limit. Material work `Wm` is integrated from the
  gauss points (`assembly.integrate_field` on the reference mesh, `assembly.current...` on
  the deformed one: pick the configuration `Wm` was accumulated in).
- Rigid bodies (`RigidBodyAssembly`) keep their own 6-DOF velocity/acceleration state and
  bounce examples validate against analytical energy; no initial-velocity API on the FE side
  yet.
- Newmark stability `γ ≥ ½`, `β ≥ ¼ (γ + ½)²`; `warn_if_conditionally_stable`.
- Modal and buckling: `Modal` returns mass-normalized modes (dense `eigh` reference at
  `rtol=1e-9`); `LinearBuckling` linearizes about a preloaded state and needs the geometric
  stiffness convention of the weak form (`geometric_stiffness=True` forced); Euler column
  within 3 %.

## Newton driver and line search (theory of what is implemented)
- Any acceptance rule on `‖R(1)‖` alone cannot separate a good large step on a soft mode
  from a contact overshoot (both inflate `‖R‖` x100-1000); the affine-invariant metric can
  but over-damps modified-Newton steps: hence Armijo **or** Deuflhard. Dead ends measured:
  contraction test `θ ≤ 1 − α/4` (stagnates at `α ~ 1e-5` with continuum plastic tangents),
  θ-only monotone test, "best θ" fallback.
- `adaptive_stiffness` blends `ξ K_E + (1−ξ) K_T` on divergence; its `K_E` must be the
  **current** (UL, summed with contact) matrix, not the reference assembly.
- Prediction tangent reuse is intentional (refreshing from the start matrix costs +9 % NR on
  the tube and breaks loose-tolerance tests).
- The Force criterion is more robust than Displacement when contact sets change during NR;
  the Displacement criterion normalizes with `‖dU‖` over all DOFs.

## Contact (IPC via ipctk ≥ 1.6)
- Barrier potential `κ B(d; dhat)`; `κ` initialized from the elastic gradient balance and
  adapted **between** time steps only; augmented-Lagrangian outer loops and in-loop `κ`
  updates diverge; `κ` halving on NR failure makes the barrier too soft.
- CCD gives a global step `α`; OGC per-vertex filtering is valid only for surface meshes.
  Energy backtracking after CCD (12 iterations). A step-size callback must return 1 while
  Dirichlet increments are pending.
- Punch cascade to `dt_min` = linear NR convergence (~0.72/iteration) meeting
  `max_subiter=8`: reducing `dt` does not help, raise `max_subiter` or fix the tangent.
- `displacement_map` in ipctk's `CollisionMesh` segfaults: reorder DOFs by scatter matrix.

## Homogenization and periodic problems
- Perturbation method gives the tangent `C` column by column; check Voigt and Reuss bounds,
  the homogeneous-material identity (`C_hom = C`) and dilute limits.
- Rigid-body removal: a node pin gives identical stresses but a displacement field offset
  up to ~200 % of `max |ũ|`; the Lagrange mean (`MeanValueConstraint`) gives offset 0 and is
  the choice when the field is the deliverable; a k-point MPC anchor is not
  node-numbering-invariant (dropped).
- `PeriodicBC` shear DOFs are shear angles (factor 2): state which convention a reference
  stiffness uses before comparing.

## Beams, plates, shells
- Beams: `BeamProperties(A, Jx, Iyy, Izz, k)`, `k = 0` Bernoulli (Hermite), `k ≠ 0`
  Timoshenko (`BeamFCQ`, FCQM `Beam`); generalized strains `[ε_x, γ_y, γ_z, χ_x, χ_y, χ_z]`
  with `γ_y = v' − θ_z`, `γ_z = w' + θ_y`; geometric stiffness `N (δv' v' + δw' w')` only; UL
  only; density read at `__init__` (deferred issue for integrators).
- Plates: Reissner-Mindlin, full integration, `*sri`, or MITC assumed shear; generalized
  strains `[ε_x, ε_y, γ_xy, χ_x, χ_y, χ_xy, γ_xz, γ_yz]`; drilling DOF by true constraint
  `RotZ − ½(v,x − u,y)` or penalty; Kirchhoff-Love variant pedagogical. Shell laminate laws
  in `constitutivelaw/shell.py`, results at through-thickness `position ∈ [−1, 1]`.

## Heat, interfaces, springs, loads
- `HeatEquation`: `∫ ∇δT · K ∇T` + incremental residual from `TempGradient`; `HeatCapacity`
  `ρ c δT dT` on the increment, lumped by default, backward Euler. Not in 2Daxi.
- `InterfaceForce` with `CohesiveLaw` (bilinear Crisfield, modes I/II, `tangent_mode`
  secant/consistent) or `Spring`; `assume_sym=False`; UL only.
- `SpringEquilibrium`: axial spring with UL geometric term and an automatic small tangential
  stiffness (`Kt_factor`).
- Follower pressure `δu · n p` on the current surface with the `2πr` factor in 2Daxi
  (`DistributedLoad`), preferred route `fd.constraint.Pressure` as Neumann.

## Inverse identification and DIC (context for cost functions)
- Under displacement control the field is blind to the scale of the law (force x2 moves
  the synthetic speckle by 0.0000 px): a cost on displacement fields needs a force channel.
- NR stalls at `tol 1e-6` on tet10 without the geometric term / line search; hex8 versus
  tet10 grip-force gap ~7 %.
