# fedoo conventions for derivations

Confirm in the cited file before relying on any line (lines captured 2026-09-22, master
`055149a`).

## Residual sign and linear system
- `get_weak_equation` returns the **positive internal virtual work**
  `Σ eps[i].virtual * stress[i]` (`fedoo/weakform/stress_equilibrium.py:184-189`). The
  assembler negates virtual-only terms (`fedoo/core/assembly.py:518-522`), so the assembled
  vector is `D = -R(U_curr)` and the assembled matrix is `+∂R/∂U`.
- Solver: `A x = B + D - A X_bc` on the reduced (eliminated) system
  (`fedoo/core/problem.py:407-412`); `F_ext = A X - D` (`:630-634`). Newton unknown `x` is
  the increment; Dirichlet values are increments too (`_Xbc` zeroed after the prediction).
- Stated in the tree only at `fedoo/weakform/poromechanics.py:119-127`. Sanity check for any
  new form: at convergence with `X_bc = 0`, `D = -A U_total` (machine precision).
- Practical recipe for a coupling block: decide the sign you want in the **assembled matrix**,
  then write the `DiffOp` with that sign on the tangent term and the matching residual term;
  both couplings of a saddle pair flip together (flipping one explodes).

## DOF layout
- Blocked per variable: `[var0_node0..var0_nodeN, var1_node0.., ...]` (`assembly.py:302`);
  global (non-nodal) DOFs appended after all nodal blocks. ipctk interleaves
  `[x0,y0,z0,x1,...]`: scatter matrix between the two.
- Elimination is the default constraint mechanism (`apply_boundary_conditions`
  `problem.py:475-571`): `X = M X_free + X_bc`, reduced matrix `MatCBᵀ A MatCB`.

## Voigt and tensors
- 6 slots `[xx, yy, zz, xy, xz, yz]` (`fedoo/util/voigt_tensors.py:11`), MPa or any
  consistent unit system (none imposed). Strain-type vectors carry **engineering shear**
  (`StrainTensorList.to_tensor` halves slots 3-5, `:372-386`); stress-type do not. VTK
  export reorders to `[xx, yy, zz, xy, yz, xz]`.
- Per modeling space (`fedoo/core/mechanical3d.py:36-124`): `2Dplane/2Dstress`
  `[εxx, εyy, 0, γxy, 0, 0]`; `2Daxi` `[εrr, εzz, εθθ, γrz, 0, 0]` with `r = X`, `z = Y`,
  hoop in slot 2 (an orthotropic law's direction 3 is the hoop direction). `op_strain`
  writes 0 in slot 2; the weak form patches `ε_θθ = u_r / r` (`stress_equilibrium.py:146-153`),
  while the kinematic `F_θθ = r/R` uses the **reference** radius (`:999-1016`,
  Bonet & Wood Box 8.3). Integration weight `2πr` multiplies the whole `DiffOp`
  (`:196-197`, `_axi_utils.py:11-41`). TL + 2Daxi raises.
- Tangent matrices are always `6x6` (`elastic_isotrop.py:46`), uniform `(6,6)` or per point
  `(6,6,n_gp)` Fortran order; plane stress by static condensation `get_H_plane_stress`.
- Pressure sign: `p > 0 in compression`, `σ = σ_dev - p I`
  (`stress_equilibrium_mixed.py:172-175`); `StressTensorList.pressure = -tr/3`.

## State variables (`assembly.sv`) and their measures
| key | shape | meaning |
|---|---|---|
| `Strain` | `(6, n_gp)` | total strain: infinitesimal, or **log strain** `ln V` recomputed from `F1` for `log`/`log_r` (`stress_equilibrium.py:1188-1240`) |
| `DStrain` | `(6, n_gp)` | increment, only for the incremental corates (`jaumann`, `gn`, `*_inc`) |
| `Stress` | `(6, n_gp)` | **true Cauchy stress, always** |
| `PK2` | `(6, n_gp)` | TL only, `Stress.cauchy_to_pk2(F)` |
| `F` | `(3,3,n_gp)` | `I + ∇_X u`, `sv_start["F"] = I` at init |
| `DispGradient` | list-of-lists `3x3` of `(n_gp,)` **or** `(3,3,n_gp)` (F-bar / mean-dilatation branches) | inconsistent container, do not rely on the type |
| `DR` | `(3,3,n_gp)` | objective rotation increment, transports `Strain`, `Stress`, statev at `set_start` |
| `TangentMatrix` | `(6,6)`, `(6,6,n_gp)` or nested lists | normalized to `(6,6,n_gp)` in `update_2` when converting |
| `Wm` | `(4, n_gp)` | cumulative work split from the law (total, r, ir, d) |
| `lnJ`, `Jbar`, `_MeanDilatation_scale` | `(n_gp,)` | mixed / mean-dilatation kinematics |
`Kirchhoff` is **never stored**: `τ = J σ` must be recomputed. `sv_start` is a shallow copy.

## Finite strain: the law/weak-form contract
- Law returns **Cauchy σ** and the **unnormalized corotational Kirchhoff (box) tangent**
  `C□ = ∂τ̂/∂D`, no `J` (`mechanical3d.py:24-31`, `docs/user_problems.rst:182-225`,
  `CHANGELOG.md`). A law written in Kirchhoff divides by `J = det F1` (native laws do:
  `elastic_anisotropic.py:72-81`, `elasto_plasticity.py:509-534`), which makes native laws
  hyperelastic in log strain and identical to `Simcoon("ELISO")` at 1e-15.
- `corate` accepted: `log`, `log_inc`, `log_r` (default, exact polar `DR = R1 R0ᵀ`),
  `log_r_inc`, `jaumann`, `gn`/`green_naghdi` (`stress_equilibrium.py:866-923`; the docstring
  typo `green_nagdhi` raises). Strain increments come from `sim.objective_rate`.
- Conversion in `update_2` (`:570-646`), skipped during line-search trials: TL
  `sim.Lt_convert(C□, F, σ, "DsigmaDe_2_DSDE")` → `dS/dE`; UL adds
  `"DSDE_2_Dsigma_LieDD"` → spatial Lie (Truesdell) tangent, the one consistent with a Cauchy
  residual on the current mesh plus the classical initial-stress term. Flag: the TL branch
  maps every corate, including `jaumann`/`gn`, to the log tag.
- Geometric stiffness `δ(∇u)ᵀ : σ : ∇u` in the **same measure as the residual stress**
  (Cauchy in UL, PK2 in TL), `_init_nl_strain_op_vir` (`:681-739`, the `0.5` in the comment
  is absent from the code because the Voigt 2 cancels it). `geometric_stiffness=None` →
  `nlgeom and convert_tangent`. Without it the Newton spectral radius reaches 3-5 on soft
  lateral modes at 8 % strain ("converges then diverges").
- `assume_sym` default `not (nlgeom == "UL" and convert_tangent)`: the Lie tangent is not
  major-symmetric.
- Known open issue: with simcoon hyperelastic laws in UL, a u-p poro Newton develops a
  slowly amplifying oscillation beyond ~12 % compression; FD shows the poro blocks exact and
  the defect in the u-u block, invisible under purely mechanical loading.

## Incompressibility treatments (`incompressibility` option)
- `"sri"` / `"fbar"`: `quad4sri`, `hex8sri` (volumetric part on one point). F-bar consistent
  term uses `-1/3 σ` with fedoo's separate initial-stress term (de Souza Neto's spatial
  modulus `a` would give `-2/3`); non-symmetric, `assume_sym=False`.
- `"mean_dilatation"` / `"auto"`: `*md` elements, elementwise volume-weighted L2 projection
  of the dilatation onto P0 (quad4, hex8, wed6, tri6, tet10) or discontinuous P1 (quad8,
  quad9, hex20, wed15, wed18); equivalent to a discontinuous pressure eliminated at element
  level; symmetric; UL: `F̄ = (θ/J)^{1/3} F`, weights `θ/J`; consistent only with the
  geometric term. Requires `n_elm_gp > n_pressure_modes` (no effect on tet4/tri3).
- Plane strain keeps the three-dimensional split: one third of the volumetric correction on
  each of the three normal components, physical `F_zz = 1` untouched
  (`stress_equilibrium.py:256-260`, `:1134-1137`). Plane stress: ignored with a warning.
- Mixed u-p (`StressEquilibriumMixed`): constraint `δp (−ln J − p/K)` in finite strain
  (`bulk_modulus` mandatory) or scaled by `1/K` in small strain with
  `K = (1/9) Σ_{i,j<3} H_ij` when `bulk_modulus is None` (the `trH/9` scaling was a ~2-3x
  bug that broke the mirrored block); `H_dev = P:H:P`.
- Inf-sup: equal-order Q1-Q1 / Q2-Q2 singular or checkerboard at nu → 0.5; Taylor-Hood by
  `CombinedElement("quad8lbb","quad8").set_variable_interpolation("Pressure","quad4")`.

## Poromechanics (Biot, `fedoo/weakform/poromechanics.py`)
- Total Cauchy `σ = σ' − α p I` added at the weak-form level; skeleton law never sees `p`.
  Momentum `DiffOp −= α Σ_{i<3} ε_i.virtual · p` gives `K_up = −α`, `p > 0` in compression.
- Mass balance, backward Euler: `(1/M)/dt δp (p^{n+1} − p^n) + (α/dt) δp (tr ε^{n+1} − tr ε^n)
  + ∫ ∇δp · (k/μ) ∇p`, hence `K_pu = +α/dt` (measured ratio `K_pu/K_up = 1/dt` exactly).
  Storage **not lumped** (it carries the inf-sup stabilization). `assume_sym=False`
  mandatory (the mirror fabricated a phantom `K_pu = −α` and split the sum into disjoint
  `sv` dicts).
- Finite strain: coupling strain measure `ln J` (`lnJ` from `F`, valid UL and TL); TL
  coupling `−α p J C⁻¹:δE` (lnU-consistent); UL pore geometric tangent
  `α p (tr(∇δu ∇Δu) − tr(δε) tr(Δε))` (vanishes on uniaxial confined fields).
- Validated: undrained `p = −α M tr ε` exact; Terzaghi series within 1.5 %; Mandel-Cryer
  overshoot within ~1 % of Abousleiman / Cheng-Detournay. Step loads need
  `initial_pressure=p` or `time_func=lambda tf: min(1, tf*tmax/dt)`.

## Time integration (`fedoo/time/`)
- Generalized-α (`generalized_alpha.py:225-270`): `γ = ½ − α_m + α_f`,
  `β = ¼(1 − α_m + α_f)²`; no `ρ∞` parameter; loads evaluated at `t_{n+1}` (documented
  `O(α_f dt)` inconsistency). Newmark = `α_m = α_f = 0`, default `β = ¼, γ = ½`.
- Backward Euler for `FIRST_ORDER` storages (`HeatCapacity`, lumped by default; poro storage,
  never lumped). Explicit: central difference `β = 0`, velocity-Verlet closure, lumped mass by
  row sum (`explicit_dynamic.py:187-189`), never lumped implicitly.
- Rayleigh `C = a M + b K` per weak form (`set_dissipation(alpha=, beta=)`); weak forms sharing
  a leaf assembly share the pair.
- `Inertia` acts on the displacement **increment** (`inertia.py:36`). In UL the mass is
  integrated on the current mesh (mass ∝ det F, verified +10 % at 10 % stretch): interpret
  `density` as current density or assemble on the reference configuration.
- Transient tangent carries `1/(β dt²)`: refresh after a `dt` cut (x0.25 cut = x16 stiffer).
- Empty increment must not consume a step (`increment_solved` guard; Newmark on an empty
  increment gives `v ← −v`).

## Constraints and homogenization
- MPC: first entry = eliminated slave; `Σ f_i u_i = c` semantics (`boundary_conditions.py:652-656`;
  the `constant` branch is buggy, use `constant=None`).
- Lagrange path (`lagrange_multiplier.py`): multipliers as global DOFs, zero diagonal block,
  direct solver. `MeanValueConstraint`: `Σ w_i u_i = value`, `Σ w_i = 1`, `λ ≈ 0` on
  self-equilibrated periodic loads.
- `PeriodicBC`: global DOFs `MeanStrain = E_xx..E_yz` in **shear-angle** convention (factor 2
  versus tensor components, `shear_coef`), or `MeanGradDisp`; `+` faces eliminated.
- Effective tangent by perturbation: six unit Neumann loads on the strain DOFs,
  `C = inv(DStrain.T)/V` (`homogen/tangent_stiffness.py`), rigid modes removed by `"pin"`
  (nearest node to the RVE centre) or `"mean"` (Lagrange average).

## Newton driver constants (`fedoo/problem/non_linear.py`)
`criterion="Force"` (the docstring says Displacement: wrong), `tol=5e-3`, `max_subiter=16`,
`dt_increase_niter = max_subiter // 3`, dt growth x1.25, cut x0.25, `dt_min=1e-6`,
`err_num=1e-8`, early divergence at `error > 100 × previous`; `t_fact = (t + dt − t0)/(tmax − t0)`
frozen during the increment. Line search `natural` accepts a trial if Armijo on `‖R‖²` **or**
Deuflhard's affine-invariant test `‖K⁻¹R(u + α dX)‖ ≤ (1 − 1e-3 α)‖dX‖` passes, after a
`det F > 0` validity filter. IPC: Displacement criterion `tol=5e-3`, `kappa` adapted between
steps only with `eps_scale = dhat/bbox_diag`, SDI ≥ 1 NR iteration with contacts (≥ 3 when
gap < 0.01 dhat), 12 energy backtracking iterations after CCD.
