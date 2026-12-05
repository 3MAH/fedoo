# Feature checklists

Resolve every item to a real path in the current tree before putting it in a brief.
Line numbers were captured on 2026-09-22 (master at `055149a`): re-grep before citing.

## A. New weak form (`WeakFormBase` subclass)

- [ ] Reuse audit: can it be `wf_existing + small_new_term` (`WeakFormSum`), or an option on
      `StressEquilibrium`? A form that needs `F`, `Strain`, `DR` composes with the mechanical
      form and reads its `sv` (as `poromechanics.py`, `damping_stabilization.py` do).
- [ ] `__init__`: declare variables through `space.new_variable` / `new_vector`
      (names never start with `__`), set `self.nlgeom`, `self.constitutivelaw`, and
      `assembly_options` (`assume_sym`, `n_elm_gp`, `mat_lumping`, `elm_type`). Declare
      `time_evolution` (`FIRST_ORDER` / `SECOND_ORDER`) and a `get_storage` only if transient.
- [ ] `get_weak_equation(self, assembly, pb)` (the base stub lacks `pb`: copy a real one).
      Positive internal virtual work, coefficients as gauss-point arrays, no Python loop over
      elements. Multiply the whole `DiffOp` by `2πr` in 2Daxi (`_axi_utils.py`) or raise
      `NotImplementedError` for `space.is_axisymmetric`.
- [ ] `initialize / set_start / update / update_2 / to_start / reset` with the documented
      signatures (`reset(self)` has no args). Allocate `sv` entries in `initialize`; set
      `assembly.sv_type[...]` for anything that is not gauss-point data; expose components
      with `sv_component`. Replace, never mutate, `sv` arrays.
- [ ] `assume_sym`: prove symmetry or set `False`. Coupled multi-variable forms: `False`.
- [ ] Sign test: `D = -A U_total` at convergence with `X_bc = 0`.
- [ ] Export in `fedoo/weakform/__init__.py` **and** list it in the module docstring
      autosummary (otherwise invisible in the docs). CHANGELOG entry. Example when user facing.
- [ ] Test: small mesh, `Linear` or `NonLinear`, FD tangent (see template), analytical or
      golden reference, `Assembly.delete_memory()` if caches matter.

## B. New option on an existing weak form (`StressEquilibrium` and kin)

- [ ] Property + validating setter listing every accepted value (pattern: `incompressibility`
      `stress_equilibrium.py:784-813`, `corate` `:866-923`); lowercase strings; default keeps
      the current behaviour unless the user decides otherwise; tri-state `None` = auto when
      the right value depends on `nlgeom` (pattern `geometric_stiffness`).
- [ ] Resolve deferred choices in `initialize` (`assume_sym`, element substitution
      `:927-948`), not in the setter (the assembly does not exist yet).
- [ ] If it changes the tangent: extend the FD harness cases
      (`tests/test_finite_strain_tangent_consistency.py`, `tests/test_mean_dilatation.py`)
      and the symmetry check when `assume_sym` stays `True`.
- [ ] If it changes results users may have saved: `### Changed` in CHANGELOG even with green tests.
- [ ] Plane stress and 2Daxi: state explicitly whether the option applies, warn or raise.
- [ ] Docstring of the option in the class docstring **and** the property; `fedoo-doc` pass.

## C. New constitutive law

Rung order: `MechanicalUMAT` callback → `Simcoon` UMAT / `Simcoon.from_modular` (law in
simcoon, see the `simcoon-code` skill in that repo) → direct `Mechanical3D` subclass.

- [ ] Contract (`docs/user_problems.rst` "Finite-strain stress and tangent convention"):
      input total strain at start `(6, n)` + increment, engineering Voigt, `F0/F1 (3,3,n)`,
      Cauchy stress at start, `DR`, `statev_start`, `wm_start`, `time`, `dtime`
      (`dtime == 0` at init); output Cauchy stress, statev, `Wm (4, n)`, tangent `(6,6)` or
      `(6,6,n)` = box Kirchhoff tangent. Kirchhoff-based laws divide by `J`.
- [ ] `get_tangent_matrix(assembly, dimension=None)` returns 6x6 even in 2D; plane stress
      through `get_H_plane_stress`; 2Daxi slot 2 = hoop (orthotropic "direction 3").
- [ ] Class flags: `is_isotropic`, `manages_material_frame`, `required_corate`; local frame
      through `set_local_frame` / `local2global_*` helpers, never hand-rolled rotations.
- [ ] Statev layout documented (`{"P": 0, "EP": slice(1, 7)}` style); initial statev via
      `set_initial_statev` on the assembly. Never mutate `statev_start` / `wm_start`.
- [ ] Heterogeneous use: works through `_SubAssembly` views (`heterogeneous.py:13-100`);
      `convert_tangent` cannot differ per phase.
- [ ] Tests: identity with the simcoon reference when one exists (`ELISO`, `EPICP` at 1e-12
      style), FD tangent on the discrete update, `Wm` balance, objectivity under a rigid rotation.
- [ ] Export + autosummary in `fedoo/constitutivelaw/__init__.py`; `.. warning::` for known
      limitations (continuum tangent, plane strain only).

## D. New element type

- [ ] Class in `fedoo/lib_elements/<family>.py`: class attrs `name`, `default_n_gp`,
      `n_nodes`; `__init__(self, n_elm_gp=<d>, **kargs)` accepting `elmGeom` and `assembly`;
      sets `xi_nd`, `n_elm_gp`, then the family init fills `xi_pg`, `w_pg`,
      `shape_function_gp`, `shape_function_derivative_gp` (snake_case; the CamelCase names
      do not exist). `n_elm_gp == 0` means "evaluate at nodes".
- [ ] Register: `_dict_elements` + `_dict_default_n_gp` (`element_list.py:21-87`) or
      `add_elements`; branch in `get_node_elm_coordinates` (`:96`); export in
      `fedoo/lib_elements/__init__.py`.
- [ ] Cell-type tables: `core/mesh.py` `_PYVISTA_CELL_TYPES`, `util/mesh_writer.py` (vtk and
      msh tables), `util/xdmf_writer.py` `ELEMENT_TYPE_MAP` (only tri3/quad4/tet4/hex8 today);
      import maps `mesh/importmesh.py:59-72`, `core/mesh.py` `_MESHIO_TO_FEDOO`.
- [ ] Generators that branch on element literals (`mesh/simple.py`, `structured_mesh.py`,
      `functions.py`): decide which must know the new type (`change_elm_type`, `thicken`).
- [ ] Alias / variant instead of a new family? `CombinedElement(name, base_elm, ...)` with
      `set_variable_interpolation`, or a mixin bound to `_DispX/Y/Z` (`incompressible.py`).
      An alias lives on the **assembly** `elm_type`, not on the mesh (plotting needs a real
      cell type).
- [ ] Gauss→node extrapolation: `gausspoint_extrapolation_matrix` handles `n_gp < n_nodes`
      (Hinton-Campbell); parametrize `tests/test_gausspoint_extrapolation.py`.
- [ ] Tests: patch test (constant strain reproduced), volume (`mesh.get_volume`), Jacobian
      on a distorted element (`tests/test_reduced_interpolation_jacobian.py`), locking case.

## E. New constraint or boundary condition

Choose the kind first:
- **`BCBase`** (generates Dirichlet/Neumann/MPC leaves, enforced by elimination): cheap,
  sparse, one slave per MPC row. Flags `_keep_at_end`, `_update_during_inc`.
- **`AssemblyBase`** summed into the problem assembly (`Contact`, `IPCContact`,
  `MeanMotion`, `MeanValueConstraint`, `LagrangeMultiplierAssembly`): needs
  `assemble_global_mat(compute)`, `global_matrix/global_vector`, `initialize/update/
  set_start/to_start/reset`, a `mesh` attr (`AssemblySum` asserts same space and `n_nodes`);
  vector convention `D_c = b - K_c U_total`; global DOFs via `_register_global_dofs`
  (recompute indices at assemble time: `_GlobalDof.add` on an existing name adds dofs).
- **Lagrange multipliers** for anything dense (averages, rigid links over many nodes):
  direct solver only, `λ ≈ 0` on self-equilibrated loads is a good test invariant.

- [ ] Never both `pb.bc.add(obj)` and Lagrange-wrap the same object.
- [ ] An assembly given to `pb.bc.add` must expose `as_neumann()`.
- [ ] Step vs ramp semantics documented (`t_fact`, `time_func`, `start_value`).
- [ ] Constraint hooks in the NR driver (`set_start`/`to_start`/`pre_update`) only if
      `_update_during_inc`; a step-size callback returns 1 while `_Xbc` is pending.
- [ ] Export in `fedoo/constraint/__init__.py` + `docs/boundary_conditions.rst` autosummary.
- [ ] Tests: linear problem exactness (constraint satisfied to 1e-12), rollback
      (`tests/test_rigid_tie_rollback.py` pattern), duplicate registration
      (`tests/test_bc_duplicate_registration.py`).

## F. Problem, solver or NR-driver change

- [ ] Solver plumbing lives in `fedoo/core/base.py` (`set_solver`, factor reuse, backend
      priority pypardiso > python-mumps > petsc > scipy/umfpack). Keep `symmetric` a caller
      promise; keep factor reuse on the default dispatch only.
- [ ] NR driver invariants (`non_linear.py`): `_t_fact_inc` frozen during an increment and
      cleared after the `assume_cvg_at_max_subiter` state update; `to_start` re-assembles the
      tangent; `_dU_old` copied, not aliased; `||R(α=0)||` read before any trial;
      `elastic_prediction(keep_tangent=True)` under `adaptive_stiffness`; `_reduced_cache`
      keyed on `MatCB` content.
- [ ] Any change to `nr_parameters` defaults or to the predictor moves the answers of tests
      converging at loose tolerance (`test_octet`, `test_PlateElement`): run them.
- [ ] Benchmarks single-threaded before/after (tube compression, cantilever force); report
      increments, cuts, NR iterations. Differences under 15 % multithreaded are noise.
- [ ] Deprecation alias for any renamed parameter or method.
- [ ] Tests in the `tests/test_line_search_*.py`, `test_adaptive_stiffness_*.py`,
      `test_step_size_callback_bc_gate.py` family, protective (fail without the fix).

## G. New time integrator or transient term

- [ ] Subclass `TimeIntegratorBase` (`fedoo/time/base.py`), set `evolution`, implement
      `_integrate_leaf(weakform)` returning the argument unchanged when nothing to integrate;
      flag every produced leaf `_fedoo_time_integrated` (a flag on the sum is lost when
      `WeakFormSum` flattens).
- [ ] Storage term contract: the storage weak form exposes `get_storage_value(assembly, pb)`
      and optionally `get_weak_equation_for_value`; return `0` when `dt == 0`.
- [ ] State advance gated by `fedoo.time.common.increment_solved(pb)` (empty increments must
      not consume a step); `set_start` receives `pb._dtime_prev`.
- [ ] Do not mutate the shared assembly if you can avoid it (known deferred issue); mass on
      the reference configuration in UL or density scaled by `1/det F`.
- [ ] Stability warning through `warn_if_conditionally_stable`; explicit path through
      `ExplicitDynamic` (never lumps implicitly; `mass_lumping` explicit).
- [ ] Tests: `tests/test_explicit_dynamic_energy.py` (energy conservation),
      `test_time_integrator_restart_state.py`, `test_transient_prediction_tangent.py`,
      `test_linear_dynamic.py`; document in `fedoo/time/__init__.py`.

## H. Mesh, IO, post-processing helper

- [ ] Does `Mesh`, `mesh/functions.py`, `util/recovery.py` or `DataSet` already do it?
      (`extract_surface`, `change_elm_type`, `thicken`, `merge_coincident_nodes`,
      `recover_gradient`, `get_history`).
- [ ] Vectorized, no per-element Python loop; `MultiMeshData` for per-submesh data.
- [ ] `DataSet` array convention: last axis = entity count, first axis = component.
- [ ] Output names go through `output.py` resolution order (space variable → global DOF →
      `Fext` → `PK2|Kirchhoff|Strain|Stress` → `sv` → `sv_component`); `sv_type` defaults to
      `GaussPoint`.
- [ ] `fdh5` is the reference format (`util/fdh5.py` layout docstring); `xdmf` is a sidecar
      writer, not an output format.
- [ ] Neutral operation names; docstring example runnable with `import fedoo as fd`.

## I. Homogenization / periodic

- [ ] `PeriodicBC` adds global DOFs `MeanStrain` (`E_xx..E_yz`, **shear angle** convention,
      `shear_coef`) or `MeanGradDisp`; enforced by MPC elimination of the `+` faces.
- [ ] Effective tangent by the perturbation method (`homogen/tangent_stiffness.py`):
      unit Neumann loads on the global strain DOFs, `C = inv(DStrain.T)/volume`.
- [ ] Rigid-body removal: `"pin"` (default) or `"mean"` (`MeanValueConstraint`, direct solver).
- [ ] FE2: micro problem per macro gauss point, small strain only.
- [ ] Tests: `tests/test_periodic.py`, `test_periodicity.py`, `test_mean_value_constraint.py`;
      Voigt/Reuss bounds and the homogeneous-material identity as sanity checks.
