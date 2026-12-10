# Changelog

All notable changes to fedoo are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and fedoo aims to follow
semantic versioning.

## In progress

Known gaps and planned work, not yet in a release. An item moves to
**Unreleased** with the pull request that closes it.

- Material frame of the coupled thermo-mechanical material:
  `set_local_frame` is refused (`NotImplementedError`) by
  `SimcoonThermoMechanical`, which therefore runs in global axes: an ELIST or
  ELORT law cannot be oriented, and there is no coupled unidirectional ply. To
  do: run the law in the local material frame given as a rotation (strain in;
  stress, tangent and coupling terms out) and rotate the conductivity with it.
- Coupled laws still missing from `SimcoonThermoMechanical`: a general
  anisotropic stiffness (21 constants, Simcoon's `ELANI`, not in
  Simcoon 2.7), properties varying over the assembly (`props` is one vector)
  and a volumetric heat source.
- An anisotropy layer common to every physics. Today each physics handles
  material orientation on its own: the mechanical laws rotate their stiffness
  with `set_local_frame`, the coupled thermo-mechanical material has no
  orientation, and poromechanics has isotropic permeability and Biot
  coefficient. Target: one material frame per integration point, given as a
  rotation, owned by the material and shared by all its physics; every
  material tensor (stiffness, expansion, conductivity, permeability, Biot
  tensor) is given in that local frame, as a scalar, its principal values or
  its full components, and rotated to the global axes by the same code, in
  small and finite strain.
- Heat-only `HeatEquation(nlgeom="TL")` keeps a nonsymmetric assembly
  (`assume_sym=False`) although its operator is symmetric without a `Disp`
  variable: only an extra assembly and factorization cost. The option should
  follow the presence of mechanics in the assembly.
- Refactoring left for later: one shared iterator over the leaf weak forms of
  an assembly in the core (the walk is written out in `problem`, `time` and
  `weakform`), and shared helpers for the neighbouring thermo-mechanical
  tests.

## [Unreleased]

### Fixed

- `set_solver(..., symmetric=True)` with python-mumps 0.0.6, whose `Context`
  has no `sym` argument, raised `NotImplementedError`: the symmetry is now
  given with the matrix (`set_matrix(A, symmetric=True)`).

## [1.3.0] - 2026-12-07

fedoo 1.3 adds the thermo-mechanical coupling, with the thermo-mechanical laws
of Simcoon in small and finite strain, and requires simcoon 2.7. It also
brings a convergence criterion per field, a limit on the change of a variable
per increment, reduced-integration triangles and tetrahedra, and corrections
of the mixed formulation at finite strain, of the lumped heat capacity and of
inertia in the updated Lagrangian formulation. Several defaults change: see
**Migration**.

### Added

- **Thermo-mechanical coupling.** Sum `StressEquilibrium` and `HeatEquation`
  with the same `SimcoonThermoMechanical` material and create one assembly:
  displacement and temperature are solved together, in 3D and plane strain, in
  small or finite strain, with static or undamped Newmark mechanics. The laws
  are those of Simcoon's `umat_T` (ELISO, ELIST, ELORT, EPICP, EPKCP, EPJCK,
  ZENER, ZENNK, PRONK, shape memory alloys); the native elastic laws stay
  purely mechanical. See `docs/thermomechanical.rst` for the theory and
  `examples/thermal/thermomechanical_monolithic.py`.
  - Temperatures are absolute, in kelvin. The initial `Temp` field is
    mandatory (`ValueError` otherwise), and a Newton iterate below absolute
    zero is a failed increment: the time step is reduced.
  - `reference_temperature` sets the stress-free temperature; omitted, the
    initial temperature is kept. `props` starts with the density and the
    specific heat at constant stress; the rest of its layout is the one of
    the law and is checked by Simcoon.
  - The law returns the heat of the increment, storage included, on the
    logarithmic mean temperature (simcoon 2.7): the stored heat is exactly
    `rho c_p (T - T_n)`, conduction conserves the energy, and the energy
    balance of a dynamic analysis is second order in the time step.
  - In finite strain the law runs under Simcoon's total form, on the material
    logarithmic strain, with TL or UL mechanics, which assemble the same
    system. The heat equation is written on the reference configuration, with
    the heat per unit reference volume. The conductivity is a material tensor
    that follows the rotation of the body, `K0 = J U^-1 k U^-1`, with its
    exact deformation tangent.
  - The same coupled material in two assemblies created separately raises
    `ValueError`, since the coupling terms would be lost. Heat and mechanics
    with two different materials are solved without coupling terms, with a
    `UserWarning`. A density that differs from `props[0]` raises
    `ValueError`.
  - `assembly.sv["HeatSourceConverged"]` holds the heat source of the last
    solved increment, and `assembly.sv["HeatFlux"]` the heat flux of every
    heat equation, coupled or not (`ReferenceHeatFlux` in finite strain).
- **`HeatEquation(material, lumped_capacity=True)`**: row-sum lumped heat
  capacity for a coupled material. The term `(M_L - M_C)(T - T_n)/dt` of the
  constant `rho*c_p` is added to the heat equation and to its tangent: the
  undershoot of a thermal shock below a mesh Fourier number of 1/6 goes from
  28 % of the jump to none on `quad4`/`hex8` (the phase-dependent capacity
  of the shape memory alloy laws stays consistent). `lumped_capacity` also
  selects the capacity of an uncoupled heat equation, lumped by default.
- **`Fields` Newton criterion**: independent absolute and relative residual
  tolerances and an optional reference per field, with the forces of
  multi-point constraints reduced to their master unknowns. A key of
  `fields` may be a tuple of names checked as one field, for unknowns tied by
  constraints: `("Disp", "MeanStrain")` with periodic boundary conditions.
  The reference of a field is the norm of its reactions and applied loads; a
  relative tolerance alone on a field without reaction nor load raises
  `ValueError`. The error of each field is kept in `pb.nr_errors`.
- **`NonLinear.nlsolve(max_increment={"Temp": 10.0})`** limits the change of
  the nodal values of a variable (or of a vector such as `"Disp"`, or of a
  global unknown such as `"MeanStrain"`) over one time increment. A converged
  increment exceeding a limit is rejected, rolled back and restarted with the
  time increment multiplied by `0.85 * limit / change`; the time increment is
  not increased while the change stays close to the limit. Nodes prescribed
  by a Dirichlet condition are not checked. With `update_dt=False` an
  exceeded limit raises `RuntimeError`. Without the option the time stepping
  is unchanged.
- **Reduced-integration triangles and tetrahedra `tri6r` and `tet4r`**, next
  to the existing `tri3r` and `tet10r`: 1 Gauss point for `tri3r` and `tet4r`,
  3 for `tri6r`, 4 for `tet10r`. Select them with
  `Assembly.create(wf, mesh, elm_type="tet4r")` on a mesh of the standard
  element. The stiffness is then under-integrated while inertia and heat
  capacity keep the standard rule of the mesh element. The default rules of
  `tri3`, `tri6`, `tet4` and `tet10` are unchanged. `tri3r` now takes one
  Gauss point as an assembly element (it used the 3 points of the mesh rule
  with the same constant interpolation: results are identical).
- **Six-point triangle quadrature**, exact through polynomial degree four.
  Select it with `n_elm_gp=6`. The standard `tri6` rule remains at seven
  points.
- **Reference tables of the quadrature rules**: the element and weak-form
  pages list the available rules, the default point counts and the
  specialized interpolations.
- **`tangent_depends_on_dt` attribute of weak forms** (`False` by default,
  `True` for `PoroMassStorage`): declares a tangent matrix that depends on the
  time step, e.g. a rate term discretized as `1 / dt`. The nonlinear solver
  then refreshes the matrix used for the prediction of an increment when the
  time step changed.
- **`Assembly.lumped_operator_apply`** applies the row-sum lumped matrix of a
  bilinear operator to a nodal vector, and a weak form can return a nodal
  internal vector through `get_nodal_vector`: a lumped storage term has a
  residual that matches its matrix.
- **`FE2` accepts `micro_nr_options`** for the microscopic Newton-Raphson
  criterion, tolerance (default 0.05) and other solver settings.
- **`DataSet.plot` accepts `edge_subdivision` and `internal_edges`**: the
  refinement of the edges of quadratic elements, and the edges inside a
  volume.

### Changed

- **simcoon 2.7 is required.** Importing fedoo with an older simcoon raises an
  `ImportError` that says so. The finite-strain weak forms convert the simcoon
  tangent (a Kirchhoff box) to `dS/dE` with the `Lt_convert` keys
  `DtauDe_2_DSDE`, `DtauDe_JaumannDD_2_DSDE` and
  `DtauDe_GreenNaghdiDD_2_DSDE`. The `DsigmaDe_*` keys used before did the
  same conversion up to simcoon 2.6 and are Cauchy conversions (a factor `J`)
  from 2.7 on. Results are unchanged.
- **`Simcoon` laws choose their tangent automatically**
  (`tangent_mode="auto"`, the new default). Each increment starts with the
  continuum tangent, robust on a large step, and the nonlinear solver switches
  the law to the algorithmic (consistent) tangent once the error is below
  `auto_tangent_switch_ratio` (new Newton-Raphson parameter, default 0.1) of
  its reference, or when it stalls; the law is evaluated once more at the
  switch so that the iteration already uses the consistent tangent. A retried
  increment starts with the algorithmic tangent. The default was the continuum
  tangent (`1`) unless `integrator="closest_point"` was given, so that the
  unified SMA laws, which simcoon >= 2.5 integrates with the closest point by
  default, converged linearly. On a non-proportional plastic test the
  automatic tangent needs as many Newton iterations as the algorithmic one
  (9 against 72 for the continuum tangent), and it keeps the robustness of the
  continuum tangent on large fixed steps (`tests/test_octet.py`, where the
  algorithmic tangent alone diverges).
- **The default `Force` criterion is checked per field** when a problem has
  displacement and temperature unknowns, coupled or not: the error is the
  largest of the two residual norms, each divided by the reactions and loads
  of its own field, since a single norm over forces and heat flows lets one
  field hide the other. The other unknowns (rotations, global unknowns of a
  periodic cell) are checked with the displacement. A field whose reactions
  vanish (free thermal expansion) converges once its residual reaches the
  round-off level of the assembled fluxes. With a constraint that ties the
  temperature to another field, the single norm is kept.
- **`HeatEquation` and `HeatCapacity` take `nlgeom=None` by default** (was
  `False`). A thermo-mechanical material follows the mechanical geometry and
  switches to the reference-configuration form in finite strain; an uncoupled
  thermal material keeps the heat equation of the small-strain case, as
  before, unless a heat-only assembly is given an `F` field. With
  `nlgeom=True`/`'TL'` the heat assembly is nonsymmetric
  (`assume_sym=False`). `nlgeom=True` was ignored by the heat equation and
  now selects the reference form.
- **`Inertia` uses the mesh element and its standard rule by default.**
  Combined elements such as beams and shells retain their structural
  interpolation and standard rule. Set `assembly_options` on the inertia weak
  form to choose a different rule. Newmark and generalized-alpha assemble
  inertia separately when its element or quadrature differs from that of the
  stiffness.
- **Backward Euler lets heat capacity use its own quadrature.** Heat capacity
  uses the standard element rule by default and honors an explicit override
  in its `assembly_options`.
- **`FE2` microscopic problems**: their time now follows the macroscopic time
  (it restarted from 0 at each update), and the outputs added to a
  microscopic problem are written once per converged macroscopic increment
  instead of at every Newton-Raphson iteration. A cell that does not converge
  is cut by 4, down to 1e-6 of the macroscopic increment, before rejecting the
  macroscopic trial. A positive-duration strain hold still advances the
  microscopic material state. An extra rollback snapshot is allocated only
  for a cell that commits an intermediate microscopic substep.
- **Poromechanics results with a varying time step** may differ from previous
  versions for the increments that were accepted on their prediction (see the
  fix below). Runs with a constant time step are not affected.
- **Prediction matrix refresh on a time step change** now ignores round-off:
  the time step is compared with a relative tolerance. With
  `save_at_exact_time` a constant time step varies in its last bits, which
  refreshed the matrix on arbitrary increments of transient problems.
- **`DataSet.plot` and the viewer draw quadratic element edges through their
  midside nodes by default.** For volume meshes, only the exterior faces are
  extracted by default, which speeds up the edge overlay. Higher subdivisions
  refine the edge overlay while the displayed faces stay piecewise linear.
- **Plotting requires PyVista 0.47 or newer.**

### Fixed

- **`StressEquilibriumMixed` in finite strain did not balance the Cauchy
  stress.** The law is evaluated on the isochoric gradient and returns a
  Kirchhoff stress, which was integrated on the current volume in UL (forces
  multiplied by `J`) and paired with the Green-Lagrange strain in TL: on a
  20 % uniaxial compression the axial force was 8.5 % (UL) and 36 % (TL) too
  low, and TL and UL converged to different solutions. The tangent kept the
  volumetric stiffness of the law and took 20 to 40 Newton-Raphson iterations
  per increment. Both formulations now assemble the same residual and the
  same exact tangent (4 iterations on that case), and reproduce
  `StressEquilibrium` with a law whose volumetric energy is
  `K/2 ln(J)^2`. `assembly.sv["Stress"]` is the Cauchy stress (it was the
  Kirchhoff one) and `Pressure` is the Kirchhoff pressure `-K ln(J)`; the
  Cauchy pressure is `Pressure / J`. `PoroMechanics` inherits the fix; the
  small-strain form is unchanged. A discarded trial no longer leaves the
  isochoric stress and strain in the committed state.
- **Transient `HeatEquation`: the lumped capacity is now lumped in the
  residual too.** The capacity matrix was row-sum lumped while the storage
  residual was integrated at the Gauss points, so the matrix was not the
  derivative of the residual (off by 90 % at a small time step): a linear
  transient step needed many Newton iterations, failed to converge below a
  mesh Fourier number `k dt / (rho c h^2)` of about 0.25, and converged to
  the consistent-capacity solution, with its undershoot under a thermal shock
  (28 % of the jump on `quad4`/`hex8`). The storage now acts on the nodal
  temperatures in both: one Newton iteration, and no undershoot at any time
  step on linear elements. `HeatEquation(..., lumped_capacity=False)` gives
  the consistent capacity, matrix and residual. Elements whose row sums are
  not all positive (`quad8`, `hex20`, `tri6`, `tet10`) fall back to the
  consistent capacity with a `UserWarning`: a row-sum lumped capacity is
  unstable there. Results of transient thermal analyses change by the
  difference between the two capacities.
- **Uncoupled `HeatEquation` sharing an assembly with UL mechanics.** The
  temperature gradient of the residual was taken on the reference mesh and
  the conduction operator on the updated one: the tangent matrix was not the
  derivative of the residual (7 Newton iterations instead of 2 for a steady
  conduction through a stretched bar). The equation is now assembled on the
  reference configuration, gradients and measure, capacity included: the
  system is the one obtained next to TL mechanics. Converged steady
  temperatures are unchanged; a transient analysis with a volume change now
  uses the reference capacity.
- **Inertia with the updated Lagrangian formulation integrates the reference
  mass.** The mass matrix was integrated on the updated mesh with the
  reference density, so the mass followed the volume change (`det F`). The
  density is now weighted by `dV0/dv`, also in `2Daxi` (reference radius). TL
  and small strain dynamics are unchanged; UL dynamic results with a volume
  change do change, and now match the total Lagrangian ones. The rotary
  inertia of beams and shells is weighted in the same way.
- **Poromechanics prediction after a time step change**: the prediction of an
  increment whose time step differs from the previous one now uses the tangent
  of the new time step. The matrix of the previous increment was reused, with
  its `alpha / dt` coupling and `(1 / M) / dt` storage blocks, so an increment
  accepted on its prediction (typically with the `"Displacement"` criterion
  while the load is held) drained the fluid as if it lasted the previous time
  step (`tests/test_poromech_dt_change.py`).
- **`NonLinear.nlsolve` no longer stops early on a very short analysis.**
  The end-of-analysis tolerance `err_num` (1e-8) was an absolute time: with
  `tmax` near 1e-8 the last increments were skipped without any message
  (`tmax=2e-8` stopped at 1e-8 with half of the load, `tmax=1e-8` solved
  nothing). The tolerance is now relative to the simulated time span; results
  for usual durations are unchanged.
- **Initial field set before the global unknowns exist.** `NonLinear.set_dof`
  called before adding a constraint that creates global unknowns
  (`PeriodicBC`, rigid ties) raised `IndexError`: the initial field is now
  extended with zeros for the new unknowns.
- **The `FE2` constitutive law advanced its microscopic problems at every
  update.** Each update of the macroscopic problem (one per Newton-Raphson
  iteration) solved the cells with `nlsolve`, which commits their state, and
  the next update applied the whole strain increment again on top of it: the
  n-th update of an increment returned n times the stress of an elastic cell
  (stresses and reactions twice too large on a linear problem, no convergence
  with an elastoplastic cell). The cells now start every update from their
  state at the beginning of the macroscopic increment and are committed only
  when that increment has converged. On a clamped beam with a cell made of the
  macroscopic solid, the single-scale solution is recovered to 1e-15, elastic
  and elastoplastic.
- **`FE2` returned the elastic tangent of a cell that had yielded.** The
  homogenized tangent was computed after the commit of the cell, which had
  put the elastic matrix back for the next prediction. It is now computed from
  the tangent matrix assembled at the converged state of the cell.
- **`FE2` wrote the macroscopic stress, tangent and energy in the arrays
  shared with the start state of the increment**, so a cancelled increment
  could not be restored. Each update now writes in new arrays.

### Migration

- **Install simcoon 2.7 or newer.** fedoo 1.3 raises `ImportError` with an
  older version. A script that calls `simcoon.Lt_convert` itself with the
  `DsigmaDe_*_2_DSDE` keys to convert a Kirchhoff tangent must switch to the
  `DtauDe_*_2_DSDE` keys: from simcoon 2.7 on, the `Dsigma*` keys convert a
  Cauchy tangent (a factor `J`).
- **Tangent of the `Simcoon` laws.** The default is now `tangent_mode="auto"`
  and Newton iteration counts change. Pass `tangent_mode=1` for the previous
  default (continuum tangent), or `2` for the algorithmic one.
- **Convergence of heat and mechanics problems.** With the default `Force`
  criterion, a problem with displacement and temperature unknowns is now
  checked field by field, so its iteration count can change, also without
  thermo-mechanical coupling. `pb.set_nr_criterion("Force", err0=...)` keeps
  a single norm with a fixed reference.
- **Transient heat analyses.** The capacity of an uncoupled `HeatEquation` is
  now lumped in the residual as in the matrix: temperatures change by the
  difference between the lumped and the consistent capacity. Use
  `HeatEquation(..., lumped_capacity=False)` for the consistent capacity.
  Quadratic elements use the consistent capacity, with a `UserWarning`.
- **`HeatEquation(nlgeom=True)`** was ignored and now selects the
  reference-configuration form (conductivity transported by the deformation,
  consistent capacity, nonsymmetric assembly). Remove the argument to keep
  the heat equation of the undeformed body.
- **Dynamics in the updated Lagrangian formulation.** Inertia integrates the
  reference mass: results with a volume change differ from 1.2 and now match
  the total Lagrangian ones. An uncoupled heat equation sharing an assembly
  with UL mechanics likewise uses the reference capacity.
- **`StressEquilibriumMixed` and `PoroMechanics` in finite strain.** Results
  change (the forces were too low). `assembly.sv["Stress"]` is now the Cauchy
  stress and `Pressure` the Kirchhoff pressure `-K ln(J)`.
- **`tri3r` as an assembly element** takes one Gauss point instead of three:
  the results are identical, the Gauss-point arrays are three times smaller.
- **Poromechanics with a varying time step.** Increments that were accepted
  on their prediction now use the tangent of their own time step: pore
  pressures can differ from 1.2. Runs with a constant time step are not
  affected.
- **Plotting** requires PyVista 0.47 or newer.

## [1.2.0] - 2026-11-20

### Added

- Optional numba kernels for the assembly (used when numba is installed, numpy
  otherwise): fused element products, parallel sum into the global csr matrix,
  operator times vector products, elementary operators computed in csr
  order in updated lagrangian, and closed-form determinants and inverses of the
  2x2 / 3x3 jacobians. numba is not a dependency: install it yourself.
- Tests of the simcoon ``integrator`` and ``ncp`` options through an assembly
  (``tests/test_simcoon_integrator_options.py``): the closest point lands on the
  cutting-plane state, ``ncp="min"`` runs under both integrators, a law without a
  closest-point update is refused. The ``Simcoon`` docstring follows simcoon 2.4
  (``"min"`` under the closest point; the refusal raises, nothing falls back).
- ``Simcoon`` accepts the ``NAME_closed`` names of simcoon 2.4 (the dedicated kernels
  kept next to the modular default, ``EPICP_closed``, ``ZENER_closed``...): the props
  and statev layout is the plain name's, the full name goes to ``sim.umat``.
  ``test_finite_strain_tangent_consistency`` asks ``ZENER_closed`` (not ``ZENER``,
  served by the modular engine since simcoon 2.4) to refuse the total formulation.
- Independent local-frame overlays in `DataSet.plot` via `show_local_frame`,
  with frame selection through `set_current_local_frame`, one-based axis
  selection through `local_frame_axis`, and density, placement and legend
  controls through `local_frame_options`. `show_local_frame` accepts a boolean
  or a size expressed as a percentage of the mesh bounding-box diagonal.
  The viewer uses the same plotting implementation, including mixed-mesh
  visibility. Frame matrix components remain available as ordinary scalar plots
  for matrix, quaternion and rotation-vector inputs.
- Metadata-driven local-frame fields for arbitrary names (`type: local_frame`),
  with automatic tagging of shell/beam outputs and explicitly requested
  MaterialLocalFrame output for supported mechanical constitutive laws.
- Rotation-vector FDH5 encoding (`fdh5_options={"local_frame": "rotvec"}`,
  radians), plus shape inference for tagged matrix/quaternion/rotvec inputs.
  Files record encoding
  explicitly and restore ordinary matrices on reading.
- Public local frames in the viewer field list with Whole frame / Local 1/2/3
  components, and a frame-field selector for overlays including private frames.
- Script-wide FDH5 storage defaults through set/get/reset_fdh5_options and
  per-file fdh5_options on add_output/save/save_all/to_fdh5. Save As exposes
  compression, floating-point precision, lossless integer packing and local-frame encoding.
- Compact quaternion local frames with repeated Gauss-point frames stored once
  per element, transparent matrix reconstruction, and coloured basis-vector
  display with axis, placement, size and density controls in Options > Local frames.
- Expandable vector/tensor fields in the Object inspector, with direct component
  selection using the same labels and invariants as the viewer field controls.
- Viewer node-set management, conversion between node and element sets, and
  field-based selection expressions such as `Stress_XX > 100`. Node sets can
  grow exterior surface patches, 2D boundary lines and 3D feature edges from
  a picked node, with adjustable angle limits and midside-node support.
- Computed scalar expressions using fields, named sets and existing scalars.
  Definitions are evaluated for the current frame and again as frames load;
  FDH5 export includes the computed values for every exported frame, editable
  expression definitions and user-created sets.
- Optional viewer Object inspector for meshes, submeshes, sets, fields,
  computed scalars and live boundary conditions, with geometry highlighting,
  links to editing tools, and mesh/set visibility actions.
- `ProblemDataSet` and the viewer's Problem menu for opening current Python
  workspace Problems without solving. Live Problems support boundary-condition
  inspection and editing; stored modal/buckling modes use the iteration controls.
  FDH5 export is a snapshot of the selected state or mode, not a solver restart.
- Optional lossless Zstandard compression for FDH5 through
  `fdh5_options={"compression": "zstd"}`, and a `fedoo[zstd]` dependency group.
  The viewer's Save as dialog offers uncompressed, gzip and Zstandard output with level
  selection; Zstandard readers and writers require `hdf5plugin`.
- Optional current-time annotation under Options > Plot, disabled by default.
- Automatic consistent tangents with `consistent_tangent=None` for supported
  updated Lagrangian beams and shells. Each increment attempt starts with the
  historical tangent and switches at the current iterate after three iterations
  without a 1% improvement of the reference Newton error. Activation is stored
  per assembly, including shared weak forms and assembly sums; explicit `True`
  and `False` retain their always-consistent and historical behavior.
- Configurable `early_divergence_niter` in `NonLinear.set_nr_criterion`
  (positive integer, default 4) to control stagnation-based early rejection
  independently of the tangent-switch and adaptive-stiffness thresholds.
- FDH5 compression selection through `add_output` and `DataSet.to_fdh5`:
  `fdh5_options` selects the codec and `compression_level` (0-9 for gzip).
  `compressed=None` uses the configured storage defaults; `False` disables
  compression, while `True` uses the configured codec or falls back to gzip
  level 4 if compression is disabled in those defaults. Invalid settings and
  conflicting settings for registrations sharing an output file are rejected. Appending preserves
  existing datasets and applies the selected compression to new datasets.
- `Simcoon` and `Simcoon.from_modular` accept the keyword-only options `ncp`
  (`"fischer_burmeister"` default, or `"min"`) and `integrator`
  (`None` by default, or `"default"`, `"cutting_plane"`, `"closest_point"`).
  Both are available as attributes; `None` omits the integrator argument to
  `simcoon.umat`, preserving Simcoon's default, while explicit choices are
  forwarded. `tangent_mode` now defaults to `None`: `1` (continuum) as before, or `2` with
  `integrator="closest_point"`, which only returns its algorithmic operator.
- `BeamNonLinear`: nonlinear multifiber beam section. A private copy of a
  3D material law (e.g. a Simcoon plasticity law) is evaluated under uniaxial
  stress at fiber points of a rectangular, circular or pipe section, and the
  normal force, bending moments and their full section tangent are integrated
  from the fibers. Transverse shear and torsion remain elastic. Works with
  `BeamEquilibrium` in 2D and 3D, small strain or corotational `nlgeom`,
  including `consistent_tangent=True`. Saved `Stress` fields are the fiber
  stresses (`recovery="stored_only"`). A custom section that defines
  `section_bounds` is accepted with explicit `fibers`; a section given by
  its properties only (`BeamProperties`) is refused. The `fibers` argument
  takes explicit `(y, z, weights)` arrays. By default, the beam uses the
  section's `fiber_quadrature()` method, which also accepts section-specific
  resolution options for the built-in shapes.
- `BeamMesh` computes the area and centroidal bending moments of inertia
  from a 2D section mesh, with optional principal-axis alignment through
  `rotate_mesh=True`. `BeamNonLinear` can use its Gauss points and weights as
  fibers. The torsion constant and shear factor are supplied separately.
- `"1Dstress"` (uniaxial stress) reduced state for mechanical laws, next to
  `"2Dstress"`: `Mechanical3D.get_H_condensed` statically condenses a 3D
  tangent onto any set of Voigt components; native elastic laws and UMAT laws
  (`ndi=1`) support it.
- `MechanicalUMAT(..., reduced_states=(...))`: a UMAT callback declares the
  reduced stress states (`"2Dstress"`, `"1Dstress"`) it enforces itself,
  returning a stress whose out-of-state components are zero.

### Changed

- **Requires simcoon >= 2.6** (was 2.3). Finite strain kinematics and shell / beam
  rotations go through the simcoon 2.6 batch calls (`G_UdX_to_F`, `rotvec_to_matrix`,
  `matrix_to_rotvec`, `dexp_inv`) on `N_THREADS` threads: F and det F of every nlgeom formulation (standard, F-bar, mean
  dilatation, mixed), the corotational updates of `PlateEquilibrium` and
  `BeamEquilibrium` (in place of `scipy.Rotation`), the inverse left Jacobian of SO(3)
  of the corotational beam and shell tangents, and the logarithmic strains
  (`Log_strain`, now also on `N_THREADS`). Same values to rounding (det F 1e-15,
  rotations 1e-14). On 400 000 points: F and det F 0.017 s -> 0.005 s,
  matrix to rotation vector 0.22 s -> 0.009 s (4 threads).

- **`set_solver(symmetric=None)` is the default** (was `False`): with the
  direct solver of python-mumps, a symmetric-indefinite LDL^T factorization
  is used when every assembly of the problem is assembled with
  `assume_sym=True`, and LU otherwise. The choice is made at each solve;
  `symmetric=False` forces LU. Results change at round-off level.
- PETSc (petsc4py, optional and installed by the user) is detected at import
  and initialized at its first use, with the options of the command line. The
  solver is kept across the solves of a problem and its matrix updated in
  place; `reuse_preconditioner=True` keeps the preconditioner; GAMG gets the
  rigid body modes as near null space (`near_null_space=True`); `rtol`, `atol`
  and `max_it` options; `symmetric=True` uses a MUMPS Cholesky factorization.
  With `-mpi_linear_solver_server` PETSc is initialized when fedoo is
  imported, and the python-mumps contexts use `MPI_COMM_SELF` under mpiexec.
- `get_config()["USE_MUMPS"]`; setting `get_config()["USE_PETSC"] = True` (and
  the other solver switches) failed with a `KeyError`.
- python-mumps: with an unchanged sparsity pattern the new values are written
  in place into the arrays held by the MUMPS context (no coo conversion nor
  triangle extraction).
- Assembly: no product by a unit coefficient, Gauss weights applied once to a
  coefficient shared by several terms, closed-form determinant and inverse of
  the 2x2 and 3x3 jacobian matrices, and coo to csr conversion of the
  elementary operators computed once per mesh (updated lagrangian).
  Results may change at round-off level.
- The matrix reduced by the boundary conditions keeps a fixed sparsity
  pattern (explicit zeros kept) from the second solve on, and the python-mumps
  context is kept across the solves of a problem: the analysis (ordering and
  symbolic factorization) is reused while the pattern does not change.
- python-mumps, on every platform: the number of threads is set by fedoo
  (ICNTL(16), at most 8 and at most the performance cores) unless
  `OMP_NUM_THREADS` is set. MUMPS gains little beyond 8 threads and loses a
  lot on efficiency cores.
- macOS: `KMP_BLOCKTIME=1` is set at import (unless already defined, and not
  when pypardiso is installed). The default of LLVM's OpenMP runtime there
  (passive wait) puts the threads to sleep between the many short parallel
  regions of MUMPS, whose LDL^T factorization was about 2.8 times slower on
  8 threads.
- Rotations of the stresses, strains and tangent matrices of the constitutive
  laws go through `simcoon.rotate_voigt` (one parallel loop instead of a scipy
  `Rotation` built point by point), and the simcoon batch calls (`umat`,
  `objective_rate`, `Lt_convert`, `rotate_voigt`) run on
  `fedoo.get_config()["N_THREADS"]` threads (0, the default: all the cores).
- Plane stress with a UMAT (`2Dstress`, shell thickness points): the out-of-plane
  strain increment the material point solves (33, 13, 23) starts from the last solved
  one, that of the previous global iteration, or of the previous increment scaled to
  the time step, instead of zero. Fewer law evaluations per point (plane-stress plate,
  EPICP / EPCHA: -13 % / -20 % on the whole run); results move within the tolerance
  of the material-point Newton (1e-10).
- Automatic geometric frames for shells in 3D and lines in 2D/3D when no saved
  frame is available; 2D spaces display two axes. DataSet show_normals uses
  geometric last axes and percentage sizing. Mesh quick-view methods are unchanged.
- Local-frame display controls move to their own Options > Local frames dialog,
  keeping the general Plot dialog focused on mesh and result display.
- Viewer export uses Save As only (Ctrl+S or Ctrl+Shift+S), with overwrite
  confirmation when replacing an existing file. Export rewrites all frames.
- Local-frame legends are hidden by default and can be enabled independently
  in Options > Local frames.
- Automatically added beam/shell recovery frames use private field names and
  stay hidden in the default viewer field list. Explicitly requested frames
  remain public; the local-frame overlay and tensor recovery accept both forms.
- FDH5 result fields now default to float32 storage; coordinates, scalar outputs
  and metadata preserve precision. Use float_dtype=None to preserve result precision.
  Integer packing defaults to a 32-bit minimum and preserves signedness.
- Boolean `compressed` arguments remain supported; codec and level selection
  use `fdh5_options`. Existing matrix-frame files remain readable.
- The Object inspector is visible by default and docks only on the left or
  right of a separate result-view
  area, so arranging views does not reposition it. It starts at minimum width;
  widening the divider chooses a proportion retained on resize, while dragging
  back to minimum restores the fixed minimum width. Whole-mesh
  visibility actions are labeled Show all and Mask all; submeshes and element
  sets retain Show only and Mask.
- Viewer iteration controls use left/right arrows to decrease/increase the
  frame or mode. Set, scalar and scalar-bar dialogs use more compact layouts;
  detailed scalar-expression guidance is available from a separate Help button.
- The Object inspector shows generated submesh selections only as mesh entries,
  avoiding duplicate element-set entries. Generated submesh sets remain in the
  set manager and are excluded from FDH5 exports; user-created sets are retained.
- `add_output` now defaults to `compressed=None`, using the configured FDH5
  storage defaults (gzip level 4 initially) and honoring explicit `False`.
  Other formats supporting the boolean compression option default to
  compressed output when the argument is omitted.
- Automatic beam/shell tangent switching tracks significant improvement
  against a reference error so oscillations do not conceal stagnation. Switching
  resets the progress counters, and adaptive stiffness gets an opportunity to
  recover before stagnation-based rejection. Immediate divergence safeguards
  remain active when `check_early_divergence=True`.
- `PoroDarcy` warns and falls back to k(J=1) when a callable permeability is
  used in finite strain without `lnJ`.
- The poromechanics documentation no longer lists the "12 % compression"
  Newton limit of UL hyperelastic skeletons, which the updated Lagrangian
  tangent fixes have removed (the `NEOHC` confined column converges up to
  50 % with a constant permeability). The limitation entry now describes the
  pore-closure bound `J > 1 - phi_0` of deformation-dependent permeabilities,
  and `tests/test_poromech_finite_strain.py` runs at 20 % compression.
- Require `simcoon>=2.4`. Plane-stress tangents are already condensed by
  Simcoon and are no longer condensed a second time by fedoo.
- Exclude `ipctk==1.6.1` on Linux because its wheel can crash on CPUs without
  AVX-512. Other platforms retain the `ipctk>=1.6` requirement.
- Deprecated: setting `corate` on a constitutive law (`ConstitutiveLaw` and
  all subclasses, e.g. `Simcoon`, `ElastoPlasticity`, shell laws) emits a
  `DeprecationWarning`, and will raise an `AttributeError` in a future
  release. The objective rate is only read from the weak form (`wf.corate`);
  `material.corate = ...` has always been silently ignored.
- `Simcoon` / `Simcoon.from_modular` docstrings document `tangent_mode` with
  the simcoon >= 2.0 numbering: 0 elastic, 1 continuum (fedoo default),
  2 algorithmic tangent of the integrator used (simcoon
  default). Simcoon 2.3 no longer accepts mode 3: the integration algorithm
  is a separate Simcoon setting. The numbering of
  simcoon < 2.0 differs (0 continuum, 1 algorithmic).
- The example gallery is organized by topic instead of numbered folders:
  `basic`, `boundary_conditions`, `contact`, `finite_strain`, `plasticity`,
  `shells`, `dynamics`, `thermal`, `poromechanics`, `custom_weak_forms`,
  `homogenization` and `mesh`. All the examples are in the gallery except the
  interactive sliders (`examples/interactive`) and the contact method
  comparisons (`examples/contact/comparison`). Gallery page URLs and
  `sphx_glr_examples_*` labels change accordingly.
- Examples too heavy for the documentation build are listed in
  `examples/precomputed_runs.toml`: they are rendered without being executed,
  and their page shows an animation precomputed with
  `tools/run_precomputed.py`, with the fedoo version, date and wall time of
  the run. `tools/run_examples.py` runs the other gallery examples headless
  and writes a status and timing report. `tools/setup_examples_env.py`
  creates the conda environment of the examples (`tools/environment_examples.yml`
  plus `fedoo[all]`) with the BLAS and sparse solver suited to the platform:
  Accelerate and python-mumps on macOS, MKL and pypardiso on x86_64,
  OpenBLAS and python-mumps on arm64 Linux. Both run scripts record the BLAS
  variant and warn when it is not the recommended one.
- `examples/homogenization/getL.py` is merged into
  `periodic_homogenization.py` (octet truss and gyroid cells);
  `examples/PeriodicBoundaryConditions/3D_periodic_BC.py` is merged into
  `periodic_bc_3d_gyroid_off_axis.py`; `thermo_meca_weak_coupling_3D_post_tt.py`
  is merged into `thermomechanical_weak_coupling_3d.py`, which now writes its
  own animation; the unused `examples/homogenization/data/` folder and
  `examples/thermal/octet_surf.msh` are removed.
- `examples/finite_strain/neohookean_cantilever_force.py` is merged into
  `neohookean_cantilever.py`, which now solves the cantilever statically under
  both force and displacement control and compares the two curves; implicit
  dynamics is no longer needed there. The new `neohookean_snap_through.py`
  shows where it is: a compressed blade whose static force-controlled path
  ends at a limit point, passed with a Newmark integrator.
- `examples/FE2/test_fe2.py` and
  `examples/models/axisymmetric/thick_cylinder_inflation_axi.py` are moved to
  `tests/test_fe2.py` and `tests/test_thick_cylinder_inflation_axi.py`.
- All the example files use lower snake_case names, e.g. `poison_eq.py` →
  `poisson_eq.py`, `thermal_condution_2D.py` → `thermal_conduction_2d.py`,
  `simpleBeamElementExample.py` → `beam_elements_cantilever.py`,
  `simplePlateElementExample.py` → `plate_elements_cantilever.py`,
  `LaminateExample.py` → `laminate_cantilever.py`, `2DplasticBending.py` →
  `plastic_bending_2d.py`, `composite_DCB_test_3D.py` → `cohesive_dcb_3d.py`,
  `Broberg2D_Dynamic.py` → `broberg_dynamic_crack.py`, `FE2.py` →
  `fe2_plate_with_hole.py`, the periodic boundary condition examples
  `periodic_bc_*`. In `examples/contact`, the IPC examples are prefixed
  `ipc_` (`ipc_disk_rectangle`, `ipc_indentation_2d`, `ipc_self_contact`,
  `ipc_tube_compression`, `ipc_gyroid_compression*`, ...) and the penalty
  ones `penalty_`. Gallery titles use sentence case.
- The gallery pages are linked from the user guide (boundary conditions,
  problems, time integration, meshes, post-processing, weak forms,
  constitutive laws).
- `environment_doc.yml` installs `gmsh` and `python-gmsh`.
- `fedoo[solver]` installs python-mumps instead of pypardiso on macOS (also
  on Intel Macs, where pypardiso does not work); pypardiso is kept for
  Linux and Windows x86_64.
- The material-point helpers of the nonlinear shells moved to
  `fedoo.constitutivelaw._material_points`, shared with the beam fibers.
- Simcoon capabilities are queried directly through `total_formulation_serves`
  and `condensation_serves`, available in the required Simcoon versions.
  Compatibility fallbacks for older versions are removed. Hyperelastic
  Simcoon laws built on F are accepted in
  `2Dstress` and `1Dstress` when simcoon reports, through
  `condensation_serves`, that it condenses the state; unsupported laws and
  formulations raise `NotImplementedError`.
- UMAT laws in a reduced stress state (`2Dstress`, `1Dstress`) now store the
  strain of the stress-free components solved by the material point in
  `assembly.sv["Strain"]` (previously left at zero), and hand it back to the
  law as the start state of the next increment.
- A UMAT law is refused in a reduced stress state (`NotImplementedError`)
  unless it enforces the state: Simcoon laws that simcoon reports as
  condensed for the formulation in use (rate or total), or callbacks that
  declare `reduced_states`. Fedoo used to condense the tangent of any UMAT in
  `2Dstress` while keeping its 3D stress, which is about 35 % too stiff for
  an isotropic law and inconsistent with the tangent. See Migration.
- A UMAT law with a material frame is refused in a reduced stress state when
  the frame is tilted with respect to it (out of the plane in `2Dstress`, off
  the axis in `1Dstress`), instead of condensing the state in the material
  frame. Native elastic laws, which condense after the rotation, are
  unaffected.
- `Mechanical3D.get_H_plane_stress` now returns a dense array instead of
  nested lists.

### Fixed

- Release Pardiso's native factorization memory when factorization reuse is
  disabled or its context is replaced.
- Coordinate-only mesh expressions no longer assume element connectivity is
  present, restoring geometry-based element selection in examples such as
  spherical shell compression. Element expressions retain the original mesh's
  named sets and global MultiMesh IDs even without an associated dataset.
- Viewer history quick search synchronizes the selected field and component,
  including global DOFs and their forces. Global outputs use value indices
  rather than node/element/Gauss-point conversion.
- Plane clipping reuses its widget and defers scene updates outside the native
  callback, avoiding unsafe widget recreation while dragging. Animation retains
  camera position, zoom and projection while clipping.
- Viewer FDH5 saves write a temporary file before replacing the destination,
  preserving source frames when resaving or recompressing the opened file.
- Restored visible rectangle feedback during on-screen set selection and the
  Object inspector's compact dock width after closing and reopening result views.
- History and main-view picking share physical node/global element ID mapping
  for clipped and mixed meshes; starting another element pick removes the
  previous click observer.
- `incompressibility="fbar"` with the total Lagrangian method (`nlgeom="TL"`)
  now uses the consistent nonsymmetric tangent for `quad4` and `hex8`.
  Without it, Newton stalled from the first increment on nearly
  incompressible materials, whatever the time step, since the missing term
  scales with the bulk modulus. The total-Lagrangian residual is now the
  pull-back of the updated-Lagrangian one, `S = J F^-1 sigma(F_bar) F^-T`
  instead of the PK2 stress of `F_bar`, so that both methods reach the same
  solution.
- Residual line-search trials now scale the incremental rotation correction
  together with the trial displacement and restore it afterward. Previously,
  corotational beams and shells used the full rotation correction for reduced
  trial steps, producing inconsistent residual evaluations and impairing
  convergence.
- The examples were reviewed against the current API. Fixed examples include
  the Stokes viscosity term of the fluid examples, the cooling phase of the
  weakly coupled thermomechanical example, the macroscopic modeling space of
  the FE2 example, the homogenized stiffness of
  `periodic_homogenization_from_scratch` (missing division by the cell
  volume), the frozen stresses of the Broberg dynamic crack example, and the
  rigid-body rotation of the bunny and cow animations. The fluid examples no
  longer prescribe conflicting velocities at the inlet and lid corners.
- The OGC examples on solid meshes, which OGC does not support, are replaced
  by a CCD/OGC comparison on shells. The IPC gyroid examples use a new mesh
  without degenerate surface edges, generated by
  `util/meshes/make_gyroid_mesh.py` (microgen `mesh_periodic` and
  `remesh_keeping_boundaries_for_fem`). It replaces
  `util/meshes/gyroid_per.vtk` and the broken `regenerate_gyroid_per.py` in
  all the gyroid examples (periodic boundary conditions, homogenization).
- `IPCContact` / `IPCSelfContact`: 3D `lin2` contact meshes, such as beam
  centerlines, are collision curves (edges only). `IPCSelfContact` uses a 3D
  `lin2` mesh directly instead of extracting its surface. With `dmin` equal
  to the fiber diameter, this models contact between equal-radius rods.
- Finite-strain Biot poromechanics. In `nlgeom="UL"` the pore-stress
  coupling now includes its geometric tangent. `nlgeom="TL"` is now the exact
  pull-back of UL and gives the same solution. The momentum coupling is
  -alpha p J C^{-1}:delta E, the storage and coupling terms of the mass
  balance carry the J of dv = J dV, and the mobility is pulled back to
  (k/mu) J C^{-1}. `PoroMechanicsSimple` now computes `lnJ`, so
  deformation-dependent permeabilities (Holmes-Mow, Kozeny-Carman) receive
  the current J.
- Poromechanics documentation page (`docs/poromechanics.rst`) and a
  Poromechanics section in the example gallery: Terzaghi consolidation
  compared with the analytical series, finite-strain consolidation of a
  Neo-Hookean skeleton, and the Taylor-Hood example.
  `PoroMechanics`, `PoroMechanicsSimple`, `PoroFluidProperties` and the
  permeability models are now listed in the API reference.
- `2Daxi` support for the poromechanics weak forms, in small strain and UL.
  The Biot coupling and the storage term include the hoop strain, all terms
  carry the 2*pi*r measure, and the UL geometric tangent of the pore stress
  includes the hoop component. New example: axisymmetric indentation of a hyperelastic soft
  tissue by a rigid spherical indenter (`RigidTie2D` and `IPCContact`),
  with poroelastic force relaxation.
- **Taylor-Hood elements built with `CombinedElement`** (quadratic `u`,
  linear pressure, e.g. `hex20`/`hex8`): the operators of the linear
  sub-element were allocated with `np.empty` and only their vertex columns
  were filled, so the mid-side columns held uninitialised memory. The
  global matrix then coupled the pressure of mid-side nodes to the
  displacement, giving wrong pressures or "numerically singular" failures
  that depended on the run (affects `PoroMechanicsSimple`,
  `PoroMechanics` and `StressEquilibriumMixed` with a linear pressure).
  The operators are now zero there, and the DOFs that no element
  interpolates (pressure at mid-side nodes) are blocked at 0
  automatically. The Taylor-Hood example now compares an undrained strip
  footing with its analytical solution.
- `PoroDarcy` in `nlgeom="UL"`: the pore-pressure gradient of the residual
  was computed on the reference mesh instead of the current one. The
  residual missed a factor of order J, while the tangent used the current
  mesh. Transient finite-strain consolidation was wrong by about the strain
  level (5 % at 5 % compression), but drained states were not affected.
- `Mechanical3D.get_H_condensed` and `get_H_plane_stress` are idempotent:
  a tangent already condensed by the law (zero rows and columns on the
  condensed slots, as returned by Simcoon >= 2.3 with `ndi < 3`) is kept
  instead of being divided by a zero block. Simcoon laws in plane stress
  (shells) and uniaxial stress (beam fibers) returned NaN or a singular
  matrix with these Simcoon versions; full 3D tangents of older versions
  are condensed as before. A UMAT law that declares condensing the reduced
  state itself (`Simcoon`, through `condensation_serves`) now hands its
  tangent over as returned: fedoo only condenses the tangents of laws that
  do not. A condensed component without stiffness (zero row and column) is
  left out of the condensation instead of raising a singular-matrix error.
- Plane-stress condensation of native elastic laws
  (`Mechanical3D.get_H_plane_stress`) releases the two transverse shear
  stresses as well as the normal one. Only the ZZ component was condensed,
  which is exact for isotropic laws and for orthotropic laws with an axis
  normal to the plane, and too stiff for a law tilted out of the plane.
  Results of the former are unchanged.
- `ShellHomogeneousNonLinear` and `ShellLaminateNonLinear` integrate the
  shell tangent again when an increment starts. A material that starts each
  increment from its elastic tangent (`use_elastic_lt`, the default of
  `Simcoon`) left the shell with the tangent of the last iteration, so the
  first iteration of an increment did not use the tangent of the material
  points. Converged results are unchanged; iteration counts may differ.

### Migration

- A `MechanicalUMAT` callback used in `2Dstress` must enforce plane stress
  itself (zero ZZ, XZ and YZ stresses) and declare it with
  `reduced_states=("2Dstress",)`; without the declaration the law is now
  refused.
- Remove `material.corate = ...` from scripts (it now warns and was never
  read). To choose
  the objective rate, set `wf.corate` on the `StressEquilibrium` weak form
  (with `nlgeom="UL"`).
- Update links to gallery pages: example pages moved from numbered folders
  (`examples/01-simple/...`) to topical ones (`examples/basic/...`).

### Planned improvements

- **Pardiso** (pypardiso, Intel): none of the solver changes above was
  measured with it. Keep the Pardiso solver across the Newton iterations and
  redo only the numerical factorization (phase 22) while the sparsity pattern
  does not change, as done for python-mumps; check the number of MKL threads
  on hybrid Intel chips; measure LDL^T against LU before extending the
  automatic symmetric factorization to Pardiso.

## [1.1.0] - 2026-10-14

### Added

- Viewer frame-count refresh during navigation and an explicit Reload button
  for ongoing FDH5 simulations. Existing all-frame limits and history plots
  remain unchanged until requested again.
- Optional shell thickness display in the viewer's Shell options for
  `tri3`/`quad4` surfaces, using saved section thickness and deformed midsurface
  normals. Supports varying thickness and mixed meshes; unused shared nodes
  are excluded from display geometry.
- Total finite-strain formulation for `nlgeom="TL"`, following the strain-space
  framework of Miehe, Apel and Lambrecht (2002). Supported Simcoon laws use
  material logarithmic strain ln U and its dual stress T in the reference
  configuration. Strain is computed directly from F; constitutive integration
  can still depend on the time increment. This requires Simcoon's total-formulation
  API and a law it supports, including supported modular materials. With
  Simcoon 2.1, unsupported laws or plane stress, TL retains the rate update.
  `weakform.kinematic_form` reports the selected formulation.
- Result fields `LogStrainU`, `LogStrainV` and `LogStressU`, and
  `StressTensorList.cauchy_to_log_stress_u` / `log_stress_u_to_cauchy`, to compare a TL
  run and a UL run with `corate="log_r"` on the same measures.
- `IPCContact` / `IPCSelfContact`: `excluded_rings` blocks self-collision
  between primitives fewer than `excluded_rings` rings apart on the contact
  surface, so that `dmin` may exceed the edge length (shell thickness larger
  than the element size).
- `IPCContact` / `IPCSelfContact`: `psd_projection=False` assembles the exact
  contact Hessian instead of ipctk's per-collision positive-semidefinite
  projection. This can improve Newton convergence but may produce an indefinite
  tangent. Projection remains enabled by default; convergence gains depend on
  the problem and solver.
- `ListBC.check` and `Problem.check_boundary_conditions` report the boundary
  conditions that can't be applied together on a dof: Dirichlet bc with
  different values, Dirichlet bc on a dof eliminated by a mpc, dof eliminated
  by several mpc and nodal force ignored on a blocked dof. The check runs the
  first time the bc are applied after the list is modified, according to
  `pb.bc.check_mode` (`"warn"` by default, `"raise"` or `"ignore"`).
- Optional analytical corotational tangents for standard two-node beams in
  2D/3D and FI/SRI/MITC shells in updated Lagrangian geometry. Enable the
  keyword-only `consistent_tangent=True` constructor option on
  `BeamEquilibrium`, `PlateEquilibrium` or `PlateEquilibriumFI`. The
  historical tangent remains the default. Consistent tangents include changing
  geometry, interpolation and frame rotations, and may be nonsymmetric.
  The shell option excludes TL and manually split weak forms; alternative beam
  interpolations retain their historical tangent. Beam materials remain
  isotropic linear elastic, and the beam option is read-only after construction.
  Consistent tangents can substantially increase assembly cost, particularly
  for shells; their convergence benefit depends on the problem.
- Beam section stress/strain recovery at normalized `(y, z)` coordinates.
  `BeamStressList` and `BeamStrainList` support offline recovery; strain from
  `BeamStrain` uses beam kinematics without Poisson contraction. Standard
  sections provide transverse shear distributions and torsion recovery,
  including the rectangular Saint-Venant solution. Generic sections require
  suitable geometry/warping information for recovery.
- Configurable beam and shell `output_points` and `n_points`, with a separate
  section-point axis in saved tensors. Homogeneous linear shells sample
  bottom/middle/top by default, nonlinear shells use thickness integration
  points, and linear laminates include both sides of each interface.
- Dataset `beam_options` and `shell_options` for stored/recomputed fields,
  local/global coordinates, individual section points and reductions.
  `abs_max`, the beam default, returns the nonnegative largest magnitude.
  `signed_abs_max` retains the selected value's sign, choosing the first point
  for magnitudes tied within relative tolerance 1e-9. Both propagate NaNs.
  `max` and `min` select algebraic extrema and retain the sign. Full tensors
  are reduced componentwise; scalar invariants are evaluated at each point
  before reduction. A componentwise envelope is not a tensor at one physical
  point, and invariants computed from it are not guaranteed conservative.
- Automatic shell read selection: with no reduction or explicit point/index,
  use the sole saved thickness point, otherwise the top face. This also applies
  after reloading. Nonlinear stresses are interpolated within each layer and
  linearly extrapolated to its boundaries by default; set
  `shell_options.update(extrapolate=False)` for nearest-IP boundary values.
  Extrapolated stresses are estimates, and stored-point reductions use the
  actual saved values.
- Numeric section metadata and local-frame outputs for saved recovery. FDH5
  stores section descriptions and varying properties per submesh/frame;
  legacy NPZ/FDZ files preserve field metadata in an optional JSON entry.
  `set_beam_section` attaches section information to existing datasets.
  Linear shell distributions can be reconstructed from two saved points.
  Mixed beam/shell/solid results preserve ordinary continuum fields.
- Viewer Beam and Shell options dialogs with section previews, point/index/
  extrema selection, source preferences, submesh selection and local/global
  coordinates. Recovered tensors use global components when frames are
  available. Sampling controls respect fixed/custom point sets. Add
  `add_output(..., private=True)` and Show internal fields; private recovery
  arrays are excluded from PyVista mesh export.
- IPC minimum separation through `dmin` on `IPCContact`, `IPCSelfContact`,
  `RigidBody.set_static_obstacle` and `RigidBody.set_static_plane`. The default
  is zero; nonzero offsets are not supported with OGC.
- `IPCContact` / `IPCSelfContact` support `use_area_weighting` for the
  convergent area-weighted IPC formulation.
- `RigidBody.set_static_plane` provides IPC contact with an analytic plane,
  including minimum separation and conservative CCD, without dependence on a
  meshed obstacle's discretization.

### Changed

- Boundary conditions sharing some dof: the generalized forces of several
  Neumann bc are summed. A node repeated inside a single bc is still counted
  once. For Dirichlet bc, the last one in the list is still applied, and a
  Dirichlet bc prevails over a Neumann bc on the same dof.
- `nlgeom="TL"` and `nlgeom="UL"` now select the constitutive formulation as
  well as the configuration. Eligible TL models use the total formulation
  (ln U and its dual stress); UL uses the rate formulation with
  `weakform.corate`. Setting an explicit `corate` in TL raises at initialization
  only when the law runs the total formulation. TL models using the fallback
  rate formulation still accept `corate`. TL results can change for noncoaxial
  stress/stretch loading, such as plastic shear or off-axis anisotropy.
- `IPCContact` stores true minimum distances between contact primitives
  (ipctk returns squared distances). The adaptive barrier-stiffness update
  and the proximity safeguards act on the gap above `dmin`, compared with
  `dhat` as documented.
- `Problem.get_results` and `add_output` now default to `position=None`
  instead of 1, saving all configured beam/shell points. Shell Stress/Strain
  storage has shape `(6, n_thickness_points, n_locations)`. Mixed beam/shell
  tensor output requires `position=None`; use the respective dataset options
  for subsequent selection.
- Shell drilling penalties use a fixed initial membrane shear stiffness scale
  for both historical and consistent tangents, including nonlinear sections,
  instead of following the current stiffness.
- Rectangular beam torsional stiffness uses a Saint-Venant series rather than
  the previous polynomial approximation.
- Unavailable section recovery follows `ignore_missing`. Mixed assemblies keep
  fields provided by any submesh; a field unavailable everywhere raises
  `NameError` unless `ignore_missing=True`. Invalid positions remain errors.
- Mesh import uses [meshlane](https://github.com/simvia-tech/meshlane) when
  installed and falls back to meshio otherwise. The `io` extra installs
  `meshlane>=5.5.0` instead of meshio.
- Require Simcoon >= 2.1. UMAT callbacks receive `start` and the selected string
  `corate` explicitly, replacing the adapter's temporary call attributes and
  older-version signature detection. The adapter handles
  `work_correction`, `tangent_output` and conversion of the rate name to
  Simcoon's numeric code.
- The lattice beam example explicitly enables its consistent tangent for
  large-deformation convergence. The `tube_compression` example uses
  `IPCSelfContact` (ipctk >= 1.6) instead of penalty self-contact.
- Quick Start now uses current mesh/assembly APIs and runnable object names,
  retrieves stiffness after initialization, and recommends the Fedoo viewer
  with `fedoo[plot,gui]`. VTK export remains available for external viewers.

### Fixed

- Viewer node picking on thickened shells maps top/bottom display points to
  original node ids and reads the displayed field under the current section
  selection. Gauss-point values retain discontinuities; Element displays
  report adjacent element values at shared nodes.
- FDH5 output retries temporary file-lock conflicts with a live viewer instead
  of failing immediately. Eager mesh/frame reads use one short-lived handle;
  HDF5 locking remains enabled. Retries are bounded, and unrelated I/O errors
  still raise immediately.
- A distributed load added with `pb.bc.add` (`Pressure`, `SurfaceForce`,
  `DistributedForce`) no longer erases the Neumann bc defined before it, and
  two Neumann bc on the same dof no longer overwrite each other.
- In multi-step problems, the start value of a nodal Neumann bc no longer
  includes the forces applied by the other bc on the same dof.
- `MPC` docstring: the constraint equation is
  `sum(factor * dof) + constant = 0`.
- Analytic-plane CCD explicitly enforces the requested minimum distance,
  which IPC Toolkit 1.6 otherwise ignores for plane-vertex sweeps.
- IPC proximity safeguards compare the remaining linear gap above `dmin`
  with `dhat`, rather than comparing a squared distance with a length.
- Correct the `Iyy`/`Izz` assignments of non-square `BeamRectangular` sections:
  `a` is along local y and `b` along local z.
- Use the polar area moment `Iyy + Izz` for beam axial rotary inertia instead
  of the Saint-Venant torsion constant `Jx`. Torsional stiffness remains `G*Jx`.
- Beam assembly resolves its symmetry default during initialization and avoids
  the symmetric shortcut for coupled interpolations or consistent tangents,
  preserving explicitly configured symmetry settings.
- Correct the 3D beam frame update so rigid axial rotation produces no spurious
  local nodal rotation and the bending axes follow the section orientation.
- Correct the shell frame update with `true_drilling_rotation=False`: rigid
  rotation no longer produces spurious membrane strains or drilling reactions.
- Make shell thickness strain `epsilon0 - z*kappa` consistent with the existing
  curvature definition. Correct face stress signs, nonlinear material-point
  kinematics, laminate membrane/bending coupling (`-B`) and distribution plots.
- Correct finite-strain strain rotation for native anisotropic elastic laws.
- Committing a finite-strain increment no longer rotates an already current
  Cauchy stress a second time. History transport is handled by the constitutive
  update for the next increment.
- Tensor principal-value/direction routines support additional section-point
  axes instead of assuming a single point axis.
- Rigid-body CCD accounts for curved rotation paths, preventing complete
  revolutions from bypassing collision checks. The line search retains its
  curvature margin and physical offset.
- IPC contact in `2Daxi` consistently weights residual, tangent, energy and
  automatic barrier stiffness by `2*pi*r`. Unsupported OGC use raises an error.
- IPC friction uses incremental slip rather than absolute positions and is
  lagged over the time increment. Correct the ipctk 1.6 barrier-stiffness and
  friction-coefficient arguments.
- Static rigid obstacles register CCD by default, preventing steps from moving
  a body through an obstacle beyond the contact activation distance.

### Migration

- Shell output now saves all configured thickness points by default. Pass
  `position=1` to save only the top face. Raw stored tensors include a
  thickness-point axis; use `DataSet.get_data` and `shell_options` to select
  a `(6, n_locations)` tensor or a scalar envelope. Beam output positions are
  normalized `(y, z)` pairs, not scalar thickness coordinates.
- Corrected rectangular bending inertias and shell thickness signs can change
  existing results. Recompute affected beam, asymmetric-laminate or nonlinear
  shell analyses; nonlinear shell drilling penalties also use the fixed
  initial stiffness scale.
- Custom UMAT callbacks and `_call_umat` overrides must accept the new
  `start` and `corate` keyword arguments, and handle `start=True` during
  initialization. Install Simcoon >= 2.1.
- For a TL model that selects the total formulation, remove explicit `corate`
  assignments (or set `corate=None`). Choose UL when an objective rate is
  intended. `kinematic_form` is selected during problem initialization.
- Use an appropriate general solver for nonsymmetric consistent tangents.
  Disabling IPC's PSD projection can also require an indefinite solver;
  explicitly forcing positive-definite factorization is then unsuitable.

## [1.0.1] - 2026-10-01

### Added

- `CompositeUD` accepts `degrees=False` to specify fiber angles in radians;
  angles remain in degrees by default.
- The Simcoon UMAT adapter uses `corate` and direct `tangent_output` when the
  installed Simcoon supports them, while retaining Fedoo's box-tangent
  conversion for older versions. Simcoon step-cut requests now enter Fedoo's
  failed-increment handling.

### Fixed

- Preserve state returned by Simcoon UMAT initialization, with user-assigned
  `set_initial_statev()` components taking precedence. Initialization is
  distinguished from Newton updates at time zero. Assembly reset clears
  initial-state metadata; reapply initial values before reinitializing.
- Nonlinear force recovery uses the evaluated residual, including inertia and
  damping, and refreshes it after vector updates and rollback. Linear implicit
  dynamics retain the completed step's force balance. Explicit dynamics recover
  the solved system's balance on demand, including diagonal mass operators,
  without storing force snapshots. Consistent-mass central difference includes
  prescribed accelerations in the free equations.
- The Newton force criterion evaluates residuals even with a zero force reference.
- Rigid-body forces and torques are applied through constant Neumann conditions,
  keeping them separate from contact and inertia in the assembled residual.
  This preserves a nonzero current force reference in free-body dynamics,
  without retaining normalization from earlier Newton iterates.
- Finite-strain Simcoon laws that do not convect their own material axes now
  follow the rotating material frame, and tangent conversion uses the selected
  corotational rate in both TL and UL formulations.
- `CompositeUD` now rotates its stiffness matrix for a single nonzero angle
  as well as for arrays of Gauss point angles.
- The viewer's Plot Over Line now samples the currently displayed field and
  component after plot changes.
- Plot Over Line endpoints persist per view when its dialog is reopened or the
  active view changes. Duplicated views inherit the points independently.

## [1.0.0] - 2026-09-22

### Added

- **`incompressibility` attribute of `StressEquilibrium`** (also a constructor
  argument) to select the treatment of volumetric locking: `None` (default,
  unchanged behavior), `"auto"`, `"mean_dilatation"`, `"sri"` or `"fbar"`.
- **Mean dilatation method** (`incompressibility="mean_dilatation"`): B-bar
  formulation based on a volume-weighted projection of the dilatation,
  equivalent to an element-wise discontinuous pressure eliminated at the
  element level. It supports small strain and updated Lagrangian formulations
  in 3D and plane strain, with a consistent tangent when geometric stiffness
  is enabled.
- **`Modal` problem** for linear free-vibration eigenvalue analysis of
  constrained and free-free systems. Computed modes are mass-normalized, and
  their mode indices, eigenvalues, angular frequencies, and frequencies can be
  written to result files.
- **`LinearBuckling` problem** for eigenvalue buckling analysis about a
  preloaded state, with critical load factors and buckling modes available in
  result files.
- **`Problem.clear_outputs`** for changing registered outputs between stages
  of chained analyses. FDH5 output also supports explicit `"overwrite"`,
  `"append"`, and `"error"` write policies.
- **`Problem.set_solver(..., symmetric=True)`** to request a
  symmetric-indefinite direct factorization: Pardiso `mtype=-2` and standalone
  MUMPS `sym=2`, with the appropriate stored triangle passed to each backend.
  SciPy/UMFPACK, PETSc and user-supplied solvers keep their general path, and
  the choice is propagated through factorization reuse. The caller is
  responsible for the symmetry of the reduced matrix.
- **`ignore_missing` output option** for `Problem.add_output` and
  `Problem.get_results`. Unavailable fields can now be omitted when a common
  output list is shared by constitutive laws with different state variables.
- An advanced gallery example comparing standard, mean-dilatation, F-bar and
  reduced-integration treatments of nearly incompressible plasticity.

### Changed

- Require the stable Simcoon release >= 2.0.1, replacing the beta dependency
  >= 2.0.0b1 used in Fedoo 1.0.0b2.
- Plane-strain incompressibility methods now retain the three-dimensional
  volumetric/deviatoric split: the assumed `zz` strain receives one third of
  the volumetric correction, and finite-strain mean dilatation uses the cube
  root scaling of the full assumed deformation gradient. Incompressibility
  options are ignored for plane-stress models.
- **Solid constitutive laws now follow a single documented finite-strain
  convention**: they return true Cauchy stress and an unnormalized
  corotational Kirchhoff ("box") tangent. `StressEquilibrium` converts that
  tangent centrally to `dS/dE` in TL or to the spatial Lie tangent in UL. The
  conversion can be bypassed with `convert_tangent=False` when a law already
  supplies the formulation tangent.
- **`StressEquilibrium.geometric_stiffness` now defaults to `None`**, meaning
  enabled for finite-strain tangent conversion and disabled in small strain.
  Explicit `True` and `False` values continue to override the default.
- **Native elastic laws in finite strain** now return Cauchy stress `tau / J`
  and use the same documented tangent convention as solid UMATs.
- **`ElastoPlasticity` in finite strain** now returns Cauchy stress `tau / J`.
- **`Heterogeneous`** forwards the finite-strain setting to every phase
  sub-assembly.
- **`Assembly.assume_sym` defaults to `None`** until the weak form resolves its
  formulation-dependent default during initialization. An explicit value set
  before initialization is preserved.
- Removed the dedicated `StressEquilibriumBbar` and `StressEquilibriumFbar`
  weak forms. Use `StressEquilibrium(..., incompressibility="sri")` and
  `StressEquilibrium(..., incompressibility="fbar")`, respectively.
- Removed the `StressEquilibrium.fbar` compatibility property. Select F-bar
  exclusively with `incompressibility="fbar"`.
- Updated-Lagrangian use of the legacy `incompressibility="sri"` method now
  emits a warning because its finite-strain formulation is not consistent.
- Incompressibility warnings are emitted independently of `Problem.print_info`
  and can be controlled with the standard Python warnings filters.
- Gauss-point-to-node conversion now uses a dedicated extrapolation matrix:
  full and over-integration use a pseudo-inverse, while reduced-integration
  elements use an independent reduced monomial basis. The mesh documentation
  clarifies the `"mean"` conversion method.
- `Modal.set_solver` and `LinearBuckling.set_solver` now configure their
  generalized eigensolver independently from linear-system solvers. The
  automatic, sparse `eigsh`, and dense `eigh` strategies are available, with
  persistent ARPACK options and per-solve mode counts and target shifts.
- Registering an output with `Problem.add_output` now requests automatic
  result writing from high-level solve methods. Modal and buckling analyses
  write one frame per mode.
- The documentation workflow no longer depends on the external `vtk-osmesa`
  package index or installs `microgen` for excluded gallery examples.

### Fixed

- The small-strain F-bar method now evaluates the volumetric strain at the
  element centroid.
- **F-bar tangent matrix.** The former implementation modified the stress but
  omitted the variation of the volume change at the element center. The
  consistent term is now included for `quad4` and `hex8`, uses the 1/3 factor
  associated with Fedoo's Lie tangent, and is no longer inadvertently
  symmetrized.
- `Mesh.get_volume` and `Mesh.get_element_volumes` now honor their `n_elm_gp`
  argument.
- Corrected the `Mechanical3D` symmetric-product indexing, which used
  `H[2][j]` where `H[j][2]` was required.
- Assembly caches now distinguish modeling spaces, preventing variable-rank
  mappings and change-of-basis matrices from being reused incorrectly between
  models, such as consecutive 3D and 2D beam examples.
- Bubble-enriched line and triangle elements now use their geometry element
  when constructing Gauss-point extrapolation matrices.
- Finite-strain weak forms now own and initialize the deformation-gradient
  field for the complete assembly before heterogeneous constitutive laws are
  initialized.
- `NonLinear.to_start` re-assembles the tangent matrix after restoring a
  failed increment instead of retaining the diverged iterate's matrix.
- The general MUMPS path remains compatible with releases whose `Context`
  constructor has no `sym` argument; requesting symmetric factorization on
  such a release raises `NotImplementedError`.
- The API documentation for `ElasticAnisotropic` and `ElasticIsotrop` is
  rendered again, and `Heterogeneous` is listed in the constitutive-law
  reference.
- Contact gallery examples now constrain initially detached indenters against
  rigid-body rotation, select only valid penalty-contact slave nodes, and use
  nonlinear-solver limits suitable for contact-pair changes.
- Periodic-composite, plasticity, thermal post-processing and fluid-mechanics
  examples were corrected and made self-contained where practical.

### Migration — `convert_tangent` in stress-equilibrium constructors

`convert_tangent` is inserted before `name` in `StressEquilibrium`,
`StressEquilibriumRI`, `StressEquilibriumMixed`, and the poromechanics momentum
weak forms. For `StressEquilibrium`, it follows `incompressibility`. Code that
passed a weak-form name positionally must use the keyword form:

```python
# before
wf = fd.weakform.StressEquilibrium(material, None, "my_weakform")
# after
wf = fd.weakform.StressEquilibrium(
    material, incompressibility=None, name="my_weakform"
)
```

A finite-strain law written against the previous behavior must return true
Cauchy stress. Divide by `J = det(F)` when the law integrates Kirchhoff stress.

## [1.0.0b2] - 2026-09-11

### Added

- **Material local frames for mechanical constitutive laws.** Uniform, nodal,
  elemental, and Gauss-point rotations can be supplied as matrices or SciPy /
  simcoon rotations. Anisotropic laws are transformed between material and
  global coordinates, including material-frame transport in finite strain.
- **`MechanicalUMAT`**, a generic corotational user-material base class that
  handles the Fedoo constitutive lifecycle, frame transformations, stress and
  tangent conversion, labeled properties and state variables, and initial
  state-variable values defined independently on each assembly with
  `set_initial_statev`.
- **Simcoon modular-material construction** through `Simcoon.from_modular`,
  with generated property and state-variable labels.
- **Assembly-level beam and shell frame control**, including per-node,
  per-element, and per-Gauss-point guides and projection onto the geometrical
  tangent or normal.
- **Local-frame mesh operations.** `extrude` can orient a profile from path
  frames, `thicken` creates solids from shell meshes using explicit or
  automatically oriented nodal normals, and cylindrical-frame generation is
  exposed from `fedoo.mesh`.
- **`Problem.set_dof`** for assigning scalar, vector, global, or complete DOF
  fields with problem-specific storage handling.
- A user-development guide covering custom weak forms, `MechanicalUMAT`, and
  advanced `Mechanical3D` constitutive laws.

### Changed

- Simcoon laws and the pedagogical `ElastoPlasticity` law now use the common
  `MechanicalUMAT` lifecycle. Isotropic laws skip unnecessary material-frame
  transformations.
- Constructor argument ordering is consistent across constitutive laws,
  constraints, and related helpers. Thermal weak forms remain unnamed unless
  a name is supplied explicitly instead of inheriting the material name.
- Material frames are owned by constitutive laws and assemblies rather than
  meshes, avoiding ambiguous nodal or element storage when integration rules
  vary.
- **Energy-based artificial damping now decreases more conservatively.** Its
  coefficient can fall by at most a factor of two after one converged
  increment, preventing a noisy incremental-energy estimate near an
  instability from abruptly removing most of the stabilization.
- **`NonLinear.add_line_search` gained a `mode` argument** with three policies:
  `"natural"` (new default), `"minimize"` (the previous residual-descent
  behavior, with `method`) and `"safeguard"` (kinematic validity filter only,
  `det F > 0`). The default `"natural"` mode accepts a trial step when
  EITHER the classical Armijo test on `‖R‖` passes OR Deuflhard's
  affine-invariant test on the *simplified Newton correction*
  `K⁻¹ R(u + α dX)` does (one back-substitution per trial, the factorization
  of the current tangent being reused; accepted when this correction is
  smaller than the current one). The second merit, measured in displacement
  space, is invariant to the scaling of the equations and does not strangle
  the large legitimate steps of soft modes under force control (which
  inflate `‖R‖` without being bad steps); the first one remains the proven
  throttle against penalty-contact or plastic overshoot. `ls_mode` can also
  be set through `set_nr_criterion`.
  Factorization reuse (`set_reuse_factorization`) is enabled automatically
  for the default direct solver.
- **`NonLinear.add_line_search` gained an `apply_to_bc` argument**, defaulting
  to `True`. Pending prescribed-displacement increments are scaled only when
  required to maintain valid kinematics; residual and natural acceptance tests
  resume after the complete increment has been applied. Set `apply_to_bc=False`
  to apply it in one full step without this safeguard. Custom callbacks keep
  direct control of their returned alpha.
- The experimental `eigenvalue_shift` nonlinear-solver option and its
  `eigenvalue_shift_factor` / `eigenvalue_assume_sym` parameters were removed.
  The spectral estimate operated on the unreduced matrix, handled MPCs
  inconsistently, added substantial cost, and did not improve the measured
  nonlinear benchmarks.

### Fixed

- Movie export now replaces the previous plot actor at every frame instead of
  accumulating prior images.
- Finite-strain anisotropic updates now consistently transform kinematic,
  stress, rotation-increment, and tangent quantities between material and
  global frames.
- Line search no longer returns an untested minimum step when every trial
  produces invalid kinematics. It now searches down to a very small step and,
  if none is valid, reports a failed increment through the normal time-step
  reduction machinery. Natural line search falls back to its last valid trial
  when no acceptance test succeeds.
- Natural line search now releases factorization reuse when it is removed or
  replaced by another built-in mode. A factorization context subsequently
  installed by the user is preserved. Cached factorizations are also
  invalidated when `apply_boundary_conditions` changes the constraint
  reduction matrix, not only when `set_A` changes the system matrix.
- `NonLinear`: the `elastic_initial_guess` / `force_elastic_matrix_next_iter`
  options re-assembled the elastic matrix but never handed it to the elastic
  prediction (a no-op beyond the first increment); they now refresh the
  tangent.
- `NonLinear` with a `fd.time` integrator: the elastic prediction reused the
  tangent of the previous increment even after the time step changed. A
  transient tangent carries the `1/(beta dt^2)` inertia term, so that matrix
  is wrong by `(dt_prev/dt)^2` -- a factor 16 after the standard x0.25 cut,
  i.e. exactly when the solver is already struggling. The tangent is now
  refreshed when `dt` changed (`set_start`/`to_start` have just re-assembled
  it at the new step, so this only installs that matrix). Measured on a
  plastic dynamic bending case with repeated cuts: 12 increments completed
  instead of 5. Static problems and the legacy `ImplicitDynamic` weak form
  are unaffected.
- `NonLinear` with `adaptive_stiffness`: the iterate kept for the "redo the
  last iteration" rollback was saved once the error had already risen, so the
  rollback restored the bad iterate it was meant to undo. The last iterate
  that actually improved the error is now kept instead. Measured on
  `tube_compression`: 773 Newton iterations instead of 860 (and 779 instead
  of 815 with the residual-descent line search).
- `NonLinear` with `adaptive_stiffness`: the "safe" elastic matrix `KE` was
  read from the reference assembly, i.e. under `nlgeom="UL"` the matrix of
  the undeformed configuration (and, for an assembly sum, without the contact
  block) for the whole run. When the divergence guard restarted an increment
  with `set_A(KE)`, that matrix stayed installed across the time-step cuts:
  every retry then failed at its first iteration with an infinite error, down
  to `dt_min`. This made the `tube_compression` example abort at the contact
  folds (reproducibly single-threaded, run-dependent otherwise). `KE` is now
  read from the current assembly.
- **fedoo now requires `simcoon >= 2.0.0b1`** (previously `>= 1.14`). fedoo 1.0
  targets the simcoon 2.0 series, whose first release is the `2.0.0b1` beta.

### Migration — simcoon 2.0 `tangent_mode`

simcoon 2.0 **renumbered** the `umat()` tangent-operator enum. The mapping is:

| meaning                              | pre-2.0 | 2.0 |
| ------------------------------------ | :-----: | :-: |
| none (elastic operator)              |    –    |  0  |
| continuum tangent (default)          |    0    |  1  |
| Simo–Hughes algorithmic (consistent) |    1    |  2  |

fedoo's `Simcoon` law now defaults to `tangent_mode = 1` (continuum), preserving
the pre-2.0 numerical behavior and robustness. The algorithmic tangent stays
available as an explicit opt-in via `material.tangent_mode = 2`.

**Action required:** any code that passed **integer literals** for
`tangent_mode` must re-map them: **old `0` → `1`, old `1` → `2`**. Note that
`tangent_mode = 0` now selects *no* tangent (the elastic operator), which will
silently degrade convergence/accuracy if used unintentionally.
