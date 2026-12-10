Thermo-mechanical analysis
==========================

fedoo solves the equilibrium of a solid and its heat equation together
(monolithic coupling). The unknowns are the displacement
:math:`\mathbf{u}` and the absolute temperature :math:`T` (variable
``Temp``). The coupling goes both ways:

* the temperature changes the stress (thermal expansion, temperature
  dependent behaviour);
* the deformation produces or absorbs heat (thermoelastic effect, dissipation
  of an inelastic law).

The thermo-mechanical constitutive laws are those of Simcoon
(``simcoon.umat_T``), served by
:py:class:`fedoo.constitutivelaw.SimcoonThermoMechanical`. Coupled analysis
supports 3D and plane-strain solids, in small or finite strain.

Quick start
-----------

A coupled problem sums the mechanical and thermal weak forms with the **same
material instance**. The following script heats the free end of a clamped
bar::

    import fedoo as fd

    fd.ModelingSpace("2Dplane")  # plane strain
    mesh = fd.mesh.rectangle_mesh(nx=21, ny=5, x_max=0.02, y_max=0.004)

    rho, cp, E, nu, alpha, k, T0 = 2700.0, 900.0, 70e9, 0.3, 23e-6, 180.0, 293.15
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        "ELISO", [rho, cp, E, nu, alpha], thermal_conductivity=k
    )
    wf = fd.weakform.StressEquilibrium(material) + fd.weakform.HeatEquation(material)
    assembly = fd.Assembly.create(wf, mesh)

    pb = fd.problem.NonLinear(assembly)
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_dof("Temp", T0)  # initial temperature, in kelvin

    pb.bc.add("Dirichlet", "left", "Disp", 0)
    pb.bc.add("Dirichlet", "left", "Temp", T0, start_value=T0)
    pb.bc.add("Dirichlet", "right", "Temp", T0 + 50, start_value=T0)

    pb.nlsolve(dt=0.1, tmax=1.0, update_dt=False)
    temperature = pb.get_temp()

Four points are specific to a coupled problem:

* **One assembly.** Mechanics and heat must be assembled together: call
  ``fd.Assembly.create`` on the summed weak form. The two weak forms then
  share the Gauss-point state of the material, which carries the coupling
  terms. The same coupled material in two assemblies created separately and
  then added raises ``ValueError``. Heat and mechanics with two different
  materials (a mechanical law and plain ``ThermalProperties`` for instance)
  remain possible: the problem is then solved without coupling terms and a
  ``UserWarning`` says so.
* **Kelvin.** The temperature field and ``reference_temperature`` are
  absolute temperatures in kelvin, never degrees Celsius: the heat produced
  by the deformation is proportional to the absolute temperature. They must
  stay strictly positive. A nonpositive initial temperature raises
  ``ValueError``; a nonpositive Newton iterate is a failed increment and the
  time step is reduced.
* **Initial temperature.** It is mandatory: without
  ``pb.set_dof("Temp", T0)`` the initialization raises ``ValueError``. A
  prescribed temperature takes ``start_value``, otherwise its ramp starts
  from zero.
* **Time integrator.** The heat equation is transient:
  ``FIRST_ORDER``/``BackwardEuler`` must be attached to the problem, and the
  time is a physical time.

The example :ref:`sphx_glr_examples_thermal_thermomechanical_monolithic.py`
is the complete version of this script, with its results.

Theory
------

Assumptions and notation
~~~~~~~~~~~~~~~~~~~~~~~~

* Stresses and strains are positive in tension. Voigt order is
  ``XX, YY, ZZ, XY, XZ, YZ``.
* Heat is conducted by Fourier's law with a constant conductivity. There is
  no volumetric heat source other than the one of the material.
* Densities, capacities and heat sources are per unit *reference* volume.

.. list-table::
   :header-rows: 1
   :widths: 15 50 35

   * - Symbol
     - Meaning
     - fedoo
   * - :math:`\mathbf{u}`
     - displacement
     - ``DispX``, ``DispY``, ``DispZ``
   * - :math:`T`
     - absolute temperature
     - ``Temp``
   * - :math:`T_{\mathrm{ref}}`
     - stress-free temperature
     - ``reference_temperature``
   * - :math:`\rho`, :math:`c_\sigma`
     - density, specific heat at constant stress
     - ``props[0]``, ``props[1]``
   * - :math:`\boldsymbol{\alpha}`
     - thermal expansion tensor
     - properties of the law
   * - :math:`\mathbf{k}`
     - thermal conductivity
     - ``thermal_conductivity``
   * - :math:`\eta`
     - entropy per unit volume
     - kept by the law
   * - :math:`r`
     - heat source per unit volume
     - ``assembly.sv["HeatSource"]``

Local equations in small strain
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Equilibrium and stress.** The stress balances the external loads,
:math:`\mathrm{div}\,\boldsymbol{\sigma} = \mathbf{0}` (plus inertia in
dynamics), and it is given by the law from the strain, the temperature and
the internal variables. For a thermoelastic law of stiffness
:math:`\mathbf{L}`,

.. math::

   \boldsymbol{\sigma} = \mathbf{L} : \big( \boldsymbol{\varepsilon}
   - \boldsymbol{\alpha}\, (T - T_{\mathrm{ref}}) \big).

**Entropy.** The laws derive from a Gibbs energy, whose temperature
derivative is the entropy. For a thermoelastic law,

.. math::

   \eta = \rho c_\sigma \ln \frac{T}{T_{\mathrm{ref}}}
   + \boldsymbol{\alpha} : \boldsymbol{\sigma}.

The first term is the heat stored by the capacity, the second one is the
thermoelastic coupling: it is the same tensor :math:`\boldsymbol{\alpha}`
that expands the solid and that makes the deformation exchange heat. The
capacity :math:`c_\sigma` (``props[1]``) is the one at constant stress,
:math:`T\, \partial\eta/\partial T` at fixed stress. At fixed strain the
capacity is lower,

.. math::

   \rho c_\varepsilon = \rho c_\sigma - T\, \boldsymbol{\alpha} : \mathbf{L}
   : \boldsymbol{\alpha},

that is :math:`\rho c_\sigma - 9 K \alpha^2 T` for an isotropic solid of bulk
modulus :math:`K` and linear expansion :math:`\alpha`. An inelastic law adds
the contribution of its internal variables to :math:`\eta`.

**Heat equation.** With the heat flux of Fourier's law,
:math:`\mathbf{q} = -\mathbf{k}\, \nabla T`, and the dissipation
:math:`\mathcal{D} \geq 0` of an inelastic law, the balance of entropy reads

.. math::

   T \dot\eta = \mathcal{D} - \mathrm{div}\,\mathbf{q}.

For the thermoelastic law this is the usual heat equation with one more
term, the thermoelastic source:

.. math::

   \rho c_\sigma \dot T = \mathrm{div}(\mathbf{k}\, \nabla T)
   - T\, \boldsymbol{\alpha} : \dot{\boldsymbol{\sigma}}.

fedoo writes it as a conduction problem with a heat source given by the law,

.. math::

   \mathrm{div}\,\mathbf{q} = r, \qquad r = \mathcal{D} - T \dot\eta.

The source :math:`r` *includes the thermal storage*: the heat equation of a
coupled material has no separate capacity term.

**What the coupling does.** Without conduction and without dissipation,
:math:`\dot\eta = 0`: an elastic solid loaded quickly changes temperature at
constant entropy. A tensile stress cools it, a compressive stress heats it
(Kelvin's formula, for an isotropic solid):

.. math::

   \Delta T \approx -\frac{T\, \alpha\, \Delta(\mathrm{tr}\,\boldsymbol{\sigma})}
   {\rho c_\sigma}.

The effect is small for metals (a fraction of a kelvin under elastic
loading), which is why the problem is often solved one way only (see
`Uncoupled and staggered analyses`_). It is not small when the law
dissipates: plasticity, viscoelasticity and phase transformation turn
mechanical work into heat through :math:`\mathcal{D}`.

A coupled problem is nonlinear even with a linear elastic law in small
strain, because the source is proportional to :math:`T`.

Heat of an increment
~~~~~~~~~~~~~~~~~~~~

The law integrates the source over the time increment. Simcoon returns the
heat of the increment,

.. math::

   R = \Delta\gamma - \bar T\, (\eta_{n+1} - \eta_n), \qquad
   \bar T = \frac{T_{n+1} - T_n}{\ln (T_{n+1} / T_n)},

with :math:`\Delta\gamma` the dissipation of the increment and
:math:`\bar T` the logarithmic mean of the temperatures at its two ends.
fedoo uses the rate :math:`r = R / \Delta t`. This discretization has three
properties:

* the heat stored by a stress-free increment is exactly
  :math:`\rho c_\sigma (T_{n+1} - T_n)`, whatever its size: conduction
  conserves the energy;
* an adiabatic elastic increment keeps the entropy, and a closed elastic
  cycle returns to its initial temperature;
* in dynamics, the energy balance of the coupled problem converges at second
  order in the time step.

The exactness of the stored heat relies on a capacity :math:`c_\sigma` that
does not depend on the temperature, which is the case of the Simcoon laws.

Weak forms
~~~~~~~~~~

:math:`\delta\mathbf{u}` and :math:`\delta T` are the test fields. In small
strain,

.. math::

   \int_\Omega \boldsymbol{\sigma} : \delta\boldsymbol{\varepsilon}\; dV
   = W_{\mathrm{ext}}(\delta\mathbf{u}),

.. math::

   \int_\Omega \nabla\delta T \cdot \mathbf{k}\, \nabla T\; dV
   - \int_\Omega \delta T\; r\; dV
   = -\int_{\partial\Omega} \delta T\; \mathbf{q} \cdot \mathbf{n}\; dA.

The first equation is :py:class:`~fedoo.weakform.StressEquilibrium`, the
second one :py:class:`~fedoo.weakform.HeatEquation`. The law is evaluated
once per Gauss point and gives :math:`\boldsymbol{\sigma}` to the first and
:math:`r` to the second.

Boundary conditions
~~~~~~~~~~~~~~~~~~~

* **Prescribed temperature**: a ``Dirichlet`` condition on ``Temp``, with
  ``start_value`` equal to the temperature at the start of the analysis.
* **Insulated face**: zero flux is the natural condition of the heat
  equation. Nothing has to be prescribed.
* **Prescribed heat flux**: the right-hand side of the heat equation is the
  heat entering the domain per unit time. A ``Neumann`` value on ``Temp`` is
  therefore a nodal heat inflow, positive when it heats the solid.
* **Mechanical conditions** are those of any mechanical problem.

Discrete system
~~~~~~~~~~~~~~~

With :math:`\mathbf{u} = \mathbf{N}_u \mathbf{U}`,
:math:`T = \mathbf{N}_T \mathbf{\Theta}`,
:math:`\boldsymbol{\varepsilon} = \mathbf{B}\mathbf{U}` and
:math:`\nabla T = \mathbf{G}\mathbf{\Theta}`, each Newton-Raphson iteration
solves

.. math::

   \begin{bmatrix}
   \mathbf{K}_{uu} & \mathbf{K}_{uT} \\
   \mathbf{K}_{Tu} & \mathbf{K}_{TT}
   \end{bmatrix}
   \begin{bmatrix} d\mathbf{U} \\ d\mathbf{\Theta} \end{bmatrix}
   = -
   \begin{bmatrix} \mathbf{R}_u \\ \mathbf{R}_T \end{bmatrix},

where the four blocks come from the four tangent operators of the law:

.. math::

   \mathbf{K}_{uu} = \int \mathbf{B}^T
   \frac{\partial\boldsymbol{\sigma}}{\partial\boldsymbol{\varepsilon}}
   \mathbf{B}\; dV, \qquad
   \mathbf{K}_{uT} = \int \mathbf{B}^T
   \frac{\partial\boldsymbol{\sigma}}{\partial T} \mathbf{N}_T\; dV,

.. math::

   \mathbf{K}_{Tu} = -\int \mathbf{N}_T^T
   \frac{\partial r}{\partial\boldsymbol{\varepsilon}} \mathbf{B}\; dV, \qquad
   \mathbf{K}_{TT} = \int \mathbf{G}^T \mathbf{k}\, \mathbf{G}\; dV
   - \int \mathbf{N}_T^T \frac{\partial r}{\partial T} \mathbf{N}_T\; dV.

For the thermoelastic law,
:math:`\partial\boldsymbol{\sigma}/\partial T = -\mathbf{L} :
\boldsymbol{\alpha}` and :math:`\partial r/\partial\boldsymbol{\varepsilon}
\approx -(\bar T/\Delta t)\, \mathbf{L} : \boldsymbol{\alpha}`: the two
coupling blocks carry the same operator with different factors, and the
storage :math:`\rho c_\sigma / \Delta t` sits in
:math:`-\partial r/\partial T`.

**The system is not symmetric.** Both coupling blocks are assembled, and the
weak forms of a coupled material set ``assume_sym`` to ``False``. Requesting
a symmetric assembly raises ``ValueError``.

**Tangent of the law.** The four operators are used as Simcoon supplies them
(``tangent_mode``: 0 elastic, 1 continuum, 2 algorithmic, the default). They
are checked against finite differences of the residual for the elastic and
elastoplastic laws.

Time integration
~~~~~~~~~~~~~~~~

The transient heat equation is declared on the problem with
``pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())``. The
law owns the local discretization: it receives the strain and temperature
increments and the time step, and returns the heat of the increment
described above. A trial evaluation always starts from the committed state;
when an increment is rejected, the local response is rebuilt for the time
step of the retry.

Mechanics is static by default. Undamped Newmark dynamics (the endpoint
scheme) can be combined with the thermal solve.

Finite strain
~~~~~~~~~~~~~

Select either mechanical formulation; the heat equation is integrated on the
reference configuration::

    mechanical = fd.weakform.StressEquilibrium(material, nlgeom="UL")  # or "TL"
    heat = fd.weakform.HeatEquation(material)
    assembly = fd.Assembly.create(mechanical + heat, mesh)

**Law.** The law runs under Simcoon's total form for both mechanical
formulations. With :math:`\mathbf{F}` the deformation gradient and
:math:`\mathbf{U}` its right stretch, it works on the material logarithmic
strain :math:`\ln \mathbf{U}` and its conjugate stress:

.. math::

   \mathbf{T} = \mathbf{L} : \big( \ln \mathbf{U}
   - \boldsymbol{\alpha}\, (T - T_{\mathrm{ref}}) \big).

``ELISO`` is then the Hencky model, and ``alpha`` is a *logarithmic*
expansion coefficient: a free expansion stretches the solid by
:math:`\exp(\alpha\, \Delta T)`. The mapping from the logarithmic strain is
total: it handles anisotropic elasticity and stresses that are not coaxial
with the strain, and it does not depend on a corotational history. Simcoon
returns :math:`d\mathbf{S}/d\mathbf{E}`, :math:`d\mathbf{S}/dT` and
:math:`dr/d\mathbf{E}` at fixed deformation gradient, converted for UL
mechanics. The anisotropy axes are those of the global frame and are not
convected.

**Heat equation.** The conductivity :math:`\mathbf{k}` is a constant scalar
or symmetric positive-semidefinite *material* tensor, given in the reference
global axes. It follows the rotation :math:`\mathbf{R}` of the polar
decomposition :math:`\mathbf{F} = \mathbf{R}\mathbf{U}`, like the anisotropy
of the law: the spatial flux is
:math:`\mathbf{q} = -\mathbf{R}\,\mathbf{k}\,\mathbf{R}^T \nabla_x T`, and a
rigid rotation of the body does not change its conduction. The Piola
transform :math:`\mathbf{Q} = J \mathbf{F}^{-1} \mathbf{q}` gives the
conductivity of the reference configuration,

.. math::

   \mathbf{Q} = -\mathbf{K}_0\, \nabla_X T, \qquad
   \mathbf{K}_0 = J\, \mathbf{U}^{-1}\, \mathbf{k}\, \mathbf{U}^{-1},

which is :math:`J k\, \mathbf{C}^{-1}` for an isotropic conductivity,
and the weak form is

.. math::

   \int_{\Omega_0} \nabla_X \delta T \cdot \mathbf{K}_0\, \nabla_X T\; dV
   - \int_{\Omega_0} \delta T\; r\; dV
   = -\int_{\partial\Omega_0} \delta T\; \mathbf{Q} \cdot \mathbf{N}\; dA.

The heat source and the density are per unit reference volume: the density
does not have to be updated as the body deforms, and mechanical inertia uses
the reference mass too. The derivative of :math:`\mathbf{K}_0` with respect
to the deformation contributes to the temperature-displacement block. When
the assembly is shared with UL mechanics, the reference gradients and the
reference quadrature measure are rebuilt from :math:`\mathbf{F}`, without a
second evaluation of the law. The TL and UL formulations assemble the same
coupled system.

**Options of the heat equation.** With a thermo-mechanical material,
``HeatEquation(nlgeom=None)`` (the default) follows the mechanical geometry
and uses the reference form when finite strain is active. ``True`` is an
alias for ``"TL"``. A fixed-geometry heat equation (``nlgeom=False``) is
rejected in a coupled finite-strain solid. An uncoupled thermal material
keeps the heat equation of the small-strain case unless ``nlgeom="TL"`` is
given: it is written on the reference configuration, with the conductivity
and the capacity of the undeformed body, so the deformation does not change
the conduction. Sharing an assembly with TL or UL mechanics gives the same
system. A heat-only problem can also use a prescribed deformation gradient
in ``assembly.sv["F"]``.

Material
--------

``props`` are the *thermal* UMAT properties, not the mechanical UMAT layout:
the first two are always the reference density and the specific heat at
constant stress, followed by the properties of the law. Every law of
``umat_T`` is accepted (ELISO, ELIST, ELORT, EPICP, EPKCP, EPJCK, ZENER,
ZENNK, PRONK and the shape memory alloy laws); Simcoon checks the layout. For
the elastic laws:

.. list-table::
   :header-rows: 1
   :widths: 12 60

   * - Law
     - ``props``
   * - ELISO
     - ``rho, c_p, E, nu, alpha``
   * - ELIST
     - ``rho, c_p, axis, EL, ET, nuTL, nuTT, GLT, alphaL, alphaT``
   * - ELORT
     - ``rho, c_p, Ex, Ey, Ez, nuxy, nuxz, nuyz, Gxy, Gxz, Gyz, alphax, alphay,
       alphaz``

ELISO uses one state variable; the other laws require an explicit
``n_statev``. The expansion of a law is given by its principal coefficients in
the material axes of the law, which are the global axes: see the limits below.
The native elastic laws of fedoo (``ElasticIsotrop``, ``ElasticOrthotropic``,
``ElasticAnisotropic``, ``CompositeUD``) are purely mechanical and carry no
thermal coupling. A general anisotropic stiffness (21 constants) and a coupled
unidirectional ply are not available yet.

**Reference temperature.** Simcoon takes the temperature of each point at
initialization as the stress-free reference. Give ``reference_temperature``
(in kelvin) to set another one: a body initialized at a different temperature
is then stressed if it cannot expand.

**Conductivity.** ``thermal_conductivity`` is given to the material and not
in ``props``: the law returns a local heat balance, not a heat flux.

Uncoupled and staggered analyses
--------------------------------

The coupled material can also be used with a mechanical weak form alone and a
prescribed temperature in ``assembly.sv["Temp"]``, or with a heat equation
alone. A separate thermal-only problem can provide the temperature field or
its nodal history. The transfer of the history and the synchronization of
independent problems remain user-managed; there is no staggered driver yet.
The example
:ref:`sphx_glr_examples_thermal_thermomechanical_weak_coupling_3d.py`
advances a thermal and a mechanical problem increment by increment.

:py:class:`~fedoo.constitutivelaw.ThermalProperties` (conductivity, specific
heat, density) is the material of a heat equation solved alone or next to an
uncoupled mechanical law.

Thermal shocks and the lumped capacity
--------------------------------------

The coupled law integrates its heat storage at the Gauss points: the capacity
matrix is consistent, and backward Euler then violates the discrete maximum
principle when the time step is smaller than

.. math::

   \Delta t < \frac{\rho c \, h^2}{6 k}

with :math:`h` the element size (mesh Fourier number
:math:`k \Delta t / (\rho c h^2) < 1/6`). Next to a suddenly heated face the
temperature drops below its initial value, by up to 28 % of the jump on
``quad4`` and ``hex8`` elements, and the thermal stress has the wrong sign
there. Use a larger time step, a finer mesh near the face, or a lumped
capacity::

    heat = fd.weakform.HeatEquation(material, lumped_capacity=True)

The option adds :math:`(\mathbf{M}_L - \mathbf{M}_C)(T - T_n)/\Delta t` to
the heat equation, :math:`\mathbf{M}_L` being the row-sum lumped and
:math:`\mathbf{M}_C` the consistent capacity matrix of the constant
:math:`\rho c_p` of the material (per unit reference volume in finite strain).
The tangent matrix contains the same term, so Newton keeps its convergence.
Uniform temperature increments are not affected.

Only this constant part of the storage is lumped. Simcoon stores exactly
:math:`\rho c_p (T - T_n)` per increment, so the lumping is complete and a
jump of any size does not undershoot on linear elements. The
phase-dependent capacity of the shape memory alloy laws also keeps its
consistent variation. Elements whose row sums are not all positive (``quad8``,
``hex20``, ``tri6``, ``tet10``) keep the consistent capacity and emit a
``UserWarning``: quadratic elements already undershoot less (none above a
Fourier number of 0.05).

An uncoupled :py:class:`fedoo.weakform.HeatEquation` is lumped by default
(``lumped_capacity=False`` selects the consistent capacity).

Field convergence
-----------------

Displacement and temperature residuals have different units (forces and heat
rates) and very different magnitudes: a single norm would let one field hide
the other.

``Fields`` checks each field independently using::

    norm(residual_f) < atol_f + rtol_f * reference_f

All fields must pass. The reference defaults to the norm of the reactions and
applied loads of that field; a fixed nonnegative ``reference`` can be supplied
per field. No arbitrary force scale of one is substituted by this criterion: a
field without reaction nor load (an adiabatic temperature field for instance)
has a zero reference, and a relative tolerance alone then raises
``ValueError``: give that field an ``atol`` or a ``reference``.

An absolute tolerance depends on the units and on the problem, so prefer
``rtol``. The residual of a field cannot go below the round-off of its
assembled fluxes, about ``1e-16 * |A| |x|``; for the heat equation this level
is proportional to the absolute temperature and to
``k L + rho c V / dt``, so it rises when the time step is cut. ``Fields``
counts a residual under ``1e3`` times machine precision times ``|A| |x|`` as
converged, whatever ``atol`` and ``rtol``.

The maximum normalized field error must be below one; the scalar ``tol`` or
``tol_nr`` does not set the Fields residual threshold. It still bounds the
residual of nonlinear constraints such as ``MeanMotion``. ``pb.nr_errors``
reports the latest per-field errors.

The default ``Force`` criterion is also evaluated field by field when the
problem has displacement and temperature unknowns: the error is the largest of
the two residual norms, each divided by the reactions and loads of its own
field, and it is compared to ``tol``. A field without reaction nor load takes a
unit reference, as ``Force`` always did: ``tol`` is then an absolute tolerance
for that field, and ``Fields`` with an explicit ``atol`` is the better choice.
A field whose reactions vanish at the solution (free thermal expansion on
isostatic supports) converges once its residual reaches the round-off level of
the assembled fluxes.
With other free unknowns (rotations, global DOFs), ``Force`` checks the
temperature on one side and every other unknown on the other. With an MPC
tying the temperature to another field, it keeps its single norm.
Fields must cover every free DOF, including global DOFs, without overlaps.
A field may group several unknowns tied by constraints, with a tuple of names
as key: with periodic boundary conditions, which tie the displacement to the
mean strain, use::

    pb.set_nr_criterion("Fields", fields={
        ("Disp", "MeanStrain"): {"rtol": 1e-8},
        "Temp": {"rtol": 1e-8},
    })

MPC forces are reduced before checking the master DOFs of each field. Constraints
that mix fields with different units are not a supported convergence partition.

Results
-------

* ``pb.get_temp()`` returns the nodal temperature and ``pb.get_disp()`` the
  displacement.
* ``assembly.sv["Stress"]`` is the Cauchy stress and ``assembly.sv["Strain"]``
  the strain (logarithmic in finite strain) at the Gauss points;
  ``assembly.sv["Temp"]`` is the temperature there.
* ``assembly.sv["HeatSourceConverged"]`` is the heat source :math:`r` of the
  last converged increment, storage included, per unit reference volume.
  ``assembly.sv["HeatSource"]`` is the working value of the solver: after an
  increment is accepted it holds the source of a null step.
* ``assembly.sv["Wm"]`` and ``assembly.sv["Wt"]`` are the mechanical and
  thermal works kept by Simcoon, ``assembly.sv["Statev"]`` the state
  variables of the law.
* ``assembly.sv["HeatFlux"]`` is the heat flux :math:`\mathbf{q}` at the
  Gauss points, of shape ``(3, n_gauss_points)``. In finite strain it is the
  spatial flux, and ``assembly.sv["ReferenceHeatFlux"]`` is its reference
  counterpart :math:`\mathbf{Q}`.

Validation
----------

* The four tangent blocks against finite differences of the residual, in
  small strain, TL and UL, static and dynamic, with a consistent or lumped
  capacity — ``tests/test_thermomechanical.py``,
  ``tests/test_thermomechanical_finite_strain.py`` and
  ``tests/test_thermomechanical_lumped_capacity.py``;
* TL and UL assemble the same coupled system —
  ``tests/test_thermomechanical_finite_strain.py``;
* transient conduction against the decay of a sine profile (first order in
  time), adiabatic cooling under uniaxial stress against Kelvin's formula,
  steady conduction through a stretched bar —
  ``tests/test_thermomechanical_analytical.py``;
* energy balance in dynamics: exact without expansion, second order in the
  time step with and without conduction —
  ``tests/test_thermomechanical_analytical.py``;
* stress-free thermal expansion in small and finite strain, Hencky stress of
  ``ELISO``, reference mass at finite volume change, rigid rotation —
  ``tests/test_thermomechanical.py`` and
  ``tests/test_thermomechanical_finite_strain.py``;
* thermal shock: no undershoot with the lumped capacity, undershoot of the
  consistent one below the Fourier bound —
  ``tests/test_thermomechanical_lumped_capacity.py``.

Current limits
--------------

Static mechanics and undamped endpoint Newmark mechanics can be combined with
the thermal solve. Plane stress, axisymmetry, incompressibility projections,
damped coupled mechanics and generalized-alpha away from the endpoint are not
yet supported. These modes raise explicit errors rather than silently dropping
coupling terms. A staggered coupling driver remains a subsequent step. The
thermo-mechanical coupling requires Simcoon 2.7.

A coupled material runs in the global axes: ``set_local_frame`` raises
``NotImplementedError``, so an orthotropic or transversely isotropic law
cannot be oriented yet. There is no coupling switch (the thermoelastic
feedback of ``umat_T`` is always active), no volumetric heat source property
(use nodal ``Neumann`` conditions on ``Temp``), and the properties are uniform
over the assembly.

Examples
--------

* :ref:`sphx_glr_examples_thermal_thermomechanical_monolithic.py` —
  monolithic coupling on a heated bar, in small or finite strain;
* :ref:`sphx_glr_examples_thermal_thermomechanical_weak_coupling_3d.py` —
  staggered coupling of a thermal and a mechanical problem on a gyroid
  lattice;
* :ref:`sphx_glr_examples_thermal_thermal_conduction_2d.py` and
  :ref:`sphx_glr_examples_thermal_thermal_conduction_3d.py` — heat equation
  alone.

API
---

* :py:class:`fedoo.constitutivelaw.SimcoonThermoMechanical`
* :py:class:`fedoo.constitutivelaw.ThermalProperties`
* :py:class:`fedoo.weakform.HeatEquation`
* :py:class:`fedoo.weakform.StressEquilibrium`
