"""
=============================================
Weak Formulation (:mod:`fedoo.weakform`)
=============================================

In fedoo, the differential equations related to the problem to solve are
written using weak formulations. The weak formations are defined in the
WeakForm objects.

  * The WeakForm object include the differential operators (with virtual
    fields) and can be automatically updated at each time step for non linear
    weak formulations.

  * When created, a WeakForm object doesn't in general know the domain of
    integration. The domain of integration is defined using a
    :py:class:`Mesh <fedoo.Mesh>`, and is only introduced when creating the
    corresponding :py:class:`Assembly <fedoo.Assembly>`.

The weakform library of Fedoo includes a few classical weak formulations. Each
weak formulation is a class deriving from the WeakForm class. The
developpement of new weak formulations can be made by copying and modifying an
existing class.

The WeakForm library contains the following classes:

.. autosummary::
   :toctree: generated/
   :template: custom-class-template.rst

   StressEquilibrium
   ImplicitDynamic
   StressEquilibriumRI
   StressEquilibriumMixed
   HeatEquation
   HeatCapacity
   PoroMechanicsSimple
   PoroMechanics
   BeamEquilibrium
   SpringEquilibrium
   PlateEquilibrium
   PlateEquilibriumFI
   PlateKirchhoffLoveEquilibrium
   PlateShearEquilibrium
   PlateDrillingPenalty
   Inertia
   RotaryInertia
   InterfaceForce
   DistributedLoad
   ExternalPressure
   HourglassStiffness
   ArtificialDamping

Examples by weak form:

* :py:class:`BeamEquilibrium`:
  :ref:`sphx_glr_examples_basic_beam_elements_cantilever.py`,
  :ref:`sphx_glr_examples_basic_lattice_beam.py`.
* Plate and shell weak forms (:py:class:`PlateEquilibrium` and variants):
  :ref:`sphx_glr_examples_shells_plate_elements_cantilever.py`,
  :ref:`sphx_glr_examples_shells_laminate_cantilever.py`,
  :ref:`sphx_glr_examples_shells_spherical_shell_compression_plastic.py`.
* :py:class:`HeatEquation`:
  :ref:`sphx_glr_examples_thermal_thermal_conduction_2d.py`,
  :ref:`sphx_glr_examples_thermal_thermal_conduction_3d.py`,
  :ref:`sphx_glr_examples_thermal_thermomechanical_monolithic.py`
  (see :doc:`/thermomechanical`),
  :ref:`sphx_glr_examples_thermal_thermomechanical_weak_coupling_3d.py`.
* :py:class:`PoroMechanics` and :py:class:`PoroMechanicsSimple`:
  :ref:`sphx_glr_examples_poromechanics_terzaghi_1d.py`.

Default quadrature by weak form
===============================

Most weak forms use the mesh element's standard rule. The table summarizes
the exceptions and the defaults for time-dependent terms. For the standard
rules and all available integration-point counts, see :ref:`element-quadrature`.

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Weak form
     - Default integration-point count
     - Interpolation choice
   * - :py:class:`StressEquilibrium`
     - Standard rule of the mesh element. Reduced integration on triangles
       and tetrahedra is selected with the elements ``tri3r``, ``tri6r``,
       ``tet4r`` and ``tet10r`` (``elm_type`` in ``Assembly.create``).
     - Uses the mesh interpolation for standard displacement equilibrium.
       The ``incompressibility`` option selects the mean-dilatation or
       center-interpolation variant when available.
   * - :py:class:`StressEquilibriumRI`
     - One Gauss point each for stiffness and hourglass stabilization on
       ``quad4`` and ``hex8``.
     - Uses the standard displacement interpolation for stiffness and
       selects a separate hourglass element for stabilization.
   * - :py:class:`Inertia` and :py:class:`RotaryInertia`
     - Standard rule of the mesh element, for example 7 on ``tri6``
       and 15 on ``tet10``, even with a reduced stiffness rule.
     - Solid translational inertia normally uses the mesh element.
       Combined elements such as beams and shells retain their structural
       interpolation.
   * - :py:class:`HeatEquation` and :py:class:`HeatCapacity`
     - Both default to the standard element rule. With Backward Euler,
       capacity can use its own rule when conduction is overridden.
     - Both use the mesh interpolation by default. An uncoupled
       ``HeatEquation`` requests lumped capacity on linear elements.
   * - :py:class:`BeamEquilibrium`
     - Four Gauss points.
     - Selects ``beam`` on a ``lin2`` mesh. Select ``bernoullibeam`` or
       ``beamfcq`` explicitly to use an alternative beam interpolation.
   * - :py:class:`PlateEquilibrium` and :py:class:`PlateEquilibriumFI`
     - 3 on ``tri3``, 4 on ``quad4``, 7 on ``tri6``, and 9 on
       ``quad8`` and ``quad9``.
     - ``PlateEquilibrium`` selects MITC interpolation on ``tri3`` and
       ``quad4``. Both forms select standard plate/shell interpolation
       on the higher-order meshes. ``PlateEquilibriumFI`` also selects
       standard interpolation on ``tri3`` and ``quad4``.
   * - :py:class:`StressEquilibriumMixed`, :py:class:`PoroMechanics`,
       and :py:class:`PoroMechanicsSimple`
     - Standard element rules, including for the pressure terms.
     - A ``CombinedElement`` can assign a different interpolation to pressure
       when using mixed-order fields.
   * - :py:class:`SpringEquilibrium` and :py:class:`InterfaceForce`
     - One evaluation for ``spring``, two for ``lin2interface``, and
       four for ``quad4interface``.
     - ``SpringEquilibrium`` selects ``spring`` on a ``lin2`` mesh.
       ``InterfaceForce`` uses the selected interface element.

Set ``n_elm_gp`` in ``Assembly.create`` or in the spatial weak form's
``assembly_options`` to override its quadrature. Set ``n_elm_gp`` in the
storage weak form's own ``assembly_options`` to override mass or heat
capacity independently.
"""

from .beam import BeamEquilibrium
from .spring import SpringEquilibrium
from .heat_equation import (
    HeatCapacity,
    HeatEquation,
)
from .implicit_dynamic import ImplicitDynamic, ImplicitDynamic2
from .inertia import Inertia, RotaryInertia
from .interface_force import InterfaceForce
from .plate import (
    PlateEquilibrium,
    PlateEquilibriumFI,
    PlateKirchhoffLoveEquilibrium,
    PlateShearEquilibrium,
    PlateDrillingPenalty,
)
from .stress_equilibrium import StressEquilibrium
from .stress_equilibrium_mixed import StressEquilibriumMixed
from .stress_equilibrium_ri import (
    StressEquilibriumRI,
    HourglassStiffness,
)
from .damping_stabilization import ArtificialDamping
from .distributed_load import ExternalPressure, DistributedLoad
from .poromechanics import (
    PoroMechanics,
    PoroMechanicsSimple,
    PoroMomentum,
    PoroMomentumSimple,
    PoroDarcy,
    PoroMassStorage,
)

__all__ = [
    "BeamEquilibrium",
    "SpringEquilibrium",
    "Inertia",
    "RotaryInertia",
    "InterfaceForce",
    "PlateEquilibrium",
    "PlateEquilibriumFI",
    "PlateKirchhoffLoveEquilibrium",
    "PlateShearEquilibrium",
    "PlateDrillingPenalty",
    "StressEquilibrium",
    "StressEquilibriumMixed",
    "StressEquilibriumRI",
    "HourglassStiffness",
    "HeatEquation",
    "HeatCapacity",
    "ImplicitDynamic",
    "ImplicitDynamic2",
    "ParametricBeam",
    "ParametricBernoulliBeam",
    "DistributedLoad",
    "ExternalPressure",
    "ArtificialDamping",
    "PoroMechanics",
    "PoroMechanicsSimple",
    "PoroMomentum",
    "PoroMomentumSimple",
    "PoroDarcy",
    "PoroMassStorage",
]
