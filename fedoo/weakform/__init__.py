"""WeakForm module.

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
