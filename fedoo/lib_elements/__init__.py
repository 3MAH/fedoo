"""
=============================================
Element library (:mod:`fedoo.lib_elements`)
=============================================

An element type is selected by its name, given as ``elm_type`` when a mesh
is built or an assembly is created (``"hex8"``, ``"hex20"``, ``"tet4"``,
``"tet10"``, ``"quad4"``, ``"quad8"``, ``"tri3"``, ``"tri6"``, ``"lin2"``,
...). The names known to fedoo are the keys of
:py:func:`~fedoo.lib_elements.get_all`.

By default every variable of the modeling space is interpolated with the
element of the mesh. A :py:class:`~fedoo.lib_elements.CombinedElement`
defines a new element type in which some variables use another
interpolation, for instance quadratic displacement and linear pressure
(Taylor-Hood pair) for mixed formulations and poromechanics::

    import fedoo as fd

    elm = fd.lib_elements.CombinedElement("hex20lbb", "hex20")
    elm.set_variable_interpolation("PorePressure", "hex8")
    # assembly = fd.Assembly.create(wf, mesh_hex20, elm_type="hex20lbb")

.. _element-quadrature:

Standard geometrical elements
=============================

These elements define the mesh geometry and the default field interpolation.
The table lists the supported numbers of Gauss points (``n_elm_gp``). For
standard finite elements, ``0`` selects nodal evaluation in APIs that support it.
It is not an integration rule.

.. list-table::
   :header-rows: 1
   :widths: 22 13 22 43

   * - Element name
     - Default integration-point count
     - Available integration-point counts
     - Purpose and associated weak form
   * - ``lin2``
     - 2
     - 1, 2, 3, 4
     - Linear line for one-dimensional domains and mesh edges.
   * - ``lin3``
     - 3
     - 1, 2, 3, 4
     - Quadratic line for one-dimensional domains and curved edges.
   * - ``tri3``
     - 3
     - 1, 3, 4, 6, 7, 12
     - Linear triangle for planar domains and surfaces.
   * - ``tri6``
     - 7
     - 1, 3, 4, 6, 7, 12
     - Quadratic triangle for planar domains and curved surfaces.
   * - ``quad4``
     - 4
     - 1, 4, 9, 16
     - Bilinear quadrilateral for planar domains and surfaces.
   * - ``quad8``, ``quad9``
     - 9
     - 1, 4, 9, 16
     - Quadratic quadrilaterals with serendipity and tensor-product interpolation,
       respectively.
   * - ``tet4``
     - 4
     - 1, 4, 5, 15
     - Linear tetrahedron for solid domains.
   * - ``tet10``
     - 15
     - 1, 4, 5, 15
     - Quadratic tetrahedron for solid domains.
   * - ``hex8``
     - 8
     - 1, 8, 14, 27
     - Trilinear hexahedron for solid domains.
   * - ``hex20``
     - 27
     - 1, 8, 14, 27
     - Quadratic serendipity hexahedron for solid domains.
   * - ``wed6``
     - 6
     - 1, 6, 8, 21
     - Linear triangular prism for solid domains.
   * - ``wed15``, ``wed18``
     - 21
     - 1, 6, 8, 21
     - Quadratic triangular prisms with serendipity and tensor-product interpolation,
       respectively.

Specialized elements
====================

These elements prescribe a field interpolation or a formulation option.
An element name in the rules column refers to the corresponding standard
element's available integration-point counts. In grouped rows, different defaults
are given in the same order as the element names.

.. list-table::
   :header-rows: 1
   :widths: 22 13 22 43

   * - Element name
     - Default integration-point count
     - Available integration-point counts
     - Purpose and associated weak form
   * - ``lin2bubble``, ``lin3bubble``
     - 2, 3
     - ``lin2``, ``lin3``
     - Line interpolation enriched with an internal bubble. The geometry uses the
       corresponding standard line.
   * - ``tri3bubble``
     - 3
     - ``tri3``
     - Linear triangle enriched with an internal bubble. The geometry remains linear.
   * - ``beam``
     - 4
     - ``lin2``
     - Coupled displacement and rotation interpolation selected by ``BeamEquilibrium``
       on a ``lin2`` mesh.
   * - ``bernoullibeam``
     - 4
     - ``lin2``
     - Euler–Bernoulli interpolation for ``BeamEquilibrium``.
   * - ``beamfcq``
     - 4
     - ``lin2``
     - Alternative coupled beam interpolation for ``BeamEquilibrium``.
   * - ``ptri3``, ``ptri6``
     - 3, 7
     - ``tri3``, ``tri6``
     - Standard triangular plate/shell interpolation for ``PlateEquilibriumFI``.
   * - ``pquad4``, ``pquad8``, ``pquad9``
     - 4, 9, 9
     - ``quad4``, ``quad8``, ``quad9``
     - Standard quadrilateral plate/shell interpolation for ``PlateEquilibriumFI``.
   * - ``ptri3sri``, ``pquad4sri``
     - 3, 4
     - ``tri3``, ``quad4``
     - Selective shear interpolation for ``PlateEquilibrium`` when chosen explicitly.
   * - ``ptri3mitc``, ``pquad4mitc``
     - 3, 4
     - ``tri3``, ``quad4``
     - MITC shear interpolation selected by ``PlateEquilibrium`` on linear triangles
       and quadrilaterals.
   * - ``ptri6mitc``, ``pquad8mitc``, ``pquad9mitc``
     - 7, 9, 9
     - ``tri6``, ``quad8``, ``quad9``
     - Quadratic MITC plate/shell interpolation for ``PlateEquilibrium`` when chosen
       explicitly.
   * - ``spring``
     - 1
     - 1 fixed evaluation
     - Two-node displacement jump for ``SpringEquilibrium`` or a point interface with
       ``InterfaceForce``.
   * - ``lin2interface``
     - 2
     - ``lin2``
     - Paired line faces with displacement-jump interpolation for ``InterfaceForce``.
   * - ``quad4interface``
     - 4
     - ``quad4``
     - Paired quadrilateral faces with displacement-jump interpolation for
       ``InterfaceForce``.
   * - ``node``, ``parameter``
     - 0
     - 0
     - Discrete operators with no Gauss integration. ``node`` selects nodal values and
       ``parameter`` provides an identity operator.

Internal variants and compatibility aliases
===========================================

The reduced-integration elements keep the interpolation of their standard
element with a lower default rule. Select one with ``elm_type`` in
``Assembly.create`` on a mesh of the standard element, e.g.
``fd.Assembly.create(wf, mesh, elm_type="tet10r")`` on a ``tet10`` mesh: the
stiffness is then under-integrated while inertia and heat capacity keep the
standard rule of the mesh element. The weak forms select the other internal
variants as needed.

.. list-table::
   :header-rows: 1
   :widths: 22 13 22 43

   * - Element name
     - Default integration-point count
     - Available integration-point counts
     - Purpose and associated weak form
   * - ``tri3r``, ``tri6r``, ``tet4r``, ``tet10r``
     - 1, 3, 1, 4
     - ``tri3``, ``tri6``, ``tet4``, ``tet10``
     - Reduced integration of the stiffness on triangles and tetrahedra. These
       rules are exact for the linear elastic stiffness of a straight-sided
       element and leave no zero-energy mode, except ``tri3r`` in an
       axisymmetric model. ``tri3r`` is also the center interpolation of
       ``ptri3sri``.
   * - ``quad4r``
     - Mesh rule
     - ``quad4``
     - Center interpolation used by ``pquad4sri``. The class declares one
       Gauss point. An assembly uses the mesh rule unless a count is set.
   * - ``hex8r``
     - 1
     - ``hex8``
     - Center interpolation used by ``hex8sri``.
   * - ``hex20r``
     - 14
     - ``hex20``
     - Standard interpolation with a lower default rule.
   * - ``quad4hourglass``, ``hex8hourglass``
     - 1 in the weak form
     - 1 only
     - ``HourglassStiffness`` terms in ``StressEquilibriumRI``.
   * - ``quad4sri``, ``hex8sri``
     - 4, 8
     - ``quad4``, ``hex8``
     - Center interpolation for the auxiliary volumetric operators of
       ``StressEquilibrium`` with ``incompressibility='sri'`` or ``'fbar'``.
   * - ``quad4md``, ``hex8md``, ``wed6md``
     - 4, 8, 6
     - Base rules with more than 1 Gauss point
     - Constant mean-dilatation projection for ``StressEquilibrium``.
   * - ``tri6md``, ``tet10md``
     - 7, 15
     - Base rules with more than 1 Gauss point
     - Constant mean-dilatation projection for quadratic simplices in
       ``StressEquilibrium``.
   * - ``quad8md``, ``quad9md``
     - 9
     - Base rules with more than 3 Gauss points
     - Linear mean-dilatation projection for ``StressEquilibrium``.
   * - ``hex20md``, ``wed15md``, ``wed18md``
     - 27, 21, 21
     - Base rules with more than 4 Gauss points
     - Linear mean-dilatation projection for ``StressEquilibrium``.

These tables cover the built-in element names returned by ``get_all()``.
Additional interpolation classes and variants generated at runtime are
outside this list. Users can register additional combined elements.

A weak form may override the standard default through ``assembly_options``.
For example, ``StressEquilibrium`` uses one Gauss point for plane ``tri3``
and for ``tet4``, three for plane ``tri6``, and four for ``tet10``. Use
``Assembly.create(..., n_elm_gp=...)`` to select an assembly rule explicitly.
In transient analyses, the storage weak form can specify its own rule.

.. autosummary::
   :toctree: generated/
   :template: custom-class-template.rst

   CombinedElement

.. autosummary::
   :toctree: generated/

   get_all
   get_element
"""

from .beam import (
    Beam,
    Beam_dispY,
    Beam_dispZ,
    Beam_rotY,
    Beam_rotZ,
    BeamFCQ,
    BeamFCQ_disp,
    BeamFCQ_lin2,
    BeamFCQ_rot,
    BernoulliBeam,
    BernoulliBeam_disp,
    BernoulliBeam_rot,
)
from .cohesive import (
    Node2,
    Node2Jump,
    Lin2Interface,
    Lin2InterfaceJump,
    Lin2MeanPlane,
    Quad4Interface,
    Quad4InterfaceJump,
    Quad4MeanPlane,
)
from .element_base import Element, Element1D, Element1DGeom2, Element2D
from .element_list import (
    CombinedElement,
    add_elements,
    get_all,
    get_default_n_gp,
    get_element,
    get_node_elm_coordinates,
)
from .finite_difference_1d import (
    BackwardFiniteDifference,
    BackwardFiniteDifferenceOrder2,
    FiniteDifference1D,
    ForwardFiniteDifference,
    ForwardFiniteDifferenceOrder2,
    Node,
    Parameter,
)
from .hexahedron import ElementHexahedron, Hex8, Hex20, Hex20r, Hex8r
from .line import Lin2, Lin2Bubble, Lin3, Lin3Bubble
from .plate import pquad4, pquad8, pquad9, ptri3, ptri6
from .quadrangle import ElementQuadrangle, Quad4, Quad8, Quad9
from .tetrahedron import ElementTetrahedron, Tet4, Tet4r, Tet10, Tet10r
from .triangle import ElementTriangle, Tri3, Tri3Bubble, Tri3r, Tri6, Tri6r
from .wedge import ElementWedge, Wed6, Wed15, Wed18
from .incompressible import hex8sri

__all__ = [
    "Beam",
    "Beam_dispY",
    "Beam_dispZ",
    "Beam_rotY",
    "Beam_rotZ",
    "BeamFCQ",
    "BeamFCQ_disp",
    "BeamFCQ_lin2",
    "BeamFCQ_rot",
    "BernoulliBeam",
    "BernoulliBeam_disp",
    "BernoulliBeam_rot",
    "Cohesive1D",
    "Lin2Interface",
    "Lin2InterfaceJump",
    "Lin2MeanPlane",
    "Quad4Interface",
    "Quad4InterfaceJump",
    "Quad4MeanPlane",
    "Element",
    "Element1D",
    "Element1DGeom2",
    "Element2D",
    "CombinedElement",
    "add_elements",
    "get_all",
    "get_default_n_gp",
    "get_element",
    "get_node_elm_coordinates",
    "BackwardFiniteDifference",
    "BackwardFiniteDifferenceOrder2",
    "FiniteDifference1D",
    "ForwardFiniteDifference",
    "ForwardFiniteDifferenceOrder2",
    "Node",
    "Parameter",
    "ElementHexahedron",
    "Hex8",
    "Hex8r",
    "Hex20",
    "Hex20r",
    "Lin2",
    "Lin2Bubble",
    "Lin3",
    "Lin3Bubble",
    "pquad4",
    "pquad8",
    "pquad9",
    "ptri3",
    "ptri6",
    "ElementQuadrangle",
    "Quad4",
    "Quad8",
    "Quad9",
    "ElementTetrahedron",
    "Tet4",
    "Tet10",
    "Tet4r",
    "Tet10r",
    "Tri3r",
    "Tri6r",
    "ElementTriangle",
    "Tri3",
    "Tri3Bubble",
    "Tri6",
    "ElementWedge",
    "Wed6",
    "Wed15",
    "Wed18",
]
