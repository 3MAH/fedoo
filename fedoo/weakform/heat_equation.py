import warnings

from fedoo.core.base import ConstitutiveLaw
from fedoo.core.time_evolution import FIRST_ORDER
from fedoo.core.weakform import WeakFormBase
import numpy as np
from ._reference import (
    deformation_gradient,
    reference_derivatives,
    reference_volume_weight,
)
from fedoo.constitutivelaw._thermal import conductivity_tensor


def _finite_heat(assembly, pb, nlgeom, material):
    if nlgeom is not None:
        return bool(nlgeom)
    if getattr(material, "is_thermomechanical", False):
        return bool(
            getattr(assembly, "_nlgeom", False) or pb.nlgeom or "F" in assembly.sv
        )
    # Only a coupled material follows the mechanical geometry by default: an
    # uncoupled heat equation keeps its formulation next to finite strain, and
    # uses the reference form only for a deformation gradient prescribed to a
    # heat-only assembly.
    return "F" in assembly.sv and "DispX" not in assembly.space.list_variables()


def _reference_conductivity(F, inverse, J, k, gradient, tangent):
    """Reference conductivity, reference flux and its deformation tangent.

    The conductivity ``k`` is a material tensor given in the reference axes
    and carried by the rotation of the polar decomposition,
    ``R k R^T`` in the current configuration, so that

    .. math:: \\mathbf{K}_0 = J \\mathbf{U}^{-1} \\mathbf{k} \\mathbf{U}^{-1}

    is objective. An isotropic conductivity gives the usual
    :math:`J k \\mathbf{C}^{-1}`, evaluated in closed form.

    Returns ``K`` (3, 3, n), ``flux = K.gradient`` (3, n) and, if ``tangent``,
    the derivative of ``flux`` with respect to ``F[i, C]`` at fixed gradient,
    of shape (A, i, C, n).
    """
    if np.array_equal(k, k[0, 0] * np.eye(3)):
        K = np.einsum("Ain,Bin,n->ABn", inverse, inverse, k[0, 0] * J)
        flux = np.einsum("ABn,Bn->An", K, gradient)
        if not tangent:
            return K, flux, None
        spatial_gradient = np.einsum("Bin,Bn->in", inverse, gradient)
        derivative = (
            np.einsum("Cin,An->AiCn", inverse, flux)
            - np.einsum("Ain,Cn->AiCn", inverse, flux)
            - np.einsum("ACn,in->AiCn", K, spatial_gradient)
        )
        return K, flux, derivative
    # U^-1 = C^-1/2 from the spectral decomposition of C = F^T F
    stretch2, N = np.linalg.eigh(np.einsum("iAn,iBn->nAB", F, F))
    stretch = np.sqrt(stretch2)
    M = np.einsum("nAa,na,nBa->ABn", N, 1 / stretch, N)
    Mk = np.einsum("ACn,CD->ADn", M, k)
    K = np.einsum("ADn,DBn,n->ABn", Mk, M, J)
    flux = np.einsum("ABn,Bn->An", K, gradient)
    if not tangent:
        return K, flux, None
    # d(U^-1)_ab = -dC_ab / (l_a l_b (l_a + l_b)) in the principal axes: no
    # divided difference, so equal stretches need no special treatment.
    gamma = -1 / (
        stretch[:, :, None]
        * stretch[:, None, :]
        * (stretch[:, :, None] + stretch[:, None, :])
    )
    L = np.einsum("nab,nAa,nBb,nCa,nDb->ABCDn", gamma, N, N, N, N)
    h = np.einsum("PBn,Bn->Pn", np.einsum("PD,DBn->PBn", k, M), gradient)
    dflux_dC = np.einsum("APCDn,Pn->ACDn", L, h) + np.einsum(
        "AQn,QBCDn,Bn->ACDn", Mk, L, gradient
    )
    # dC_CD = dF_iC F_iD + F_iC dF_iD
    dflux_dC = dflux_dC + dflux_dC.transpose(0, 2, 1, 3)
    derivative = np.einsum("Cin,An->AiCn", inverse, flux) + np.einsum(
        "ACDn,iDn,n->AiCn", dflux_dC, F, J
    )
    return K, flux, derivative


def _check_coupling(material, assembly, pb):
    """Check the mechanics found on the mesh of a heat equation.

    The strain, the deformation gradient and the temperature are exchanged
    through the state variables of one assembly. The same material in a
    mechanical equilibrium assembled apart would read a frozen temperature
    and the heat equation a frozen strain: this is refused. A different
    material is a legitimate uncoupled model, reported by a warning.
    """
    from .stress_equilibrium import StressEquilibrium

    top = getattr(pb, "assembly", None)
    if top is None:
        return
    uncoupled = False
    for leaf in top.iter_leaf():
        weakform = getattr(leaf, "weakform", None)
        if weakform is None or leaf.mesh is not assembly.mesh:
            continue
        for wf in weakform.iter_leaf():
            if not isinstance(wf, StressEquilibrium):
                continue
            if wf.constitutivelaw is not material:
                uncoupled = True
            elif leaf is not assembly:
                raise ValueError(
                    "A thermo-mechanical material is used by separate assemblies: "
                    "the coupling terms would be lost. Sum the weak forms before "
                    "creating the assembly: "
                    "Assembly.create(StressEquilibrium(material) + "
                    "HeatEquation(material), mesh)."
                )
    if uncoupled:
        warnings.warn(
            "HeatEquation and StressEquilibrium use different materials: "
            "the heat equation is solved without thermo-mechanical "
            "coupling terms. Give both weak forms the same "
            "thermo-mechanical material to couple them.",
            UserWarning,
            stacklevel=2,
        )


class HeatEquation(WeakFormBase):
    """
    Weak formulation of the heat equation.

    This weakform defines the spatial conduction operator and declares
    :class:`HeatCapacity` as its storage term. The problem-level time
    integrator determines whether the analysis is steady or transient.
    The built-in capacity is lumped by default. Set
    ``get_storage().assembly_options["n_elm_gp"]`` to override its quadrature
    independently of the conduction assembly when using Backward Euler.

    Parameters
    ----------
    thermal_constitutivelaw: ConstitutiveLaw name (str) or ConstitutiveLaw object
        Thermal Constitutive Law (:mod:`fedoo.constitutivelaw`)
    name: str, optional
        Name of the weak form. An empty name leaves it unregistered.
    nlgeom: None, bool or 'TL', optional
        Geometry used to integrate the heat equation.

        * None (default): a thermo-mechanical material follows the mechanical
          geometry, i.e. the reference-configuration form below is used as
          soon as the mechanics is in finite strain (or an ``F`` field is
          supplied in ``assembly.sv``). An uncoupled thermal material keeps
          the heat equation of the small-strain case, also next to
          finite-strain mechanics: it is written on the reference
          configuration, with the conductivity and the capacity of the
          undeformed body, and is the same next to TL and UL mechanics. It
          uses the reference conductivity below only in a heat-only
          assembly given an ``F`` field.
        * True or 'TL': reference integration with the reference
          conductivity :math:`J \\mathbf{U}^{-1} \\mathbf{k}
          \\mathbf{U}^{-1}`, a consistent capacity and a nonsymmetric
          assembly. The conductivity :math:`\\mathbf{k}` is a material
          tensor given in the reference axes: it follows the rotation of the
          body (:math:`\\mathbf{R} \\mathbf{k} \\mathbf{R}^T` in the current
          configuration), and an isotropic conductivity gives the usual
          :math:`J k \\mathbf{C}^{-1}`. Also works with UL mechanics. The
          conductivity must be a constant scalar or :math:`3 \\times 3`
          tensor.
        * False: undeformed heat equation.
    lumped_capacity: None or bool, optional
        Row-sum lumped heat capacity, acting on the nodal temperatures in the
        tangent matrix and in the residual alike. A lumped capacity keeps the
        temperatures within their physical bounds under a thermal shock for
        linear elements, whereas a consistent one undershoots when the time
        step is below :math:`\\rho c h^2 / (6 k)` (``h`` being the element
        size). Elements whose row sums are not all positive (``quad8``,
        ``hex20``, ``tri6``, ``tet10``) keep the consistent capacity, with a
        ``UserWarning``.

        * None (default): lumped for an uncoupled thermal material (outside
          the reference-configuration form), consistent for a thermo-mechanical
          material, whose capacity is integrated by the law at the Gauss
          points.
        * True with a thermo-mechanical material: the term
          :math:`(\\mathbf{M}_L - \\mathbf{M}_C)(T - T_n)/\\Delta t` is added
          to the heat equation, with the constant capacity
          :math:`\\rho c_p` of the material per unit reference volume. Only
          this constant part of the storage of the law is lumped: Simcoon
          stores :math:`\\rho c_p (T - T_n)` per increment, so the lumping
          is complete, except for the phase-dependent capacity of the shape
          memory alloy laws, which keeps its consistent variation.

    Notes
    -----
    To couple heat and mechanics, give the same thermo-mechanical material to
    :py:class:`fedoo.weakform.StressEquilibrium` and to this weak form, and
    sum the two weak forms before creating the assembly:
    ``fd.Assembly.create(equilibrium + heat, mesh)``. The same material in
    two assemblies created separately raises ``ValueError``, since the
    coupling terms would be lost. With two different materials the problem is
    solved without coupling terms and a ``UserWarning`` is emitted.
    """

    def __init__(
        self,
        thermal_constitutivelaw,
        name="",
        nlgeom=None,
        space=None,
        lumped_capacity=None,
    ):
        if isinstance(thermal_constitutivelaw, str):
            thermal_constitutivelaw = ConstitutiveLaw.get_all()[thermal_constitutivelaw]

        WeakFormBase.__init__(self, name, space)
        if self.space.is_axisymmetric:
            raise NotImplementedError

        self.space.new_variable("Temp")  # temperature

        if self.space.ndim == 3:
            self.__op_grad_temp = [
                self.space.derivative("Temp", "X"),
                self.space.derivative("Temp", "Y"),
                self.space.derivative("Temp", "Z"),
            ]
        else:  # 2D
            self.__op_grad_temp = [
                self.space.derivative("Temp", "X"),
                self.space.derivative("Temp", "Y"),
                0,
            ]

        self.__op_grad_temp_vir = [
            0 if op == 0 else op.virtual for op in self.__op_grad_temp
        ]

        self.constitutivelaw = thermal_constitutivelaw
        if nlgeom not in (False, None, True, "TL"):
            raise ValueError(
                "HeatEquation uses nlgeom='TL' (or True) for finite strain."
            )
        if nlgeom or getattr(thermal_constitutivelaw, "is_thermomechanical", False):
            # the deformation tangent of the reference conductivity and the
            # coupling blocks are not symmetric
            self.assembly_options["assume_sym"] = False
        self.time_evolution = FIRST_ORDER
        self.__nlgeom = nlgeom
        self.storage = HeatCapacity(
            thermal_constitutivelaw,
            name="",
            nlgeom=nlgeom,
            space=self.space,
        )
        coupled = getattr(thermal_constitutivelaw, "is_thermomechanical", False)
        if lumped_capacity is None:
            # a coupled law integrates its capacity at the Gauss points
            lumped_capacity = not coupled
        self.storage.assembly_options["mat_lumping"] = bool(lumped_capacity)
        # storage held by the law: lumping replaces its constant rho*c_p part
        included = getattr(thermal_constitutivelaw, "thermal_storage", None)
        self._lumping_correction = bool(lumped_capacity) and included == "included"
        if included == "included" and not self._lumping_correction:
            self.storage = None

        # self.__nlgeom = nlgeom #geometric non linearities

    def initialize(self, assembly, pb):
        _check_coupling(self.constitutivelaw, assembly, pb)
        assembly._thermal_nlgeom = self.nlgeom
        if not hasattr(assembly, "_nlgeom"):
            assembly._nlgeom = False
        if self.nlgeom in (True, "TL") and "F" not in assembly.sv:
            assembly.sv["F"] = np.repeat(
                np.eye(3)[:, :, None], assembly.n_gauss_points, axis=2
            )
        if (
            self.storage is not None
            and not self._lumping_correction
            and _finite_heat(assembly, pb, self.nlgeom, self.constitutivelaw)
        ):
            self.storage.assembly_options["mat_lumping"] = False
        if getattr(self.constitutivelaw, "thermal_storage", None) == "included":
            if FIRST_ORDER not in pb.time_integrators:
                raise ValueError(
                    "umat_T heat balance requires FIRST_ORDER/BackwardEuler."
                )
        if not (np.isscalar(pb.get_dof_solution())):
            assembly.sv["TempGradient"] = [
                0
                if operator == 0
                else assembly.get_gp_results(operator, pb.get_dof_solution())
                for operator in self.__op_grad_temp
            ]
        else:
            assembly.sv["TempGradient"] = [0 for operator in self.__op_grad_temp]
        self._set_heat_flux(assembly, pb)

    def update(self, assembly, pb):
        assembly.sv["TempGradient"] = [
            0
            if operator == 0
            else assembly.get_gp_results(operator, pb.get_dof_solution())
            for operator in self.__op_grad_temp
        ]
        self._set_heat_flux(assembly, pb)

    def _set_heat_flux(self, assembly, pb):
        """Store ``-k grad(T)``; the reference form stores its own fluxes."""
        if _finite_heat(assembly, pb, self.nlgeom, self.constitutivelaw):
            return
        K = self.constitutivelaw.thermal_conductivity
        gradient = assembly.sv["TempGradient"]
        zero = np.zeros(assembly.n_gauss_points)
        assembly.sv["HeatFlux"] = np.array(
            [zero - sum(K[i][j] * gradient[j] for j in range(3)) for i in range(3)]
        )

    def _consistent_capacity(self, assembly, pb):
        """Consistent ``rho c_p (T - T_n) / dt`` that the lumped storage replaces."""
        if not self._lumping_correction or pb.dtime == 0:
            return 0
        delta = np.asarray(assembly.sv["Temp"]) - assembly.sv["_TM_TempStart"]
        capacity = self.storage.get_weak_equation(assembly, pb)
        if np.any(delta):
            capacity = capacity + self.storage.get_weak_equation_for_value(
                assembly, pb, delta
            )
        return (1.0 / pb.dtime) * capacity

    def get_weak_equation(self, assembly, pb):
        if _finite_heat(assembly, pb, self.nlgeom, self.constitutivelaw):
            return self._get_reference_equation(assembly, pb)
        K = self.constitutivelaw.thermal_conductivity

        op_grad, op_grad_vir = self.__op_grad_temp, self.__op_grad_temp_vir
        weight = reference_volume_weight(assembly)
        if not np.isscalar(weight):
            # updated mesh (UL mechanics): reference gradients and measure,
            # so that the equation is the one assembled next to TL mechanics
            F = deformation_gradient(assembly)[0]
            op_grad = reference_derivatives(assembly, "Temp", F)
            op_grad_vir = [0 if op == 0 else op.virtual for op in op_grad]

        diff_op = sum(
            [
                0
                if op_grad_vir[i] == 0
                else op_grad_vir[i]
                * sum(
                    [0 if op_grad[j] == 0 else op_grad[j] * K[i][j] for j in range(3)]
                )
                for i in range(3)
            ]
        )

        temp_grad = assembly.sv["TempGradient"]
        # add initial state for incremental resolution
        diff_op += sum(
            [
                0
                if op_grad_vir[i] == 0
                else op_grad_vir[i]
                * sum(
                    [
                        temp_grad[j] * K[i][j]
                        for j in range(3)
                        if (
                            not (np.array_equal(K[i][j], 0))
                            and not (np.array_equal(temp_grad[j], 0))
                        )
                    ]
                )
                for i in range(3)
            ]
        )

        if "HeatSource" in assembly.sv:
            temp = self.space.variable("Temp")
            diff_op -= temp.virtual * assembly.sv["HeatSource"]
            diff_op -= (
                temp.virtual * temp * assembly.sv.get("HeatSourceTemperatureTangent", 0)
            )
            if "DispX" in self.space.list_variables():
                strain = self.space.op_strain()
                derivative = assembly.sv.get("HeatSourceStrainTangent", np.zeros(6))
                diff_op -= sum(
                    temp.virtual * strain[i] * derivative[i]
                    for i in range(6)
                    if strain[i] != 0
                )
        if not np.isscalar(weight):
            diff_op = diff_op * weight
        return diff_op - self._consistent_capacity(assembly, pb)

    def _get_reference_equation(self, assembly, pb):
        F, inverse, J = deformation_gradient(assembly)
        k = conductivity_tensor(self.constitutivelaw.thermal_conductivity)
        gradient = np.array(
            [
                value + np.zeros(assembly.n_gauss_points)
                for value in assembly.sv["TempGradient"]
            ]
        )
        coupled = "DispX" in self.space.list_variables()
        K, flux, derivative = _reference_conductivity(
            F, inverse, J, k, gradient, tangent=coupled
        )
        op = reference_derivatives(assembly, "Temp", F)
        diff_op = sum(
            op[A].virtual
            * (sum(op[B] * K[A, B] for B in range(3) if op[B] != 0) + flux[A])
            for A in range(3)
            if op[A] != 0
        )
        if coupled:
            displacement = [
                reference_derivatives(assembly, "Disp" + axis, F)
                for axis in "XYZ"[: self.space.ndim]
            ]
            # Exact variation of the reference flux with respect to F_iC.
            for A in range(3):
                if op[A] == 0:
                    continue
                for i in range(self.space.ndim):
                    for C in range(self.space.ndim):
                        diff_op += (
                            op[A].virtual * displacement[i][C] * derivative[A, i, C]
                        )
        if "HeatSource" in assembly.sv:
            temp = self.space.variable("Temp")
            diff_op -= temp.virtual * assembly.sv["HeatSource"]
            diff_op -= (
                temp.virtual * temp * assembly.sv.get("HeatSourceTemperatureTangent", 0)
            )
            source_tangent = assembly.sv.get("HeatSourceDeformationTangent")
            if source_tangent is not None and coupled:
                diff_op -= sum(
                    temp.virtual * displacement[i][A] * source_tangent[i, A]
                    for i in range(self.space.ndim)
                    for A in range(self.space.ndim)
                )
        assembly.sv["ReferenceHeatFlux"] = -flux
        # spatial flux q = F Q / J
        assembly.sv["HeatFlux"] = -np.einsum("iAn,An->in", F, flux) / J
        return diff_op * reference_volume_weight(assembly) - self._consistent_capacity(
            assembly, pb
        )

    @property
    def nlgeom(self):
        """Geometry option given at construction (None, False, True or 'TL')."""
        return self.__nlgeom


class HeatCapacity(WeakFormBase):
    """Heat capacity storage weakform.

    This weakform only defines the capacity operator ``rho*c``. Time
    discretization is handled by problem-level time integrators.
    Backward Euler uses the standard element quadrature for this term unless
    ``assembly_options["n_elm_gp"]`` specifies another rule.

    Parameters
    ----------
    thermal_constitutivelaw: ConstitutiveLaw name (str) or ConstitutiveLaw object
        Material providing ``density`` and ``specific_heat``.
    name: str, optional
        Name of the weak form. An empty name leaves it unregistered.
    nlgeom: None, bool or 'TL', optional
        Same meaning as in :py:class:`fedoo.weakform.HeatEquation`: when the
        reference-configuration form is active, the capacity is integrated
        over the reference volume with the reference density.
    space: ModelingSpace, optional
        Modeling space used to build the weak form. Default to active one.
    """

    def __init__(self, thermal_constitutivelaw, name="", nlgeom=None, space=None):
        if isinstance(thermal_constitutivelaw, str):
            thermal_constitutivelaw = ConstitutiveLaw.get_all()[thermal_constitutivelaw]

        WeakFormBase.__init__(self, name, space)

        self.space.new_variable("Temp")  # temperature

        self.constitutivelaw = thermal_constitutivelaw
        self.time_evolution = FIRST_ORDER
        self.__nlgeom = nlgeom

    def initialize(self, assembly, pb):
        if not (np.isscalar(pb.get_dof_solution())):
            assembly.sv["Temp"] = assembly.convert_data(
                pb.get_temp(), convert_from="Node", convert_to="GaussPoint"
            )
        else:
            assembly.sv["Temp"] = 0

    def update(self, assembly, pb):
        assembly.sv["Temp"] = assembly.convert_data(
            pb.get_temp(), convert_from="Node", convert_to="GaussPoint"
        )

    def get_weak_equation(self, assembly, pb):
        rho_c = self.constitutivelaw.density * self.constitutivelaw.specific_heat
        # reference measure on an updated mesh (unity otherwise)
        rho_c = rho_c * reference_volume_weight(assembly)

        op_temp = self.space.variable(
            "Temp"
        )  # temperature increment (incremental weakform)
        return rho_c * op_temp.virtual * op_temp

    def get_storage_value(self, assembly, pb):
        return assembly.sv["Temp"]

    def get_nodal_storage_value(self, assembly, pb):
        """Nodal temperatures in the global DOF layout (0 before a solution)."""
        if np.isscalar(pb.get_dof_solution()):
            return 0
        n_nodes = assembly.mesh.n_nodes
        rank = self.space.variable_rank("Temp")
        value = np.zeros(self.space.nvar * n_nodes)
        value[rank * n_nodes : (rank + 1) * n_nodes] = pb.get_temp()
        return value

    def get_weak_equation_for_value(self, assembly, pb, value):
        rho_c = self.constitutivelaw.density * self.constitutivelaw.specific_heat
        # reference measure on an updated mesh (unity otherwise)
        rho_c = rho_c * reference_volume_weight(assembly)
        return rho_c * self.space.variable("Temp").virtual * value

    @property
    def nlgeom(self):
        """Geometry option given at construction (None, False, True or 'TL')."""
        return self.__nlgeom
