"""Mixed Stress Equilibrium weak form."""

from fedoo.weakform._axi_utils import axi_hoop_strain_op, axi_radius
from fedoo.weakform.stress_equilibrium import (
    StressEquilibrium,
    _check_F_validity,
    _comp_grad_disp,
)
from fedoo.util.voigt_tensors import StressTensorList
import numpy as np

# Voigt matrix of the symmetric identity on engineering strains
_SYM_IDENTITY = (1.0, 1.0, 1.0, 0.5, 0.5, 0.5)


def _gp_tangent(tangent, n_gp):
    """Return a tangent given as nested lists or arrays as a (6, 6, n_gp) array."""
    if isinstance(tangent, np.ndarray) and tangent.ndim == 3:
        return tangent
    out = np.empty((6, 6, n_gp), order="F")
    for i in range(6):
        for j in range(6):
            out[i, j, :] = tangent[i][j]
    return out


_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _transport_tangent(tangent, A):
    """Tangent of ``A X A^T`` stresses, conjugate strains following by duality."""
    T = np.empty((6, 6) + A.shape[2:])
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            T[a, b] = A[i, k] * A[j, l]
            if k != l:
                T[a, b] += A[i, l] * A[j, k]
    return np.einsum("ikn,kln,jln->ijn", T, tangent, T, order="F")


def _isochoric_tangent(tangent, stress, pressure):
    r"""Lie tangent of :math:`\mathrm{dev}\,\bar\tau - P\mathbf{1}` at fixed P.

    ``tangent`` and ``stress`` are the Lie tangent and the stress of the law
    on the isochoric gradient: :math:`\mathbb{P}:\bar c:\mathbb{P}
    - \tfrac23(s\otimes\mathbf{1} + \mathbf{1}\otimes s)
    + \tfrac23\mathrm{tr}\bar\tau\,\mathbb{P} + 2P\,\mathbb{I}`.
    """
    row = tangent[:3].mean(axis=0)
    col = tangent[:, :3].mean(axis=1)
    out = np.array(tangent, order="F", copy=True)
    out[:3] -= row
    out[:, :3] -= col[:, None]
    out[:3, :3] += row[:3].mean(axis=0)
    trace = stress[0] + stress[1] + stress[2]
    dev = np.array(stress, copy=True)
    dev[:3] -= trace / 3.0
    out[:, :3] -= (2.0 / 3.0) * dev[:, None]
    out[:3] -= (2.0 / 3.0) * dev
    diagonal = (2.0 / 3.0) * trace + 2.0 * pressure
    for i in range(6):
        out[i, i] += _SYM_IDENTITY[i] * diagonal
    out[:3, :3] -= (2.0 / 9.0) * trace
    return out


def _inverse_right_cauchy_green(sv, lnJ):
    """Voigt components of C^-1, from the isochoric gradient stored in sv."""
    if "F" not in sv:
        return (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    F = np.asarray(sv["F"]).transpose(2, 0, 1)
    C_inv = (
        np.linalg.inv(F.transpose(0, 2, 1) @ F)
        * np.exp(-2.0 / 3.0 * lnJ)[:, None, None]
    )
    return [C_inv[:, i, j] for i, j in _VOIGT]


class StressEquilibriumMixed(StressEquilibrium):
    r"""
    Mixed displacement/pressure weak formulation for solid mechanics.

    This weak formulation is suitable for nearly incompressible materials.
    It introduces a pressure variable to treat the volumetric behavior
    separately from the deviatoric behavior, avoiding volumetric locking.

    The element formulation should satisfy the LBB condition (e.g. Q2-Q1 or
    P1+/P1).

    In finite strain the law is evaluated on the isochoric gradient
    :math:`\bar F = J^{-1/3} F` and the Kirchhoff stress is
    :math:`\tau = \mathrm{dev}\,\bar\tau - P\mathbf{1}`, with the
    constraint :math:`P = -K \ln J`: ``Pressure`` is the Kirchhoff pressure
    of the volumetric energy :math:`\tfrac{K}{2}\ln^2 J`, and the Cauchy
    pressure is ``Pressure`` divided by :math:`J`. ``assembly.sv["Stress"]``
    is the Cauchy stress :math:`\tau / J`. The total and updated Lagrangian
    formulations assemble the same residual and the same tangent.

    Parameters
    ----------
    constitutivelaw: ConstitutiveLaw
        Material constitutive law.
    name: str, optional
        Name of the weak form.
    nlgeom: bool, optional
        Non-linear geometry flag.
    bulk_modulus: float, optional
        Bulk modulus used for scaling the pressure equation. If None, it
        is estimated from the tangent matrix trace.
        Note: This is used for scaling the pressure constraint equation.
    convert_tangent: bool, default=True
        Convert the constitutive corotational Kirchhoff tangent to the
        formulation tangent.
    space: ModelingSpace, optional
        Modeling space.

    Attributes
    ----------
    symmetrized_matrix : bool
        Only used when nlgeom is False.
        If True, the deviatoric tangent is computed using the symmetric
        projection (P:H:P) to ensure a symmetric displacement stiffness block.
        If False, a single projection (P:H) is used. Default is True.
    """

    def __init__(
        self,
        constitutivelaw,
        bulk_modulus=None,
        convert_tangent=True,
        name="",
        nlgeom=None,
        space=None,
    ):
        super().__init__(
            constitutivelaw,
            convert_tangent=convert_tangent,
            name=name,
            nlgeom=nlgeom,
            space=space,
        )

        self.space.new_variable("Pressure")
        self.bulk_modulus = bulk_modulus
        self.symmetrized_matrix = True

    def get_weak_equation(self, assembly, pb):
        """Get the weak equation related to the current problem state."""
        if assembly._nlgeom:
            return self._finite_strain_weak_equation(assembly)
        # -----------------------------------------------------------
        # 1. Kinematics (small strain)
        # -----------------------------------------------------------
        eps = self.space.op_strain()
        initial_stress = assembly.sv["Stress"]
        if self.space.is_axisymmetric:
            rr = axi_radius(assembly)
            eps[2] = axi_hoop_strain_op(self.space, rr)

        # -----------------------------------------------------------
        # 2. Decompose Stress and Tangent Matrix
        # -----------------------------------------------------------
        H = assembly.sv["TangentMatrix"]

        # p_mat is > 0 for compressive
        if not (np.isscalar(initial_stress) and initial_stress == 0):
            p_mat = (-1 / 3.0) * (
                initial_stress[0] + initial_stress[1] + initial_stress[2]
            )
            sigma_dev = [initial_stress[i] + (p_mat if i < 3 else 0) for i in range(6)]
        else:
            p_mat = 0
            sigma_dev = [0 for i in range(6)]

        # Decompose Tangent Matrix H into Deviatoric and Volumetric parts
        # row_p[j] = d(p_mat)/d(eps_j) = 1/3 * sum_i=1..3 H[i][j]
        # Compute exact single-projected tangent: H_dev = P:H

        if self.symmetrized_matrix:
            # Compute the symmetric dev part of the tangent matrix: Hdv = P:H:P
            row_p = [(H[0][j] + H[1][j] + H[2][j]) / 3.0 for j in range(6)]
            col_p = [(H[i][0] + H[i][1] + H[i][2]) / 3.0 for i in range(6)]
            vol_vol = (row_p[0] + row_p[1] + row_p[2]) / 3.0

            H_dev = [
                [
                    H[i][j]
                    - (row_p[j] if i < 3 else 0.0)
                    - (col_p[i] if j < 3 else 0.0)
                    + (vol_vol if (i < 3 and j < 3) else 0.0)
                    for j in range(6)
                ]
                for i in range(6)
            ]
        else:
            # H_dev[i][j] = H[i][j] - I[i] * row_p[j]
            # This removes the stiff volumetric part from the displacement stiffness
            row_p = [(H[0][j] + H[1][j] + H[2][j]) / 3.0 for j in range(6)]
            H_dev = [
                [H[i][j] - (row_p[j] if i < 3 else 0.0) for j in range(6)]
                for i in range(6)
            ]

        # -----------------------------------------------------------
        # 3. Pressure Variables
        # -----------------------------------------------------------
        # P_inc: Incremental pressure (operator used to build the stiffness matrix)
        P_inc = self.space.variable("Pressure")

        # P_curr: Current total pressure at gauss points
        P_curr = assembly.sv["_Pressure_gp"]

        # Total Pressure used for equilibrium
        P_total = P_inc + P_curr

        # -----------------------------------------------------------
        # 4. Momentum Equation (Displacement)
        # -----------------------------------------------------------
        # The weak form for the momentum equation is based on a deviatoric/volumetric
        # split of the stress tensor: sigma = sigma_dev - p * I (p>0 in compression))
        # The virtual work is integral(delta_eps : sigma) dV
        # delta_eps : sigma = delta_eps_dev : sigma_dev + delta_eps_vol * p
        # The implementation below is equivalent to:
        # delta_eps : (H_dev:eps + sigma_dev) + delta_eps_vol * P_total

        sigma_wf = []
        for i in range(6):
            # Constant part (sigma_dev) + Linear part from Displacement (H_dev * eps)
            val = (
                sum([0 if eps[j] == 0 else eps[j] * H_dev[i][j] for j in range(6)])
                + sigma_dev[i]
            )
            # Add Pressure part (Volumetric)
            if i < 3:
                val = val - P_total
            sigma_wf.append(val)

        DiffOp = sum(
            [0 if eps[i] == 0 else eps[i].virtual * sigma_wf[i] for i in range(6)]
        )

        # Add geometric stiffness if requested (same as standard StressEquilibrium)
        if self.geometric_stiffness and not (
            np.isscalar(initial_stress) and initial_stress == 0
        ):
            DiffOp = DiffOp + sum(
                [
                    0
                    if self._nl_strain_op_vir[i] == 0
                    else self._nl_strain_op_vir[i] * initial_stress[i]
                    for i in range(6)
                ]
            )

        # -----------------------------------------------------------
        # 5. Pressure Constraint Equation
        # -----------------------------------------------------------
        # constraint on p = p_mat
        if self.bulk_modulus is None:
            # Bulk modulus read from the tangent: K = (1/9) sum_{i,j<3} H[i][j]
            # (this equals vol_vol of the P:H:P split).
            K_scale = sum(H[i][j] for i in range(3) for j in range(3)) / 9.0
            K_scale = np.where(K_scale == 0, 1.0, K_scale)
        else:
            K_scale = self.bulk_modulus

        # d(p_mat) term
        dp_mat = -sum([0 if eps[j] == 0 else eps[j] * row_p[j] for j in range(6)])

        # Constraint Weak Form: integral( delta_P * 1/K * (P_total - p_mat_total) )
        pressure_residual = (1.0 / K_scale) * (-P_curr + p_mat)
        pressure_stiffness_term = (1.0 / K_scale) * (-P_inc + dp_mat)

        DiffOp += P_inc.virtual * (pressure_residual + pressure_stiffness_term)

        # Axisymmetric volume integration factor
        if self.space.is_axisymmetric:
            DiffOp = DiffOp * ((2 * np.pi) * rr)

        return DiffOp

    def _finite_strain_weak_equation(self, assembly):
        """Weak equation per reference volume, pulled back (TL) or pushed (UL)."""
        if self.bulk_modulus is None:
            raise ValueError(
                "bulk_modulus must be explicitly defined for non-linear geometry "
                "in Mixed formulations."
            )
        sv = assembly.sv
        n_gp = assembly.n_gauss_points
        lnJ = sv.get("lnJ", np.zeros(n_gp))
        if assembly._nlgeom == "TL":
            if self.space.is_axisymmetric:
                raise NotImplementedError(
                    "'2Daxi' ModelingSpace is not implemented with the total "
                    "lagrangian formulation for the mixed (u, p) weak form. "
                    "Use updated lagrangian instead."
                )
            eps = self.space.op_strain(sv["DispGradient"])
            stress = sv.get("PK2", 0)
            # d(ln J) = C^-1 : dE, on the reference volume
            volume_weights, scale = _inverse_right_cauchy_green(sv, lnJ), 1.0
        else:
            eps = self.space.op_strain()
            stress = sv["Stress"]
            if self.space.is_axisymmetric:
                rr = axi_radius(assembly)
                eps[2] = axi_hoop_strain_op(self.space, rr)
            # d(ln J) = tr(d eps), and dV = dv / J
            volume_weights, scale = (1.0, 1.0, 1.0, 0.0, 0.0, 0.0), np.exp(-lnJ)

        tangent = sv.get("_MixedTangent")
        if tangent is None:  # undeformed state
            tangent = _isochoric_tangent(
                _gp_tangent(sv["TangentMatrix"], n_gp), np.zeros((6, n_gp)), 0.0
            )
        no_stress = np.isscalar(stress) and stress == 0

        P_inc = self.space.variable("Pressure")
        P_curr = sv["_Pressure_gp"]
        active = [i for i in range(6) if not (np.isscalar(eps[i]) and eps[i] == 0)]

        DiffOp = 0
        dlnJ = 0
        for i in active:
            val = sum(eps[j] * tangent[i][j] for j in active)
            if not no_stress:
                val = val + stress[i]
            weight = volume_weights[i]
            if not (np.isscalar(weight) and weight == 0):
                val = val - P_inc * (scale * weight)
                dlnJ = dlnJ + eps[i] * (scale * weight)
            DiffOp = DiffOp + eps[i].virtual * val

        if self.geometric_stiffness and not no_stress:
            DiffOp = DiffOp + sum(
                [
                    0
                    if self._nl_strain_op_vir[i] == 0
                    else self._nl_strain_op_vir[i] * stress[i]
                    for i in range(6)
                ]
            )

        # constraint -ln J - P / K = 0, weighted on the reference volume
        constraint = scale * (-lnJ - P_curr / self.bulk_modulus)
        DiffOp = DiffOp + P_inc.virtual * (
            constraint - dlnJ - P_inc * (scale / self.bulk_modulus)
        )

        if self.space.is_axisymmetric:
            DiffOp = DiffOp * ((2 * np.pi) * rr)
        return DiffOp

    def initialize(self, assembly, pb):
        super().initialize(assembly, pb)
        assembly.sv["_Pressure_gp"] = 0
        assembly.sv["StressDev"] = assembly.sv["Stress"]
        assembly.sv["StrainIsochoric"] = assembly.sv["Strain"]
        if assembly._nlgeom:
            assembly.sv["lnJ"] = np.zeros(assembly.n_gauss_points)

    @staticmethod
    def _restore_start(assembly):
        # give back the committed total stress and strain lent to the law
        start = assembly.sv_start
        if "_TotalStress" in start:
            start["Stress"] = start.pop("_TotalStress")
            start["Strain"] = start.pop("_TotalStrain")

    def set_start(self, assembly, pb):
        """Start a new time increment."""
        if not assembly._nlgeom or np.array_equal(assembly.sv["DispGradient"], 0):
            super().set_start(assembly, pb)
            return
        sv, start = assembly.sv, assembly.sv_start
        pk2 = sv.get("PK2")
        incremental = "DStrain" in sv
        if incremental:
            # the base class transports the start strain: the isochoric one
            total_start, start["Strain"] = start["Strain"], start["StrainIsochoric"]
        super().set_start(assembly, pb)
        if incremental:
            start["Strain"] = total_start
            sv["StrainIsochoric"] = sv["Strain"]
            sv["Strain"] = sv["Strain"].copy(asarray=True)
            sv["Strain"].array[:3] += (1 / 3.0) * sv["lnJ"]
        if pk2 is not None:
            sv["PK2"] = pk2  # the base class pulls back with the isochoric F

    def to_start(self, assembly, pb):
        """Reset the current time increment."""
        self._restore_start(assembly)
        super().to_start(assembly, pb)

    def update(self, assembly, pb):
        """Update the weakform to the current state.

        This method is applyed before the update of constutive law (stress and
        stiffness matrix).
        """
        super().update(assembly, pb)
        # get and store the current pressure at GaussPoint from the pressure field
        pressure_gp = assembly.get_gp_results(
            self.space.variable("Pressure"), pb.get_dof_solution()
        )
        assembly.sv["_Pressure_gp"] = pressure_gp
        if assembly._nlgeom:
            # the law integrates the isochoric state from its committed value;
            # the totals are given back in update_2 (or to_start)
            start = assembly.sv_start
            if "_TotalStress" not in start:
                start["_TotalStress"], start["_TotalStrain"] = (
                    start["Stress"],
                    start["Strain"],
                )
            start["Stress"] = start["StressDev"]
            start["Strain"] = start["StrainIsochoric"]
            assembly.sv["Stress"] = assembly.sv["StressDev"]

    def update_2(self, assembly, pb):
        """Update the weakform to the current state.

        This method is applyed after the constutive law update (stress and
        stiffness matrix).
        """
        super().update_2(assembly, pb)
        if not assembly._nlgeom:
            return
        self._restore_start(assembly)
        sv = assembly.sv
        if np.isscalar(sv["Stress"]):
            return
        lnJ = sv["lnJ"]
        volume = np.exp(lnJ)
        pressure = sv["_Pressure_gp"]

        # the law returns the Kirchhoff stress of the isochoric gradient (det = 1)
        sv["StressDev"] = sv["Stress"]
        law_stress = sv["Stress"].asarray()
        cauchy = np.array(law_stress, copy=True)
        cauchy[:3] -= (law_stress[0] + law_stress[1] + law_stress[2]) / 3.0 + pressure
        sv["Stress"] = StressTensorList(cauchy / volume)

        if assembly._nlgeom == "TL":
            F = np.asfortranarray(sv["F"] * volume ** (1 / 3.0))
            sv["PK2"] = sv["Stress"].cauchy_to_pk2(F)
        if "DStrain" not in sv:
            # the strain of the isochoric gradient misses ln(J) / 3
            sv["StrainIsochoric"] = sv["Strain"]
            sv["Strain"] = sv["Strain"].copy(asarray=True)
            sv["Strain"].array[:3] += (1 / 3.0) * lnJ

        if getattr(pb, "_line_search_update", False):
            return
        tangent = _gp_tangent(sv["TangentMatrix"], assembly.n_gauss_points)
        if assembly._nlgeom == "TL":
            # dS/dE of the isochoric gradient, pushed to its Lie tangent
            tangent = _transport_tangent(tangent, sv["F"])
        tangent = _isochoric_tangent(tangent, law_stress, pressure)
        if assembly._nlgeom == "TL":
            F_inv = np.linalg.inv(F.transpose(2, 0, 1)).transpose(1, 2, 0)
            tangent = _transport_tangent(tangent, F_inv)
        else:
            tangent = tangent / volume
        sv["_MixedTangent"] = tangent

    @property
    def incompressibility(self):
        """Not used: the mixed formulation already avoids volumetric locking."""
        return None

    @incompressibility.setter
    def incompressibility(self, value):
        if value is not None:
            raise ValueError(
                "incompressibility can't be activated for Mixed formulation"
            )

    def _comp_F(self, assembly, displacement):
        # compute only the isochoric part of F and volume change J
        grad_values = _comp_grad_disp(assembly, displacement)

        eye_3 = np.empty((3, 3, 1), order="F")
        eye_3[:, :, 0] = np.eye(3)
        F1 = np.add(eye_3, grad_values, order="F")

        # Reject inverted trial states (det F <= 0) BEFORE log(J) turns
        # them into silent NaNs, then save ln J for the pressure constraint
        J = _check_F_validity(F1)
        assembly.sv["lnJ"] = np.log(J)

        F1 = F1 * (J.reshape(assembly.n_elm_gp, -1).ravel() ** (-1 / 3))

        assembly.sv["F"] = F1
        if "F" not in assembly.sv_start:
            F0 = np.empty_like(F1)
            F0[...] = eye_3
            assembly.sv_start["F"] = F0
