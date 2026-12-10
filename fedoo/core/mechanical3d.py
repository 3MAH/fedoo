"""Not intended for public use, excepted to derive new mechanical constitutivelaw"""

# baseclass
from copy import copy, deepcopy

import numpy as np
from simcoon import Rotation
from fedoo.core.base import ConstitutiveLaw
from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

# Reduced stress states: Voigt slots kept by the static condensation. The
# stress of every other slot is zero ("1Dstress": beam fibers, sigma_11 only).
_KEPT_COMPONENTS = {"2Dstress": (0, 1, 3), "1Dstress": (0,)}
# Number of direct stress components of each reduced state (UMAT ``ndi``).
_NDI = {"2Dstress": 2, "1Dstress": 1}
# Stress-free slots of each reduced state, whose strain is an unknown of the
# material point.
_FREE_COMPONENTS = {
    dimension: [slot for slot in range(6) if slot not in kept]
    for dimension, kept in _KEPT_COMPONENTS.items()
}


def _dense_tangent(H):
    """Return H as a float (6, 6) or (6, 6, n) array, broadcasting scalars."""
    if isinstance(H, np.ndarray) and H.dtype != object:
        return np.asarray(H, dtype=float)
    entries = [[np.asarray(H[i][j], dtype=float) for j in range(6)] for i in range(6)]
    n_points = max(entry.size for row in entries for entry in row)
    if all(entry.ndim == 0 for row in entries for entry in row):
        return np.array(entries, dtype=float)
    dense = np.empty((6, 6, n_points))
    for i in range(6):
        for j in range(6):
            dense[i, j] = entries[i][j]
    return dense


class Mechanical3D(ConstitutiveLaw):
    """Base class for mechanical constitutive laws.

    Attributes
    ----------
    is_isotropic : bool
        Whether the constitutive response is invariant under material-frame
        rotations. Subclasses should set this to ``True`` only when rotating
        the constitutive operator cannot change the response.
    manages_material_frame : bool
        Whether the constitutive law transports its own material frame during
        finite-strain updates. When ``False``, Fedoo maintains the current
        orientation for anisotropic laws.
    supports_total_formulation : bool
        Whether the law can run under the total formulation, which the weak
        form selects with ``nlgeom="TL"``: it is then fed the material
        logarithmic strain ``ln U`` and must return the Cauchy stress together
        with the tangent of the stress conjugate to ``ln U``. Default ``False``:
        the law keeps the "log_r" rate update under ``nlgeom="TL"``.

    Finite-strain constitutive convention
    --------------------------------------
    Solid laws return true Cauchy stress in ``assembly.sv["Stress"]`` and an
    unnormalized corotational Kirchhoff tangent in
    ``assembly.sv["TangentMatrix"]``.  The latter relates the objective rate
    of ``tau = J sigma`` to the corotational strain increment.  The associated
    stress-equilibrium weak form converts this box tangent to ``dS/dE`` for TL
    or to the spatial Lie tangent for UL.

    Strain / stress 6-vector slot ordering
    --------------------------------------
    Strains and stresses are stored as 6-vectors (Voigt-like) at every Gauss
    point. The slot interpretation depends on the active ``ModelingSpace``:

    =========  ===================  ===========================  ===================
    slot       3D                   2Dplane (plane strain)       2Daxi
    =========  ===================  ===========================  ===================
    0          ε_xx                 ε_xx                         ε_rr
    1          ε_yy                 ε_yy                         ε_zz   (z = Y axis)
    2          ε_zz                 0  (unused)                  ε_θθ   (= u_r / R)
    3          γ_xy                 γ_xy                         γ_rz
    4          γ_xz                 0                            0  (γ_rθ = 0 by sym.)
    5          γ_yz                 0                            0  (γ_θz = 0 by sym.)
    =========  ===================  ===========================  ===================

    For ``2Dstress`` (plane stress), the slot layout is the same as
    ``2Dplane``, but the constitutive law internally computes a nonzero
    out-of-plane strain ε_zz so that σ_zz = 0 — the symbolic strain
    operator places 0 in slot 2, but post-processed strain output from
    a constitutive law that relaxes σ_zz may have a nonzero ε_zz that
    is not reflected in slot 2.

    Rationale for the 2Daxi mapping
    -------------------------------
    In axisymmetric kinematics, γ_rθ = γ_θz = 0 by symmetry, so γ_rz is the
    only nonzero shear — exactly as γ_xy is the only nonzero shear in 2D
    plane strain / plane stress. Placing γ_rz in slot 3 keeps slot 3 = "the
    in-plane shear" across all 2D regimes, so element B-matrices, the
    assembly pipeline, and most constitutive-law code are dimension-agnostic
    in their handling of slot 3. The 3D-Voigt slot 2 (normally ε_zz in
    Cartesian) is repurposed to carry ε_θθ; the physical ε_zz of 2Daxi
    lives in slot 1 because z is along the Y axis (z ≡ Y, r ≡ X).

    Convention
    ----------
    For a 2Daxi mesh, ``mesh.nodes[:, 0]`` is the radial coordinate r and
    ``mesh.nodes[:, 1]`` is the axial coordinate z. The symmetry axis is the
    Y axis in 2D; after ``axisymmetric_extrusion`` the symmetry axis becomes
    Z in the resulting 3D mesh.

    Implication for orthotropic / anisotropic constitutive laws
    -----------------------------------------------------------
    The 6×6 tangent matrix produced by a constitutive law is consumed by
    fedoo with the slot mapping above. For a law whose material directions
    are labelled (1, 2, 3): in 2Daxi, axis 1 is r, axis 2 is z, **axis 3 is
    the hoop direction**. Authors of orthotropic / anisotropic laws should
    declare moduli with this convention in mind; otherwise the user-supplied
    "direction 3" stiffness will be silently applied to the hoop response.

    Theory of axisymmetric kinematics
    ---------------------------------
    Label the reference configuration in cylindrical coordinates
    ``(R, Θ, Z)`` and the current configuration ``(r, θ, z)``. An
    axisymmetric motion *without twist* satisfies::

        r = r(R, Z),   z = z(R, Z),   θ = Θ.

    In the orthonormal cylindrical bases ``(e_R, e_Θ, e_Z)`` and
    ``(e_r, e_θ, e_z)`` the deformation gradient takes the block form

    .. math::

        F = \\frac{\\partial r}{\\partial R}\\, e_r \\!\\otimes\\! e_R
          + \\frac{\\partial r}{\\partial Z}\\, e_r \\!\\otimes\\! e_Z
          + \\frac{\\partial z}{\\partial R}\\, e_z \\!\\otimes\\! e_R
          + \\frac{\\partial z}{\\partial Z}\\, e_z \\!\\otimes\\! e_Z
          + \\frac{r}{R}\\, e_θ \\!\\otimes\\! e_Θ.

    Two consequences are load-bearing for the implementation:

    * **Block structure.** All hoop-coupling components vanish:
      ``F_rΘ = F_zΘ = F_θR = F_θZ = 0``. Therefore γ_rθ = γ_θz = 0 in
      every kinematic measure, which is why slot 3 (γ_rz) is the only
      shear component in 2Daxi (slots 4 and 5 are identically zero).

    * **Hoop deformation gradient.** The hoop stretch is
      ``λ_θ = F_θΘ = r/R = 1 + u_r/R`` (where ``u_r = r − R`` is the
      *total* radial displacement and ``R`` is the *reference* radial
      coordinate). At small strain ``r ≈ R`` and this reduces to the
      conventional ``ε_θθ = u_r/r``, which is what fedoo's
      ``_comp_linear_strain`` and the small-strain weakforms compute via
      the symbolic operator ``space.variable("DispX") * (1/r_gp)``. At
      finite strain the two definitions differ; fedoo's UL + 2Daxi
      pipeline therefore divides ``u_r`` by the *reference* radius
      ``R = mesh.nodes[:, 0]`` (captured at problem ``initialize`` as
      ``assembly.sv["_R0_gausspoints"]``), not by ``r_current``.

    See Bonet & Wood, *Nonlinear Continuum Mechanics for Finite Element
    Analysis* (2008), Box 8.3; Holzapfel, *Nonlinear Solid Mechanics*
    (2000), §2.5; Belytschko, Liu & Moran, *Nonlinear Finite Elements
    for Continua and Structures* (2014), §4.5.
    """

    # Conservative default: a newly derived law is assumed anisotropic until
    # it explicitly states otherwise. The flag only skips transformations of
    # invariant constitutive operators; stresses and state variables remain
    # subject to their normal objective update.
    is_isotropic = False

    # False means this class convects the material frame for the law. Set True
    # when a law handles its own material-frame transport.
    manages_material_frame = False

    # True when the law can run under the total formulation (nlgeom="TL"): fed ln U in
    # reference components, it returns the Cauchy stress and the box tangent of the
    # stress T conjugate to ln U, dT/d(ln U).
    supports_total_formulation = False

    def __init__(self, density=None, name=""):
        ConstitutiveLaw.__init__(self, name)
        self.density = density
        # True when the tangent is based on deformation-gradient rather than
        # logarithmic-strain kinematics, as for hyperelastic materials.
        self._Lt_from_F = False

    def set_density(self, density):
        """Set the mass density associated with this mechanical material."""
        self.density = density
        return self

    def get_H_plane_stress(self, H):
        """
        Convert a full 3D tangent matrix H in an equivalent behavior in 2D with the plane stress assumption.

        Parameters
        ----------
        H : TYPE
            Full 3D tangent matrix

        Returns
        -------
        H_plane_stress

        Notes
        -----
        The three out-of-plane stresses (ZZ, XZ, YZ) vanish: this is
        :meth:`get_H_condensed` on the in-plane slots ``(0, 1, 3)``. For a
        material without coupling between the in-plane components and the
        transverse shears (isotropic, or orthotropic with an axis normal to
        the plane) it reduces to the condensation of the ZZ component alone.
        """
        return self.get_H_condensed(H, _KEPT_COMPONENTS["2Dstress"])

    def condense_tangent(self, H, dimension):
        """Condense a 3D tangent onto the stress state ``dimension``.

        ``H`` is returned unchanged unless ``dimension`` is a reduced stress
        state (``"2Dstress"`` or ``"1Dstress"``).
        """
        if dimension == "2Dstress":
            return self.get_H_plane_stress(H)
        if dimension in _KEPT_COMPONENTS:
            return self.get_H_condensed(H, _KEPT_COMPONENTS[dimension])
        return H

    @staticmethod
    def get_H_condensed(H, kept):
        """Statically condense a 3D tangent onto the Voigt slots ``kept``.

        The stress of the other slots is zero: the returned tangent is the
        Schur complement :math:`H_{kk} - H_{kc} H_{cc}^{-1} H_{ck}`. Its rows
        and columns of the condensed slots are zero.

        Parameters
        ----------
        H : array_like
            Full 3D tangent, of shape (6, 6) or (6, 6, n_points). Entries may
            be scalars or point-wise arrays.
        kept : sequence of int
            Voigt slots whose strain is prescribed, e.g. ``(0,)`` for a
            uniaxial stress state.

        Returns
        -------
        numpy.ndarray
            Condensed tangent with the shape of the dense input.

        Notes
        -----
        A condensed slot whose row and column are zero carries no stiffness
        and no coupling: it is left out of the Schur complement. A tangent
        already condensed (all such slots zero) is therefore returned
        unchanged on its kept block, and the operation is idempotent.
        """
        H = _dense_tangent(H)
        kept = list(kept)
        condensed = [i for i in range(6) if i not in kept]
        single = H.ndim == 2
        points = (H[..., None] if single else H).transpose(2, 0, 1)
        n_points = len(points)
        H_kk = points[np.ix_(range(n_points), kept, kept)]
        H_kc = points[np.ix_(range(n_points), kept, condensed)]
        H_cc = points[np.ix_(range(n_points), condensed, condensed)]
        H_ck = points[np.ix_(range(n_points), condensed, kept)]
        empty = ~(np.any(H_cc != 0, axis=1) | np.any(H_cc != 0, axis=2))
        if np.any(empty):
            # unit pivot on the slots without stiffness: they drop out
            slot = np.arange(len(condensed))
            H_cc[:, slot, slot] = np.where(empty, 1.0, H_cc[:, slot, slot])
        reduced = np.zeros_like(points)
        reduced[np.ix_(range(n_points), kept, kept)] = H_kk - H_kc @ np.linalg.solve(
            H_cc, H_ck
        )
        reduced = np.ascontiguousarray(reduced.transpose(1, 2, 0))
        return reduced[..., 0] if single else reduced

    # Material-frame resolution

    @staticmethod
    def _data_point_count(data, tensor_order):
        """Return the number of point-wise values stored in a Fedoo array."""
        array = np.asarray(data)
        if tensor_order == 2:
            return 1 if array.ndim < 2 else array.shape[-1]
        return 1 if array.ndim < 3 else array.shape[-1]

    @staticmethod
    def _rotation_from_frames(frames, n_points=1, batch=False):
        frames = np.asarray(frames, dtype=float).reshape(-1, 3, 3)
        if len(frames) == 1 and n_points == 1 and not batch:
            return Rotation.from_matrix(frames[0])
        if len(frames) == 1:
            frames = np.repeat(frames, n_points, axis=0)
        elif n_points != 1 and len(frames) != n_points:
            raise ValueError(f"got {len(frames)} material frames for {n_points} values")
        return Rotation.from_matrix(frames)

    def _initial_material_frame(self, assembly):
        """Return the supplied, unconvected frame at every integration point."""
        frame = self.get_local_frame(assembly)
        if frame is None:
            frame = np.eye(3)[None, ...]
        frame = np.asarray(frame, dtype=float).reshape(-1, 3, 3)
        if assembly is not None and len(frame) == 1:
            n_points = getattr(
                assembly,
                "n_gauss_points",
                assembly.mesh.n_elements * assembly.n_elm_gp,
            )
            frame = np.repeat(frame, n_points, axis=0)
        return frame

    def get_current_local_frame(self, assembly=None):
        """Return the trial material frame in global coordinates.

        For a small-strain problem this is the user-provided initial frame. In
        finite strain, Fedoo-native anisotropic laws convect the committed
        frame with the current objective rotation increment.  Constitutive
        laws such as Simcoon UMATs that manage this operation internally keep
        using the initial material basis.
        """
        if assembly is None:
            return self.get_local_frame()

        has_user_frame = self.local_frame is not None
        if not getattr(assembly, "_nlgeom", False):
            # Small strain has no evolving material orientation.  With no
            # user frame the material basis is already global, so returning
            # None avoids constructing and applying identity rotations.
            return self.get_local_frame(assembly)
        if self.is_isotropic and not has_user_frame:
            return None

        base_frame = self._initial_material_frame(assembly)
        if self.manages_material_frame:
            return base_frame

        start_values = getattr(assembly, "sv_start", {})
        start_frame = np.asarray(
            start_values.get("_MaterialFrame", base_frame), dtype=float
        ).reshape(-1, 3, 3)
        if "DR" not in assembly.sv:
            current = start_frame
        else:
            increment = np.asarray(assembly.sv["DR"], dtype=float)
            if increment.shape[:2] == (3, 3):
                increment = increment.transpose(2, 0, 1)
            increment = increment.reshape(-1, 3, 3)
            current = increment @ start_frame

        # Replace instead of modifying in place: Assembly.sv_start is a
        # shallow snapshot, so replacement preserves rollback semantics.
        assembly.sv["_MaterialFrame"] = current
        return current

    def get_local_rotation(self, assembly=None, current=True, n_points=1):
        """Return a Simcoon rotation for the requested material frame."""
        if current:
            frames = self.get_current_local_frame(assembly)
        else:
            frames = self.get_local_frame(assembly)
        if frames is None:
            return None
        return self._rotation_from_frames(frames, n_points)

    # Stress, strain, and tangent transformations

    @staticmethod
    def _as_mechanical_array(value):
        if hasattr(value, "asarray"):
            value = value.asarray()
        elif hasattr(value, "array"):
            value = value.array
        return np.asarray(value, dtype=float)

    def _rotate_vector(self, value, assembly, kind, active, current=True):
        frames = (
            self.get_current_local_frame(assembly)
            if current
            else self.get_local_frame(assembly)
        )
        return self._rotate_vector_in(value, frames, kind, active)

    def _rotate_vector_in(self, value, frames, kind, active):
        """Change the basis of stress/strain Voigt vector(s) with explicit frames."""
        value = self._as_mechanical_array(value)
        n_points = self._data_point_count(value, tensor_order=2)
        if frames is None:
            return value
        frames = np.asarray(frames, dtype=float).reshape(-1, 3, 3)
        if n_points == 1 and len(frames) > 1:
            value = np.repeat(value.reshape(6, 1), len(frames), axis=1)
            n_points = len(frames)
        rotation = self._rotation_from_frames(frames, n_points, batch=value.ndim >= 2)
        apply = rotation.apply_stress if kind == "stress" else rotation.apply_strain
        return apply(value, active=active)

    def local2global_stress(self, stress, assembly=None, current=True):
        """Express stress Voigt vector(s) from material to global axes."""
        return self._rotate_vector(stress, assembly, "stress", True, current)

    def global2local_stress(self, stress, assembly=None, current=True):
        """Express stress Voigt vector(s) from global to material axes."""
        return self._rotate_vector(stress, assembly, "stress", False, current)

    def local2global_strain(self, strain, assembly=None, current=True):
        """Express engineering-strain vector(s) from material to global axes."""
        return self._rotate_vector(strain, assembly, "strain", True, current)

    def global2local_strain(self, strain, assembly=None, current=True):
        """Express engineering-strain vector(s) from global to material axes."""
        return self._rotate_vector(strain, assembly, "strain", False, current)

    def _rotate_H(self, H, assembly, active, current=True):
        H_array = np.asarray(H, dtype=float)
        n_values = self._data_point_count(H_array, tensor_order=4)
        frames = (
            self.get_current_local_frame(assembly)
            if current
            else self.get_local_frame(assembly)
        )
        if frames is None:
            return H
        frames = np.asarray(frames, dtype=float).reshape(-1, 3, 3)
        n_frames = len(frames)
        n_points = max(n_values, n_frames)
        if n_values == 1 and n_points > 1:
            H_array = np.repeat(H_array[:, :, None], n_points, axis=2)
        rotation = self._rotation_from_frames(frames, n_points, batch=H_array.ndim >= 3)
        return rotation.apply_stiffness(H_array, active=active)

    def local2global_H(self, H, assembly=None, current=True):
        """Rotate a material stiffness to global axes using Simcoon."""
        if self.is_isotropic:
            return H
        return self._rotate_H(H, assembly, True, current)

    def global2local_H(self, H, assembly=None, current=True):
        """Rotate a global stiffness to material axes using Simcoon."""
        if self.is_isotropic:
            return H
        return self._rotate_H(H, assembly, False, current)

    def _global2local_matrix_field(self, values, assembly):
        """Change both axes of one or more 3x3 matrices to the initial basis."""
        if self.local_frame is None:
            return values
        frames = self._initial_material_frame(assembly)
        matrices = np.asarray(values, dtype=float)
        single = matrices.ndim == 2
        fedoo_layout = matrices.ndim == 3 and matrices.shape[:2] == (3, 3)
        if single:
            matrices = matrices[None, ...]
        elif fedoo_layout:
            matrices = matrices.transpose(2, 0, 1)
        matrices = matrices.reshape(-1, 3, 3)
        if len(frames) == 1 and len(matrices) > 1:
            frames = np.repeat(frames, len(matrices), axis=0)
        elif len(matrices) == 1 and len(frames) > 1:
            matrices = np.repeat(matrices, len(frames), axis=0)
        elif len(frames) != len(matrices):
            raise ValueError(
                f"got {len(frames)} material frames for {len(matrices)} matrix values"
            )
        local = frames.transpose(0, 2, 1) @ matrices @ frames
        if single and len(local) == 1:
            return local[0]
        return local.transpose(1, 2, 0) if fedoo_layout else local

    def global2local_rotation_increment(self, DR, assembly=None):
        """Express a finite rotation increment in the initial material basis."""
        return self._global2local_matrix_field(DR, assembly)

    def global2local_tensor(self, tensor, assembly=None):
        """Change both axes of 3x3 tensor fields to the initial material basis."""
        return self._global2local_matrix_field(tensor, assembly)


def _constitutive_corate(assembly):
    """Objective rate the law of an assembly is run with; None under the total formulation.

    The stress-equilibrium weak form records it on the assembly at initialization. An
    assembly it did not initialize (a sub-assembly, a custom weak form) falls back on the
    ``corate`` of its weak form, then on "log_r".
    """
    if not assembly._nlgeom:
        return "log_r"
    if hasattr(assembly, "_corate"):
        return assembly._corate
    return getattr(getattr(assembly, "weakform", None), "corate", "log_r")


class MechanicalUMAT(Mechanical3D):
    """Base class for corotational user-material functions.

    ``MechanicalUMAT`` owns the Fedoo-side constitutive lifecycle: allocation
    of state and work variables, temperature lookup, local-frame changes of
    basis, the UMAT call, and conversion of stress and tangent outputs back to
    global coordinates.  A user material therefore only has to integrate its
    constitutive equations in the supplied corotational material frame.

    Parameters
    ----------
    umat : callable, optional
        Material integration function. Its signature is the same as
        :func:`simcoon.umat` after ``umat_name``::

            umat(strain, dstrain, F0, F1, stress, DR, props,
                 statev_start, time, dtime, wm_start, temperature,
                 *, ndi, tangent_mode, start, corate)

        It must return ``(stress, statev, wm, tangent)``. Subclasses may omit
        this argument and override :meth:`_call_umat`, as the Simcoon adapter
        does.
        ``start`` is True only during initialization. ``corate`` is the
        weak form's objective-rate name as a string (e.g. "log_r", "log",
        "jaumann", or "green_naghdi"). In small strain it defaults to "log_r".
    props : array_like, optional
        Material properties. One-dimensional input is stored as a Fortran
        contiguous column, matching the historical Simcoon wrapper behavior.
    n_statev : int, default=0
        Number of private state variables per integration point.
    props_label, statev_label : dict, optional
        Human-readable mappings from names to property/state indices or
        slices. State labels are exposed through ``assembly.sv_component``.
    is_isotropic : bool, default=False
        Whether the material response is invariant under frame rotations.
    tangent_from_F : bool, default=False
        Whether the returned tangent acts on the deformation gradient rather
        than logarithmic strain (used by hyperelastic materials).
    use_elastic_tangent : bool, default=True
        Provide a safe stiffness for elastic prediction. By default, use the
        initialization tangent in the weak form's tangent measure.
    tangent_mode : int, default=1
        Tangent selector forwarded unchanged to the UMAT callback. Its meaning
        is up to the callback; :class:`fedoo.constitutivelaw.Simcoon` uses the
        simcoon numbering (0 elastic, 1 continuum, 2 algorithmic).
    reduced_states : tuple of str, default=()
        Reduced stress states that the callback enforces itself, among
        ``"2Dstress"`` (plane stress, ``ndi=2``) and ``"1Dstress"`` (uniaxial
        stress, ``ndi=1``). For a declared state the callback must return a
        stress whose out-of-state components are zero, solving the
        corresponding strains itself; its tangent may be the full 3D one
        (Fedoo condenses it) or already condensed. A state that is not
        declared is refused with a ``NotImplementedError``: condensing the
        tangent of a law that still returns a 3D stress would give a wrong
        stress with an inconsistent tangent.
    density : float, optional
        Material mass density.
    name : str, optional
        Fedoo constitutive-law registration name.

    Attributes
    ----------
    required_corate : str, tuple of str, or None
        Accepted ``weakform.corate`` values for finite-strain use. Set this on
        a subclass or instance when the law requires a particular objective
        rate. The default ``None`` accepts any rate. Fedoo checks the value at
        initialization; the selected rate is passed to the callback.

    Notes
    -----
    In finite strain, the weak form owns and updates the deformation-gradient
    field. ``MechanicalUMAT`` consumes that field as ``F0`` and ``F1`` and
    never initializes or overwrites it.

    Private state variables are deliberately opaque to Fedoo. The callback is
    responsible for their objective transport, using the supplied ``DR`` when
    tensor-valued state is present.

    Initial values can be assigned to a particular assembly before problem
    initialization with :meth:`set_initial_statev`. The values are stored on
    the assembly, so one material instance can be reused with different
    initial states.
    """

    manages_material_frame = True
    required_corate = None

    def __init__(
        self,
        umat=None,
        props=None,
        n_statev=0,
        *,
        props_label=None,
        statev_label=None,
        is_isotropic=False,
        tangent_from_F=False,
        use_elastic_tangent=True,
        tangent_mode=1,
        reduced_states=(),
        density=None,
        name="",
    ):
        super().__init__(name=name, density=density)
        reduced_states = tuple(reduced_states)
        unknown = [state for state in reduced_states if state not in _KEPT_COMPONENTS]
        if unknown:
            raise ValueError(
                f"unknown reduced stress state(s) {unknown}; "
                f"expected names among {sorted(_KEPT_COMPONENTS)}"
            )
        self.reduced_states = reduced_states
        if umat is not None and not callable(umat):
            raise TypeError("umat must be callable")
        if not isinstance(n_statev, (int, np.integer)) or n_statev < 0:
            raise ValueError("n_statev must be a non-negative integer")

        self.umat = umat
        if props is None:
            props = np.array([], dtype=float)
        self.props = np.asfortranarray(np.c_[props])
        self.n_statev = int(n_statev)
        self.props_label = dict(props_label or {})
        self.statev_label = dict(statev_label or {})
        self.is_isotropic = bool(is_isotropic)
        self._Lt_from_F = bool(tangent_from_F)
        # Keep the historical public name used by Simcoon and FE2.
        self.use_elastic_lt = bool(use_elastic_tangent)
        self.tangent_mode = tangent_mode

    def _validate_kinematics(self, assembly):
        """Validate optional objective-rate requirements of a UMAT."""
        if not assembly._nlgeom or self.required_corate is None:
            return
        weakform = getattr(assembly, "weakform", None)
        corate = getattr(weakform, "corate", None)
        if corate is None:
            return
        corate = str(corate).lower()
        required = self.required_corate
        if isinstance(required, str):
            required = (required,)
        required = tuple(value.lower() for value in required)
        if corate not in required:
            choices = " or ".join(repr(value) for value in required)
            raise ValueError(
                f"{type(self).__name__} requires corate={choices} in finite "
                f"strain, got {corate!r}"
            )

    def _call_umat(
        self,
        strain,
        dstrain,
        F0,
        F1,
        stress,
        DR,
        props,
        statev_start,
        time,
        dtime,
        wm_start,
        temperature,
        *,
        ndi,
        tangent_mode,
        start,
        corate,
    ):
        """Invoke the configured user-material function."""
        if self.umat is None:
            raise NotImplementedError(
                "MechanicalUMAT requires a umat callback or a _call_umat override"
            )
        return self.umat(
            strain,
            dstrain,
            F0,
            F1,
            stress,
            DR,
            props,
            statev_start,
            time,
            dtime,
            wm_start,
            temperature,
            ndi=ndi,
            tangent_mode=tangent_mode,
            start=start,
            corate=corate,
        )

    def _umat_options(self, assembly, *, in_material_frame, ndi):
        """Return adapter-specific options and whether its tangent is converted."""
        return {}, False

    def _serves_reduced_state(self, ndi, assembly=None):
        """Whether the UMAT returns the reduced state ``ndi`` fully condensed.

        True means that both the stress and the tangent come back condensed
        for the formulation ``assembly`` runs the law with: Fedoo then uses
        the tangent as returned. False by default; adapters whose UMAT
        condenses (Simcoon, through ``condensation_serves``) override this.
        """
        return False

    def _get_ndi(self, assembly):
        dimension = assembly.space.get_dimension()
        if dimension not in _KEPT_COMPONENTS:
            return 3
        ndi = _NDI[dimension]
        if self._serves_reduced_state(ndi, assembly):
            return ndi
        if dimension in self.reduced_states and not self._Lt_from_F:
            return ndi
        raise NotImplementedError(
            f"{type(self).__name__} does not enforce the reduced stress state "
            f"{dimension!r} for this formulation: its stress would keep the "
            "out-of-state components. Use a law that condenses the state "
            "itself (most Simcoon laws), or, for a callback that returns the "
            f"reduced stress, declare reduced_states=({dimension!r},). Laws "
            "with a deformation-gradient tangent must condense the state "
            "themselves."
        )

    def _check_reduced_state_frame(self, assembly, dimension):
        """Refuse a material frame that does not preserve the reduced state.

        The law is run, and the state condensed, in the material frame. This
        is the reduced state of the element only when the frame maps the kept
        components onto themselves: any frame for an isotropic law, a
        rotation about the normal in plane stress, about the axis in uniaxial
        stress.
        """
        if self.is_isotropic or self.local_frame is None:
            return
        try:
            frames = np.asarray(self.get_local_frame(assembly), dtype=float)
        except AttributeError as error:
            raise NotImplementedError(
                f"A material frame is not supported for a {type(self).__name__} "
                f"law evaluated in {dimension!r} at section material points "
                "(beam fibers, shell thickness points)"
            ) from error
        axis = 2 if dimension == "2Dstress" else 0
        aligned = np.abs(frames.reshape(-1, 3, 3)[:, axis, axis])
        if np.any(aligned < 1 - 1e-10):
            raise NotImplementedError(
                f"The material frame of this {type(self).__name__} law is "
                f"tilted with respect to the {dimension!r} state (its axis "
                f"{axis + 1} must stay along the element axis {axis + 1}): the "
                "state would be condensed in the material frame instead of "
                "the element frame. Use a native elastic law, which condenses "
                "after the rotation, or a 3D model."
            )

    def _statev_array(self, assembly):
        """Return an assembly Statev array with the required exact shape."""
        shape = (self.n_statev, assembly.n_gauss_points)
        if "Statev" not in assembly.sv:
            assembly.sv["Statev"] = np.zeros(shape, order="F")
            return assembly.sv["Statev"]

        statev = np.asarray(assembly.sv["Statev"])
        if statev.shape != shape:
            raise ValueError(
                f"Statev has shape {statev.shape}, expected {shape} for "
                f"{type(self).__name__} on this assembly"
            )
        assembly.sv["Statev"] = np.asfortranarray(statev, dtype=float)
        return assembly.sv["Statev"]

    @staticmethod
    def _broadcast_initial_statev(values, n_components, n_points, label):
        """Broadcast labeled initial values to component-by-point layout."""
        values = np.asarray(values, dtype=float)
        shape = (n_components, n_points)

        if values.ndim == 0:
            return np.full(shape, values.item())
        if values.shape == shape:
            return values
        if values.shape == (n_components,) or values.shape == (n_components, 1):
            return np.broadcast_to(values.reshape(n_components, 1), shape)
        if n_components == 1 and values.shape == (n_points,):
            return values.reshape(1, n_points)

        raise ValueError(
            f"initial Statev field {label!r} has shape {values.shape}; expected "
            f"a scalar, ({n_components},), ({n_components}, 1), or {shape}"
        )

    def set_initial_statev(self, assembly, label, value):
        """Set a labeled initial state-variable field on an assembly.

        A scalar is broadcast over all selected components and Gauss points.
        For a multi-component label, a component vector is broadcast over the
        Gauss points. A complete field uses the Fedoo layout
        ``(n_components, n_gauss_points)``. For a scalar label, a vector of
        length ``n_gauss_points`` supplies one value per point.

        This method must be called before the associated problem initializes.
        Repeated calls preserve components initialized previously.
        Assembly.reset() deletes these values; reapply them before the next
        initialization. Use this method rather than assigning Statev directly
        so the components are preserved during material initialization.

        Parameters
        ----------
        assembly : Assembly
            Assembly that will own the initial state.
        label : str
            Entry in :attr:`statev_label`.
        value : scalar or array_like
            Uniform, component-wise, or Gauss-point initial values.

        Returns
        -------
        MechanicalUMAT
            This material, to allow chained configuration calls.
        """
        if {"DR", "Wm", "TangentMatrix"}.issubset(assembly.sv):
            raise RuntimeError(
                "set_initial_statev() must be called before assembly initialization"
            )
        if label not in self.statev_label:
            available = ", ".join(repr(name) for name in self.statev_label)
            raise KeyError(
                f"unknown state-variable label {label!r}; available labels: "
                f"{available or 'none'}"
            )

        component = self.statev_label[label]
        try:
            indices = np.arange(self.n_statev)[component]
        except (IndexError, TypeError) as error:
            raise ValueError(
                f"state-variable label {label!r} selects invalid component "
                f"{component!r} for n_statev={self.n_statev}"
            ) from error
        indices = np.atleast_1d(indices)
        if len(indices) == 0:
            raise ValueError(f"state-variable label {label!r} selects no components")

        statev = self._statev_array(assembly)
        # kept over the law's own initialisation (initialize)
        assembly._initial_statev_components = getattr(
            assembly, "_initial_statev_components", set()
        ) | {int(i) for i in indices}
        statev[indices, :] = self._broadcast_initial_statev(
            value,
            len(indices),
            assembly.n_gauss_points,
            label,
        )
        return self

    def initialize(self, assembly, pb):
        self._validate_kinematics(assembly)
        n_points = assembly.n_gauss_points
        had_statev = "Statev" in assembly.sv
        statev = self._statev_array(assembly)
        for label, component in self.statev_label.items():
            assembly.sv_component[label] = ("Statev", component)

        initialized_fields = {"DR", "Wm", "TangentMatrix"}
        if assembly._nlgeom:
            initialized_fields.add("F")
        if had_statev and all(field in assembly.sv for field in initialized_fields):
            self.is_initialized = True
            return

        DR = np.empty((3, 3, n_points), order="F")
        DR[...] = np.eye(3).reshape(3, 3, 1)
        assembly.sv["DR"] = DR

        if assembly._nlgeom:
            # The finite-strain weak form owns the deformation gradient and
            # initializes it over the complete assembly before constitutive
            # laws are initialized.  The UMAT only consumes that field.
            F = assembly.sv["F"]
        else:
            F = np.array([])

        assembly.sv["Wm"] = np.zeros((4, n_points), order="F")
        zeros_6 = np.zeros((6, n_points), order="F")
        ndi = self._get_ndi(assembly)
        if ndi < 3:
            self._check_reduced_state_frame(assembly, assembly.space.get_dimension())
        corate = _constitutive_corate(assembly)

        _, statev_init, _, tangent_local = self._call_umat(
            zeros_6,
            zeros_6,
            F,
            F,
            zeros_6,
            DR,
            self.props,
            statev,
            0,
            0,
            assembly.sv["Wm"],
            self.get_temp_gp(assembly, pb),
            ndi=ndi,
            tangent_mode=self._tangent_mode_for(assembly),
            start=True,
            corate=corate,
        )
        # Keep the law's initialized state, except user-defined components.
        statev_init = np.array(statev_init, dtype=float, order="F")
        user = sorted(getattr(assembly, "_initial_statev_components", ()))
        if user:
            statev_init[user] = statev[user]
        assembly.sv["Statev"] = statev_init
        assembly.sv["TangentMatrix"] = self.local2global_H(
            tangent_local, assembly, current=False
        )
        if ndi < 3:
            assembly.sv["TangentMatrix"] = self.get_tangent_matrix(assembly)
        elastic = assembly.sv["TangentMatrix"]
        weakform = getattr(assembly, "_finite_strain_tangent_weakform", None)
        if weakform is not None:
            # At F = I and zero stress, the box tangent is already in both
            # the reference and spatial measures. Otherwise the first Newton
            # assembly needs the spatial tangent, even without safe stiffness.
            if not np.all(F == np.eye(3)[:, :, None]):
                elastic = weakform._convert_constitutive_tangent(
                    assembly, elastic, spatial=False, stress=zeros_6
                )
                assembly.sv["TangentMatrix"] = weakform._convert_constitutive_tangent(
                    assembly, elastic, reference=True, stress=zeros_6
                )
            if self.use_elastic_lt:
                assembly.sv["_ReferenceElasticMatrix"] = elastic
        elif self.use_elastic_lt:
            assembly.sv["ElasticMatrix"] = elastic
        self.is_initialized = True

    def update(self, assembly, pb, *, _tangent_mode=None):
        # The committed strain and stress live in the configuration at the start of the
        # increment. The law integrates in the end configuration, so both are transported
        # here, at every iteration, with the rotation of the increment being solved. A
        # strain accumulated by increments (DStrain) is handed over as it is; a strain
        # recomputed from F is differenced against the transported start value.
        incremental_strain = "DStrain" in assembly.sv

        if assembly._nlgeom:
            F0 = self.global2local_tensor(assembly.sv_start["F"], assembly)
            F1 = self.global2local_tensor(assembly.sv["F"], assembly)
        else:
            F0 = F1 = np.array([])

        ndi = self._get_ndi(assembly)

        # A law that does not manage its material frame is run, under finite strain, in the
        # frame that follows the material: the start state in the committed frame, the
        # increment in the trial frame (committed frame convected by DR), and DR = I -- the
        # frame-relative increment -- so the law's tensorial state stays in that frame and is
        # not rotated a second time. Without a material frame (isotropic, no user frame) the
        # law keeps the lab basis and the real DR.
        trial_frame = None
        if assembly._nlgeom and not self.manages_material_frame:
            trial_frame = self.get_current_local_frame(assembly)
        if trial_frame is not None:
            start_frame = np.asarray(
                assembly.sv_start.get(
                    "_MaterialFrame", self._initial_material_frame(assembly)
                ),
                dtype=float,
            )
            # the frame follows the material: components in the committed frame are the
            # transported start state, components in the trial frame the end state
            strain_start = self._rotate_vector_in(
                assembly.sv_start["Strain"], start_frame, "strain", False
            )
            if incremental_strain:
                dstrain_local = self._rotate_vector_in(
                    assembly.sv["DStrain"], trial_frame, "strain", False
                )
            else:
                dstrain_local = (
                    self._rotate_vector_in(
                        assembly.sv["Strain"], trial_frame, "strain", False
                    )
                    - strain_start
                )
            stress_start = self._rotate_vector_in(
                assembly.sv_start["Stress"], start_frame, "stress", False
            )
            n_points = np.asarray(assembly.sv_start["Statev"]).shape[-1]
            DR_local = np.repeat(np.eye(3)[:, :, None], n_points, axis=2).copy(
                order="F"
            )
        else:
            strain_start = self.global2local_strain(
                assembly.sv_start["Strain"], assembly, current=False
            )
            stress_start = self.global2local_stress(
                assembly.sv_start["Stress"], assembly, current=False
            )
            DR_local = self.global2local_rotation_increment(assembly.sv["DR"], assembly)
            # under the total formulation nothing is transported: DR = I
            if (
                assembly._nlgeom
                and getattr(assembly, "_kinematic_form", "rate") != "total"
            ):
                rot = Rotation.from_matrix(np.asarray(DR_local).transpose(2, 0, 1))
                strain_start = rot.apply_strain(strain_start)
                stress_start = rot.apply_stress(stress_start)
            if incremental_strain:
                dstrain_local = self.global2local_strain(
                    assembly.sv["DStrain"], assembly, current=False
                )
            else:
                dstrain_local = (
                    self.global2local_strain(
                        assembly.sv["Strain"], assembly, current=False
                    )
                    - strain_start
                )

        if ndi < 3:
            # The callback may overwrite the stress-free components of its
            # writable increment. In plane stress, seed them with the last
            # solved rate scaled to the current time step.
            free = _FREE_COMPONENTS[assembly.space.get_dimension()]
            dstrain_local = np.array(dstrain_local, dtype=float, order="F")
            dstrain_local[free] = (
                self._out_of_plane_guess(assembly, pb.dtime, dstrain_local[free].shape)
                if ndi == 2
                else 0.0
            )

        corate = _constitutive_corate(assembly)
        options, tangent_converted = self._umat_options(
            assembly, in_material_frame=trial_frame is not None, ndi=ndi
        )
        stress_local, statev, wm, tangent_local = self._call_umat(
            strain_start,
            dstrain_local,
            F0,
            F1,
            stress_start,
            DR_local,
            self.props,
            assembly.sv_start["Statev"],
            pb.time,
            pb.dtime,
            assembly.sv_start["Wm"],
            self.get_temp_gp(assembly, pb),
            ndi=ndi,
            tangent_mode=(
                self._tangent_mode_for(assembly)
                if _tangent_mode is None
                else _tangent_mode
            ),
            start=False,
            corate=corate,
            **options,
        )
        assembly._tangent_converted = tangent_converted
        assembly.sv["Statev"] = statev
        assembly.sv["Wm"] = wm
        in_trial = trial_frame is not None
        assembly.sv["TangentMatrix"] = self.local2global_H(
            tangent_local, assembly, current=in_trial
        )
        if ndi < 3:
            assembly.sv["TangentMatrix"] = self.get_tangent_matrix(assembly)
            if ndi == 2 and pb.dtime > 0.0:
                assembly.sv["_OutOfPlaneDStrainRate"] = dstrain_local[free] / pb.dtime
            self._carry_condensed_strain(
                assembly,
                dstrain_local if incremental_strain else strain_start + dstrain_local,
                trial_frame,
                "DStrain" if incremental_strain else "Strain",
                free,
            )
        assembly.sv["Stress"] = StressTensorList(
            self._rotate_vector_in(stress_local, trial_frame, "stress", True)
            if in_trial
            else self.local2global_stress(stress_local, assembly, current=False)
        )

    @staticmethod
    def _out_of_plane_guess(assembly, dtime, shape):
        """Starting guess of the plane-stress out-of-plane strain increment.

        The rate of the increment (33, 13, 23, law frame) the material points
        solved last, times the time step: that of the previous global
        iteration, or at the first iteration of an increment that of the
        previous increment. Zero without one. The rate is one array per Gauss
        point, so a ``Heterogeneous`` law maps it to its sub-assemblies. The
        callback solves these components from any start; a start near the root
        saves law evaluations (about one in four on a monotonic elastoplastic
        path).
        """
        if not (dtime > 0.0) or "_OutOfPlaneDStrainRate" not in assembly.sv:
            return 0.0
        rate = np.asarray(assembly.sv["_OutOfPlaneDStrainRate"])
        return rate * dtime if rate.shape == shape else 0.0

    def _carry_condensed_strain(self, assembly, strain_local, trial_frame, key, free):
        """Store the strain solved by a material point in a reduced stress state.

        The kept components of ``assembly.sv[key]`` come from the kinematics
        and are left untouched; the stress-free ones (``free``) are taken
        from the strain the law converged to, so that they are committed with
        the increment and handed back as the start state.
        """
        if trial_frame is not None:
            solved = self._rotate_vector_in(strain_local, trial_frame, "strain", True)
        else:
            solved = self.local2global_strain(strain_local, assembly, current=False)
        strain = np.array(
            self._as_mechanical_array(assembly.sv[key]), dtype=float, order="F"
        )
        if strain.ndim != 2:  # strain not initialized yet (scalar 0)
            strain = np.zeros(np.shape(solved), order="F")
        strain[free] = np.asarray(solved)[free]
        assembly.sv[key] = StrainTensorList(strain)

    def set_start(self, assembly, pb):
        if self.use_elastic_lt and not self._uses_on_demand_elastic_tangent(
            assembly, pb
        ):
            assembly.sv["TangentMatrix"] = self.get_elastic_tangent(assembly, pb)

    def _uses_on_demand_elastic_tangent(self, assembly, pb):
        return (
            self.use_elastic_lt
            and getattr(pb, "_assemble_elastic_tangent_on_demand", False)
            and getattr(assembly, "_finite_strain_tangent_weakform", None) is not None
            and "_ReferenceElasticMatrix" in assembly.sv
        )

    def get_elastic_tangent(self, assembly, pb):
        """Return the safe elastic tangent in the weak form's stress measure.

        The default uses the frozen reference elastic moduli.
        A state-dependent law can override this method to evaluate its elastic
        tangent at the committed state without changing the state variables.
        """
        state = assembly.sv
        if "_ReferenceElasticMatrix" not in state:
            return state["ElasticMatrix"]

        elastic = state["_ReferenceElasticMatrix"]
        weakform = getattr(assembly, "_finite_strain_tangent_weakform", None)
        if weakform is None:
            return state["ElasticMatrix"] if "ElasticMatrix" in state else elastic
        return weakform._convert_constitutive_tangent(assembly, elastic, reference=True)

    def _evaluate_elastic_tangent(self, assembly, pb, tangent_mode):
        """Evaluate the UMAT at zero increment on a private committed state."""
        trial = copy(assembly)
        trial.sv_start = dict(assembly.sv)
        for field in ("F", "Strain", "Stress", "Statev", "Wm", "Temp"):
            if field in trial.sv_start:
                trial.sv_start[field] = deepcopy(trial.sv_start[field])
        trial.sv = dict(trial.sv_start)
        trial.sv["DR"] = np.repeat(
            np.eye(3)[:, :, None], assembly.n_gauss_points, axis=2
        )
        if "DStrain" in trial.sv:
            trial.sv["DStrain"] = StrainTensorList(
                np.zeros((6, assembly.n_gauss_points))
            )
        probe = copy(pb)
        probe.dtime = 0.0
        self.update(trial, probe, _tangent_mode=tangent_mode)
        tangent = trial.sv["TangentMatrix"]
        if trial._tangent_converted:
            return tangent
        weakform = assembly._finite_strain_tangent_weakform
        return weakform._convert_constitutive_tangent(assembly, tangent)

    def _tangent_mode_for(self, assembly):
        """Tangent selector handed to the UMAT callback for ``assembly``.

        The base class forwards ``tangent_mode`` unchanged. A subclass that
        supports an automatic tangent resolves it here from the state the
        solver sets on the assembly (see ``StressEquilibrium``).
        """
        return self.tangent_mode

    def get_temp_gp(self, assembly, pb):
        """Return the current temperature field at Gauss points, if any."""
        if "Temp" in assembly.sv:
            temperature = assembly.sv["Temp"]
        elif "Temp" in assembly.space.list_variables():
            temperature = assembly.convert_data(
                pb.get_dof_solution("Temp"), "Node", "GaussPoint"
            )
        else:
            return None
        if np.isscalar(temperature) and temperature == 0:
            return None
        return temperature

    def get_tangent_matrix(self, assembly, dimension=None):
        state = assembly.space.get_dimension()
        if dimension is None:
            dimension = state
        H = assembly.sv["TangentMatrix"]
        if dimension == state and self._serves_reduced_state(
            _NDI.get(dimension, 3), assembly
        ):
            # The UMAT ran in this reduced state and condensed its tangent
            # itself: it is used as returned, never condensed a second time.
            return H
        return self.condense_tangent(H, dimension)
