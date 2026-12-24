"""Adapt external displacement solvers to Fedoo's checked static increments."""

from collections import UserDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib

import numpy as np

from .base import AssemblyBase


@dataclass(frozen=True)
class FieldLoader:
    """Load a committed output on first access. Use cache=False for borrowed views."""

    load: Callable
    cache: bool = True


class _Fields(UserDict):
    def __getitem__(self, key):
        field = self.data[key]
        if not isinstance(field, FieldLoader):
            return field
        value = field.load()
        if field.cache:
            self.data[key] = value
        return value

    def copy(self):
        return type(self)(self.data.copy())


class UnsupportedModelError(ValueError):
    """The solver can decline this model before creating any trial state."""


def has_mpc(problem):
    """Include multipoint constraints defined before application of the loads."""
    return any(
        getattr(bc, "bc_type", None) == "MPC" or type(bc).__name__ == "MPC"
        for bc in problem.bc.list_all()
    )


def stress_equilibrium(problem, *, global_frame=True):
    """Return a single stress law and its effective geometric formulation.

    External displacement solvers using global gradients need an unmodified
    stress weak form. The provider still selects its own elements and laws.
    """
    from fedoo.weakform import StressEquilibrium

    assembly = problem.assembly
    if (
        hasattr(assembly, "list_assembly")
        or type(assembly.weakform) is not StressEquilibrium
        or assembly.mesh_change
        or assembly.mat_lumping
        or assembly.weakform.incompressibility is not None
    ):
        raise UnsupportedModelError(
            "Requires a single standard StressEquilibrium assembly"
        )
    law = assembly.weakform.constitutivelaw
    if (
        global_frame
        and hasattr(law, "get_local_frame")
        and law.get_local_frame(assembly) is not None
    ):
        raise UnsupportedModelError(
            "Rotated material frames require local-frame support"
        )
    geometry = getattr(assembly.weakform, "nlgeom", None)
    if geometry is None:
        geometry = getattr(problem, "nlgeom", None)
    return law, geometry if geometry is not None else getattr(
        assembly, "_nlgeom", False
    )


def require_quadrature(assembly, count=None):
    """Require a specific point count or the element default when omitted."""
    from fedoo.lib_elements import get_default_n_gp

    element = assembly.mesh.elm_type
    if count is None:
        count = get_default_n_gp(element)
    if assembly.n_elm_gp != count:
        raise UnsupportedModelError(
            f"Requires {count} Gauss points per {element} element, got {assembly.n_elm_gp}"
        )


def check_simcoon_material(
    law,
    *,
    allowed_integrators=(None, "default", "cutting_plane"),
    allowed_ncp=("fischer_burmeister",),
    allowed_tangent_modes=(2, "auto"),
    allow_custom_umat=False,
    allow_subclasses=False,
):
    """Validate Simcoon integration options before substituting a device kernel."""
    from fedoo.constitutivelaw.simcoon_umat import Simcoon

    valid_type = isinstance(law, Simcoon) if allow_subclasses else type(law) is Simcoon
    if not valid_type:
        raise UnsupportedModelError("Requires a standard Simcoon constitutive law")
    if not allow_custom_umat and law.umat is not None:
        import simcoon

        if law.umat is not simcoon.umat:
            raise UnsupportedModelError(
                f"Custom UMAT evaluator for {law.umat_name!r} cannot be replaced silently"
            )
    if law.integrator not in allowed_integrators:
        raise UnsupportedModelError(
            f"Unsupported Simcoon integrator {law.integrator!r} for {law.umat_name!r}"
        )
    if law.ncp not in allowed_ncp:
        raise UnsupportedModelError(
            f"Unsupported Simcoon complementarity method {law.ncp!r} for {law.umat_name!r}"
        )
    if law.tangent_mode not in allowed_tangent_modes:
        raise UnsupportedModelError(
            f"Unsupported Simcoon tangent_mode {law.tangent_mode!r} for {law.umat_name!r}"
        )
    return law


def force_reference(problem):
    """Follow the current force reference, including resets between load cases."""

    def reference(norm):
        value = problem.nr_parameters["err0"]
        return float(value) if value is not None else (norm or 1.0)

    return reference


def check_displacement_problem(problem):
    """Check assumptions shared by solvers starting from an undeformed body."""
    try:
        problem.check_increment_solver()
    except ValueError as exc:
        raise UnsupportedModelError(str(exc)) from exc
    assembly = problem.assembly
    if hasattr(assembly, "list_assembly"):
        raise UnsupportedModelError("Requires a single displacement assembly")
    if problem.nr_parameters["norm_type"] != 2:
        raise UnsupportedModelError("The external force check needs the Euclidean norm")
    if (
        problem._initialized
        or np.any(problem.get_dof_solution())
        or getattr(assembly, "_initial_statev_components", None)
        or assembly.sv
    ):
        raise UnsupportedModelError("Requires a fresh problem with zero initial state")
    if problem.n_dof != assembly.space.ndim * assembly.mesh.n_nodes or has_mpc(problem):
        raise UnsupportedModelError(
            "Requires displacement DOFs without multipoint constraints"
        )
    expected = ("DispX", "DispY", "DispZ")[: assembly.space.ndim]
    if tuple(assembly.space.list_variables()) != expected or any(
        assembly.space.variable_rank(name) != index
        for index, name in enumerate(expected)
    ):
        raise UnsupportedModelError(
            f"Requires displacement variables {expected} in standard DOF order"
        )
    if getattr(assembly, "elm_type", assembly.mesh.elm_type) != assembly.mesh.elm_type:
        raise UnsupportedModelError(
            "Requires assembly element interpolation to match the mesh element type"
        )


def displacement_data(problem, *, skip_unchanged=False):
    """Return fixed DOFs, applied forces and the total displacement predictor.

    Called after boundary conditions have been applied. The first two arrays
    are borrowed. A solver retaining its own displacement may request None
    instead of a copy when the prescribed increment is zero.
    """
    if problem._MFext is not None:
        raise ValueError("Displacement data does not support MPCs")
    fixed = problem._dof_slave
    load = np.asarray(problem.get_B(), dtype=float)
    if load.ndim == 0:
        load = np.full(problem.n_dof, load)
    if skip_unchanged and (not len(fixed) or not np.any(problem._Xbc[fixed])):
        return fixed, load, None
    target = np.empty(problem.n_dof)
    target[:] = problem.get_dof_solution()
    if len(fixed):
        target[fixed] += problem._Xbc[fixed]
    return fixed, load, target


def _checked_vector(values, size, label, kinds="fiu"):
    """Validate before discarding masks or casting to Fedoo's force precision."""
    if isinstance(values, np.ma.MaskedArray):
        raise ValueError(f"Invalid {label}: masked arrays are not allowed")
    vector = np.asarray(values)
    if vector.shape != (size,) or vector.dtype.kind not in kinds:
        raise ValueError(f"Invalid {label}")
    vector = vector.astype(float, copy=False)
    if not np.isfinite(vector).all():
        raise ValueError(f"Invalid {label}")
    return vector


def _initial_field(value):
    if isinstance(value, FieldLoader):
        return "loader", id(value)
    array = np.asarray(value)
    if array.dtype.hasobject:
        return array.shape, array.dtype, id(value)
    data = np.ascontiguousarray(array).ravel()
    return array.shape, array.dtype, hashlib.blake2b(data, digest_size=16).digest()


class IncrementAssembly(AssemblyBase):
    """Provide trial forces and committed fields to a static displacement problem.

    Subclasses implement solve_trial, internal_force and accept. The solver owns
    trial storage. Fedoo checks the displacement and residual before calling
    accept. Return a mapping of arrays or FieldLoader objects from accept.
    Lazy fields must read committed data even during a rejected trial.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.commit is not IncrementAssembly.commit:
            raise TypeError(
                "IncrementAssembly subclasses must override accept(), not commit()"
            )

    def _capture_initial_state(self):
        fields = self.source.sv
        if isinstance(fields, _Fields):
            fields = fields.data  # Never materialize lazy output to check its identity.
        return (
            frozenset(getattr(self.source, "_initial_statev_components", ()) or ()),
            {k: _initial_field(v) for k, v in fields.items()},
            _initial_field(self.problem.get_dof_solution()),
        )

    def __init__(self, problem):
        self.problem = problem
        self.source = (
            problem.assembly.source
            if isinstance(problem.assembly, IncrementAssembly)
            else problem.assembly
        )
        super().__init__(space=self.source.space)
        self.mesh = self.source.mesh
        self.committed = np.zeros(problem.n_dof)
        self._clear_trial()
        self._revision = problem._increment_revision
        self._expected_iter = problem.n_iter
        self._used = False
        self._initial_state = self._capture_initial_state()

    def __getattr__(self, name):
        return getattr(self.source, name)

    def initialize(self, pb):
        a = self.source
        if self._capture_initial_state() != self._initial_state:
            raise RuntimeError(
                "Initial material or displacement state changed after "
                "IncrementAssembly installation; reset the problem first"
            )
        a.weakform.initialize(a, pb)
        a.sv.pop("DispGradient", None)
        for label, component in getattr(
            a.weakform.constitutivelaw, "statev_label", {}
        ).items():
            a.sv_component[label] = ("Statev", component)
        a.sv = _Fields(a.sv)
        a.sv_start = a.sv.copy()

    def assemble_global_mat(self, compute="all"):
        raise RuntimeError("The external solver has no assembled host stiffness")

    def __call__(self, pb, limit, tolerance):
        if pb is not self.problem or pb.assembly is not self:
            raise ValueError("Wrong problem or inactive assembly")
        self.to_start(pb)
        displacement, count = self.solve_trial(pb, limit, tolerance)
        if displacement is None:
            return None, count
        trial = _checked_vector(displacement, pb.n_dof, "external displacement")
        # A wrapper may modify its result. Keep an independent comparison copy.
        self._trial_displacement = trial.copy()
        self.pending = True
        return trial.copy(), count

    def solve_trial(self, pb, limit, tolerance):
        """Return total displacement (None on nonconvergence) and iteration count."""
        raise NotImplementedError

    def internal_force(self):
        """Return the trial internal force in Fedoo DOF order."""
        raise NotImplementedError

    def update(self, pb, compute="all"):
        if not self.pending or compute != "vector":
            raise RuntimeError("The external solver supports vector updates only")
        self.global_vector = -_checked_vector(
            self.internal_force(), pb.n_dof, "trial internal forces", "fi"
        )

    def accept(self, pb):
        """Commit the provider's trial and return its output fields.

        Prepare the returned mapping before irreversibly promoting device state
        so that commit() can restore host field mappings if publication fails.
        """
        raise NotImplementedError

    def commit(self, pb):
        forces = self.global_vector
        if not self.pending or forces is None or forces is self.committed:
            raise RuntimeError("No checked trial to commit")
        sv_backup = self.source.sv.copy()
        sv_start_backup = self.source.sv_start.copy()
        try:
            fields = self.accept(pb)
            if not isinstance(fields, Mapping):
                raise TypeError("accept() must return a mapping of committed fields")
            materialized = dict(fields)
            self.source.sv.update(materialized)
            self.source.sv_start.update(materialized)
        except Exception:
            self.source.sv = sv_backup
            self.source.sv_start = sv_start_backup
            raise
        self.committed = forces
        self._used = True
        self._clear_trial()

    def _clear_trial(self):
        self.global_vector = self.committed
        self.pending = False
        self._trial_displacement = None

    def to_start(self, pb):
        self._clear_trial()

    def rollback(self, pb):
        """Override to release trial buffers, then call the base method."""
        self.to_start(pb)

    def reset(self):
        self.committed = np.zeros(self.problem.n_dof)
        self._clear_trial()
        self.source.reset()
        self.problem.change_assembly(self.source, update=False)
