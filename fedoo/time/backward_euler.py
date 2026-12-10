import copy
import warnings

import numpy as np

from fedoo.core.assembly import Assembly
from fedoo.core.assembly_sum import AssemblySum
from fedoo.core.time_evolution import FIRST_ORDER
from fedoo.core.weakform import WeakFormBase, WeakFormSum
from fedoo.time.base import TimeIntegratorBase
from fedoo.time.common import storage_integration


class BackwardEuler(TimeIntegratorBase):
    """Backward-Euler integrator for first-order storage weakforms."""

    evolution = FIRST_ORDER

    def _split_storage(self, leaf, compiled):
        shared_rule = (leaf.elm_type, leaf.n_elm_gp)
        shared_terms = []
        separate_terms = {}
        for term in compiled.iter_leaf():
            if not isinstance(term, BackwardEulerStorageTerm):
                shared_terms.append(term)
                continue
            rule = storage_integration(leaf, term.storage)
            if rule is None:
                raise NotImplementedError(
                    "Storage terms with different quadratures must be provided "
                    "by separate first-order weak forms."
                )
            if rule == shared_rule:
                shared_terms.append(term)
            else:
                separate_terms.setdefault(rule, []).append(term)

        if not separate_terms:
            return None

        assemblies = [
            Assembly.create(
                terms[0] if len(terms) == 1 else WeakFormSum(terms),
                leaf.mesh,
                elm_type,
                n_elm_gp=n_elm_gp,
            )
            for (elm_type, n_elm_gp), terms in separate_terms.items()
        ]
        leaf.weakform = (
            shared_terms[0] if len(shared_terms) == 1 else WeakFormSum(shared_terms)
        )
        return assemblies[0] if len(assemblies) == 1 else AssemblySum(assemblies)

    def _integrate_leaf(self, weakform):
        """Return a backward-Euler weakform sum when storage is declared."""
        if weakform.get_dissipation() is not None:
            raise NotImplementedError(
                "BackwardEuler does not integrate dissipative terms yet. "
                "Remove set_dissipation() from this first-order weakform, or "
                "fold the dissipation into the storage term."
            )

        storage = weakform.get_storage()
        if storage is None:
            # A first-order weakform without a storage term has no transient
            # contribution: keep it as a plain static term.
            return weakform
        if not isinstance(storage, WeakFormBase):
            raise TypeError(
                "BackwardEuler storage must be a weakform. Use set_storage() "
                "with a first-order storage weakform."
            )

        # Work on a copy so the user's registered weakform stays static, and
        # flag the terms themselves: WeakFormSum flattens nested sums, so a
        # flag on the returned sum alone would be lost inside an outer sum
        # and a later compile pass would add a second storage term.
        static = copy.copy(weakform)
        static._fedoo_time_integrated = True
        storage_term = BackwardEulerStorageTerm(storage)
        storage_term._fedoo_time_integrated = True
        return WeakFormSum([static, storage_term])


class BackwardEulerStorageTerm(WeakFormBase):
    """Backward-Euler discretization of a pure first-order storage weakform."""

    def __init__(self, storage, name=""):
        super().__init__(name, storage.space)
        self.storage = storage
        self.assembly_options = storage.assembly_options
        self._start_key = f"_BE_StorageStart_{id(self)}"
        self._nodal_start_key = f"_BE_NodalStorageStart_{id(self)}"

    def _is_lumped(self, assembly):
        """A lumped storage acts on nodal values: matrix and residual alike."""
        elm_type = None if assembly.mesh is None else assembly.mesh.elm_type
        return bool(
            self.assembly_options.get("mat_lumping", elm_type, False)
        ) and hasattr(self.storage, "get_nodal_storage_value")

    def _commit_start(self, assembly, pb):
        assembly.sv[self._start_key] = self._current_storage_value(assembly, pb)
        if self._is_lumped(assembly):
            value = self.storage.get_nodal_storage_value(assembly, pb)
            assembly.sv[self._nodal_start_key] = (
                value if np.isscalar(value) else np.array(value, copy=True)
            )

    def _check_lumping(self, assembly, pb):
        """Fall back to a consistent storage where row sums are not positive."""
        if not self._is_lumped(assembly):
            return
        storage_wf = self.storage.get_weak_equation(assembly, pb)
        n_nodes = assembly.mesh.n_nodes
        ranks = {op_vir.u for op_vir in storage_wf.op_vir}
        weights = assembly.lumped_operator_apply(
            storage_wf, np.ones(self.space.nvar * n_nodes)
        )
        weights = np.concatenate(
            [weights[rank * n_nodes : (rank + 1) * n_nodes] for rank in ranks]
        )
        if weights.min() > 1e-12 * np.abs(weights).max():
            return
        elm_type = assembly.mesh.elm_type
        warnings.warn(
            f"Row-sum lumping gives nonpositive nodal weights with '{elm_type}' "
            "elements: the storage term uses a consistent matrix instead.",
            UserWarning,
            stacklevel=2,
        )
        self.assembly_options["mat_lumping", elm_type] = False
        assembly.mat_lumping = False

    def initialize(self, assembly, pb):
        self.storage.initialize(assembly, pb)
        self._check_lumping(assembly, pb)
        self._commit_start(assembly, pb)

    def update(self, assembly, pb):
        self.storage.update(assembly, pb)

    def update_2(self, assembly, pb):
        self.storage.update_2(assembly, pb)

    def set_start(self, assembly, pb):
        self.storage.set_start(assembly, pb)
        self._commit_start(assembly, pb)

    def to_start(self, assembly, pb):
        self.storage.to_start(assembly, pb)

    def get_weak_equation(self, assembly, pb):
        dt = pb.dtime
        if dt == 0:
            return 0

        storage_wf = self.storage.get_weak_equation(assembly, pb)
        current_value = self._current_storage_value(assembly, pb)
        start_value = assembly.sv.get(self._start_key, 0)

        diff_op = (1.0 / dt) * storage_wf
        if self._is_lumped(assembly):
            return diff_op  # the residual is the nodal vector below
        delta_value = current_value - start_value
        if np.any(delta_value):
            if hasattr(self.storage, "get_weak_equation_for_value"):
                diff_op += (1.0 / dt) * self.storage.get_weak_equation_for_value(
                    assembly, pb, delta_value
                )
            else:
                diff_op += (1.0 / dt) * assembly.operator_apply(
                    storage_wf, np.asarray(delta_value).ravel()
                )
        return diff_op

    def get_nodal_vector(self, assembly, pb):
        """Lumped storage residual ``M_L (v - v_start) / dt`` on nodal values."""
        dt = pb.dtime
        if dt == 0 or not self._is_lumped(assembly):
            return 0
        delta_value = self.storage.get_nodal_storage_value(
            assembly, pb
        ) - assembly.sv.get(self._nodal_start_key, 0)
        if not np.any(delta_value):
            return 0
        storage_wf = self.storage.get_weak_equation(assembly, pb)
        return (1.0 / dt) * assembly.lumped_operator_apply(storage_wf, delta_value)

    def _current_storage_value(self, assembly, pb):
        if not hasattr(self.storage, "get_storage_value"):
            raise NotImplementedError(
                "BackwardEulerStorageTerm needs the storage weakform to expose "
                "its current value through a get_storage_value(assembly, pb) "
                "method (see fedoo.weakform.HeatCapacity for an example)."
            )
        value = self.storage.get_storage_value(assembly, pb)
        return np.array(value, copy=True) if not np.isscalar(value) else value
