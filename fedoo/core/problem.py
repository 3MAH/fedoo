# base class
from operator import index
import warnings

import numpy as np
import scipy.sparse as sparse

from fedoo.core.base import ProblemBase, AssemblyBase
from fedoo.core._sparsematrix import _csr_matvec
from fedoo.core.output import _ProblemOutput, _get_results


_MIB = 1024**2
_DEFAULT_REDUCTION_CACHE_MIB = 128


def _same_sparse(a, b):
    """Cheap equality of two CSC matrices, short-circuiting on the metadata."""
    return (
        a.shape == b.shape
        and a.nnz == b.nnz
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and np.array_equal(a.data, b.data)
    )


def _over_reduction_cache_budget(estimate, budget, mode):
    if estimate <= budget:
        return False
    action = (
        "Using the sparse constraint reduction."
        if mode == "auto"
        else "Building the cache because mode='on'. Use mode='off' to save memory."
    )
    warnings.warn(
        f"Estimated constraint reduction cache build memory ({estimate / _MIB:.1f} MiB) "
        f"exceeds the configured budget ({budget / _MIB:g} MiB). {action}",
        stacklevel=4,
    )
    return mode == "auto"


def _reduction_operator(A, mat_cb, *, budget=None, mode="auto"):
    """Operator of the reduction R = MatCB.T A MatCB on the values of A.

    For any matrix with the sparsity pattern of the CSR matrix ``A``,
    ``R = csr_matrix((op @ A.data, indices, indptr))``. R has the structural
    pattern of the product: no entry is dropped when values cancel.
    Each stored entry (k, l) of A contributes C[k, i] * C[l, j] to R[i, j],
    for the nonzeros C[k, i] and C[l, j] of rows k and l of C = MatCB.
    In automatic mode, return None if the estimated build exceeds the budget.
    """
    m = mat_cb.shape[1]
    # Allow for input-sized work arrays and the CSR copy of the constraints.
    estimate = 40 * A.nnz + 32 * (A.shape[0] + m + 1 + mat_cb.nnz)
    if budget is not None and mode == "auto":
        if _over_reduction_cache_budget(estimate, budget, mode):
            return None

    cb = mat_cb.tocsr()
    k = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    l = A.indices
    row_nnz = np.diff(cb.indptr.astype(np.int64, copy=False))
    nk, nl = row_nnz[k], row_nnz[l]
    n_pairs = nk * nl
    n_contributions = int(n_pairs.sum())
    # Allow for expanded COO indices and values, sorting and CSR conversion.
    estimate += (128 + 2 * max(0, cb.dtype.itemsize - 8)) * n_contributions
    if budget is not None and _over_reduction_cache_budget(estimate, budget, mode):
        return None

    entry = np.repeat(np.arange(A.nnz), n_pairs)  # entry of A of each pair
    t = np.arange(n_contributions) - np.repeat(np.cumsum(n_pairs) - n_pairs, n_pairs)
    pos_i = cb.indptr[k[entry]] + t // nl[entry]
    pos_j = cb.indptr[l[entry]] + t % nl[entry]
    keys = cb.indices[pos_i].astype(np.int64) * m + cb.indices[pos_j]
    keys, red_entry = np.unique(keys, return_inverse=True)
    op = sparse.csr_matrix(
        (cb.data[pos_i] * cb.data[pos_j], (red_entry, entry)),
        shape=(len(keys), A.nnz),
    )
    indptr = np.concatenate(([0], np.cumsum(np.bincount(keys // m, minlength=m))))
    idx_dtype = np.int32 if len(keys) < 2**31 else np.int64
    return op, (keys % m).astype(idx_dtype), indptr.astype(idx_dtype)


class Problem(ProblemBase):
    """Base class to define a problem that generate a linear system and to solve
    the linear system with some defined boundary conditions.

    The linear problem is written under the form:
    A*X = B+D
    where:
     * A is a square matrix build with the associated assembly object calling
         assembly.get_global_matrix()
     * X is the column vector containing the degrees of freedom (solution after solving)
     * B is a column vector used to set Neumann boundary conditions
     * D is a column vector build with the associated assembly object calling
         assembly.get_global_vector()

    Parameters
    ----------
    A: scipy sparse matrix
        Matrix that define the discretized linear system to solve.
    B: np.ndarray or 0
        if 0, B is initialized to a zeros array with de adequat shape.
    D: np.ndarray or 0
        if 0, D is ignored.
    mesh: fedoo Mesh
        mesh associated to the problem.
    name: str (default = "MainProblem")
        name of the problem.
    space: ModelingSpace(Optional)
        ModelingSpace on which the problem is defined.
    name: str
        name of the problem.
    """

    def __init__(self, A=None, B=0, D=0, mesh=None, name="MainProblem", space=None):
        # the problem is AX = B + D

        ProblemBase.__init__(self, name, space)
        self.mesh = mesh

        self.__A = A

        if np.isscalar(B) and B == 0:
            self.__B = self._new_vect_dof()
        else:
            self.__B = B

        self.__D = D

        self.__X = 0  # np.ndarray( self.n_dof ) #empty array
        self._Xbc = 0

        self._dof_slave = np.array([])  # dof from dirichlet bc or mpc
        self._dof_free = np.array([])
        self._MFext = None
        self._reduction_cache_mode = "auto"
        self._reduction_cache_budget = _DEFAULT_REDUCTION_CACHE_MIB * _MIB

        # prepering output demand to export results
        self._problem_output = _ProblemOutput()

        # Option to allow mpc of dof involved in other mpc. False by default
        # Set it to True may avoid unusefull computation time. Keep it to True
        # by default for safety.
        self.enable_mpc_coupling = True

    def _new_vect_dof(
        self,
    ):  # initialize a vector (force vector for instance) whose size is n_dof
        return np.zeros(self.n_dof)

    def _set_vect_component(
        self, vector, name, value
    ):  # initialize a vector (force vector for instance) being giving the stiffness matrix
        if not isinstance(name, str):
            raise TypeError("name must be a string")

        if name.lower() == "all":
            target = vector
        else:
            n = self.mesh.n_nodes
            if name in self.space.list_vectors():
                ranks = self.space.get_rank_vector(name)
                start = ranks[0] * n
                target = vector[start : (ranks[0] + len(ranks)) * n].reshape(
                    len(ranks), n
                )
            elif name in self.space.list_variables():
                rank = self.space.variable_rank(name)
                target = vector[rank * n : (rank + 1) * n]
            elif name in self._global_dof:
                rank = self._global_dof._variable[name]
                start, stop = (
                    self.n_node_dof + self._global_dof._indptr[[rank, rank + 1]]
                )
                target = vector[start:stop]
            elif name in self._global_dof._vector:
                variables = self._global_dof._vector[name]
                rank = self._global_dof._variable[variables[0]]
                start, stop = (
                    self.n_node_dof
                    + self._global_dof._indptr[[rank, rank + len(variables)]]
                )
                target = vector[start:stop].reshape(len(variables), -1)
            else:
                raise ValueError(f"Variable '{name}' doesn't exist.")

        values = np.asarray(value)
        if target.ndim == 2 and values.ndim == 1 and values.size == target.size:
            values = values.reshape(target.shape)
        try:
            target[...] = values
        except ValueError as error:
            raise ValueError(
                f"cannot assign values with shape {values.shape} to DOF field "
                f"'{name}' with shape {target.shape}"
            ) from error

    def _get_vect_component(
        self, vector, name
    ):  # Get component of a vector (force vector for instance) being given the name of a component (vector or single component)
        assert isinstance(name, str), "name should be a str"

        if name.lower() == "all" or np.isscalar(vector):
            return vector

        n = self.mesh.n_nodes

        if name in self.space.list_vectors():
            vec = self.space.get_rank_vector(name)
            # vector component are assumed defined as an increment sequence (i, i+1, i+2)
            i = vec[0]  # rank of the 1rst variable of the vector
            dim = len(vec)
            # return vector.reshape(-1, n)[i : i + dim]
            return vector[i * n : (i + dim) * n].reshape(-1, n)
        elif name in self.space.list_variables():
            i = self.space.variable_rank(name)
            return vector[i * n : (i + 1) * n]
        elif name in self._global_dof:
            global_var_rank = self._global_dof._variable[name]
            start, stop = (
                self.n_node_dof
                + self._global_dof._indptr[[global_var_rank, global_var_rank + 1]]
            )
            return vector[start:stop]
        elif name in self._global_dof._vector:
            global_vector_list = self._global_dof._vector[name]
            n_comp = len(global_vector_list)
            global_var_rank = self._global_dof._variable[global_vector_list[0]]
            start, stop = (
                self.n_node_dof
                + self._global_dof._indptr[[global_var_rank, global_var_rank + n_comp]]
            )
            return vector[start:stop].reshape(n_comp, -1)
        else:
            raise ValueError(f"Variable '{name}' doesn't exist.")

    def add_output(
        self,
        filename,
        assembly,
        output_list=None,
        output_type=None,
        file_format="fdh5",
        compressed=None,
        position=None,
        element_set=None,
        save_mesh=True,
        include_static_obstacles=False,
        write_mode="overwrite",
        ignore_missing=False,
        private=False,
        *,
        fdh5_options=None,
    ):
        """Register an output for automatic saving managed by solve methods.

        optionnaly, the add_output can be used without specifying the assembly with the
        arguments:

        >>> problem.add_output(filename, output_list, **kargs)

        In this case, the Assembly defined in problem.assembly will be used.

        Parameters
        ----------
        filename: str
            name of the file used to save data to disk.

        assembly : Assembly, optional
            Assembly object used to extract the results.

        output_list : list[str]
            list of result labels.

        output_type : 'Node', 'Element' or 'GaussPoint', optional
            Type of results. If None, the type of output is not converted.
            Scalar results are not concerned by this parameter.

        file_format : "fdh5", "fdz", "vtk", "msh", "npz", "csv", "xlsx"
            file format used to save the results. The default file format
            and recommanding one is "fdh5".

        compressed : bool or None, default=None
            For FDH5, None uses configured defaults; False disables compression;
            True uses the configured codec, falling back to gzip level 4 when
            it is None. For other formats, enables supported compression.
        fdh5_options : dict, optional
            Per-output overrides of :func:`fedoo.get_fdh5_options`: compression,
            compression_level, float_dtype, coordinate_dtype, integer_min_bits,
            and local_frame. Default result fields use float32; coordinates,
            scalar outputs and metadata preserve precision. Set float_dtype=None
            to preserve field precision. Cannot specify compression entries
            together with compressed. Conversions affect saved arrays only.
        position : None, scalar, coordinate pair or array, optional
            For beams, normalized (y, z) coordinates, either one pair or an
            array with shape (n_section_points, 2). None extracts all configured
            output_points; scalar beam positions are rejected. Shell positions
            are scalars or a vector in [-1, 1] (bottom to top); None saves all
            configured thickness output points.

        element_set : str or list[int], optional
            set of element indices or name of an element set associated to the mesh.
            If specified, only the results restriced to the set of elements
            are extracted.

        save_mesh : bool, default = True
            If True the mesh is saved.

        include_static_obstacles : bool, default = False
            If True, static meshes registered by
            :meth:`fedoo.constraint.RigidBody.set_static_obstacle` are added
            to the output mesh. The same obstacle mesh shared by several
            rigid bodies is included only once. This option requires the
            ``fdh5`` file format, which preserves the MultiMesh structure.

        write_mode : {"overwrite", "append", "error"}, default="overwrite"
            Existing-file policy for ``fdh5`` output. ``"overwrite"`` replaces
            an existing file on the first write, ``"append"`` continues after
            its highest iteration, and ``"error"`` refuses to register an
            existing file. Other formats, including ``fdz``, accept only
            ``"overwrite"``.

        ignore_missing : bool, default=False
            If True, requested result fields that are unavailable are omitted.
            This is useful for a common output list shared by constitutive laws
            with different state variables. If False, an unavailable field
            raises ``NameError`` when results are extracted.
        private : bool, default=False
            Prefix requested mesh-associated fields with ``_`` so the viewer
            hides them until Show internal fields is enabled.
        """
        if output_list is None and hasattr(self, "assembly"):
            output_list = assembly
            assembly = self.assembly

        return self._problem_output.add_output(
            filename,
            assembly,
            output_list,
            output_type,
            file_format,
            compressed,
            position,
            element_set,
            save_mesh,
            include_static_obstacles,
            write_mode,
            ignore_missing,
            private,
            fdh5_options=fdh5_options,
        )

    def clear_outputs(self):
        """Stop automatic output by removing all registered requests.

        Existing files are not deleted and previously created data sets remain
        available through :attr:`results`.  New requests may immediately be
        registered with :meth:`add_output`, including requests for a different
        set of result fields.

        Returns
        -------
        Problem
            This problem, to allow method chaining.
        """
        self._problem_output.clear_outputs()
        return self

    def save_results(self, iterOutput=None):
        """Write the current state to every registered output.

        This method is called automatically when the problem is solved.
        In case of user-managed solution loops, it must be called manually.
        """
        self._problem_output.save_results(self, iterOutput)

    def get_results(
        self,
        *args,
        **kargs,
        # self, assemb, output_list, output_type=None, position=1, element_set=None
    ):
        """Extract some results from the current problem.

        Two list of arguments are possible:

        * get_results(assemb, output_list, output_type, position, element_set)
        * get_results(output_list, output_type, position, element_set)

        Parameters
        ----------
        assemb : Assembly, optional
            Assembly object used to extract the results.
            If assemb is not specified, the assembly associated to the problem,
            (given by the assembly property) is used.

        output_list : list[str]
            list of result labels.

        output_type : 'Node', 'Element' or 'GaussPoint', optional
            Type of results. If None, the type of output is not converted.
            Scalar results are not concerned by this parameter.

        position : None, scalar, coordinate pair or array, optional
            Normalized section coordinates: (y, z) pairs for beams, scalar or
            vector in [-1, 1] for shells. Shell -1/0/1 means bottom/middle/top.
            None extracts all configured section output points.
            Mixed beam/shell tensor output requires None. Configure each
            section's output_points for saving, then use beam_options and
            shell_options on the resulting dataset for point selection.

        element_set : str or list[int], optional
            set of element indices or name of an element set associated to the mesh.
            If specified, only the results restriced to the set of elements
            are extracted.

        ignore_missing : bool, default=False
            If True, requested result fields that are unavailable are omitted.
            If False, an unavailable field raises ``NameError``.
            For an assembly sum, a field is available if any submesh provides
            it; other submeshes are left without that field. Missing beam
            section geometry or unsupported recovery counts as unavailable,
            while invalid section positions still raise ``ValueError``.
        """
        if len(args) > 0 and (
            isinstance(args[0], AssemblyBase)
            or (isinstance(args[0], str) and args[0] in AssemblyBase.get_all())
        ):
            assemb = args[0]
            args = args[1:]
        elif "assemb" in kargs:
            assemb = kargs.pop("assemb")
        elif hasattr(self, "assembly"):
            assemb = self.assembly
        else:
            raise TypeError("Wrong argument type.")

        return _get_results(self, assemb, *args, **kargs)

    def set_A(self, A):
        self.__A = A
        self.invalidate_factorization()
        self._reduced_cache = None  # keyed on A: never outlive it

    def _set_A_from_assembly(self, A):
        """Internal: install the assembly's matrix without invalidating
        the cached factorization when the matrix object is unchanged.

        Used by Problem subclasses (Linear, NonLinear, …) to refresh A
        from ``assembly.get_global_matrix()``. If the assembly returned
        the same object (e.g. ``assemble_global_mat("none")`` was a
        no-op), the cached factorization stays valid.
        """
        if A is self.__A:
            return
        self.__A = A
        self.invalidate_factorization()
        self._reduced_cache = None

    def get_A(self):
        return self.__A

    def set_reduction_cache(
        self, mode="auto", *, max_memory_mib=_DEFAULT_REDUCTION_CACHE_MIB
    ):
        """Set the policy and estimated build budget for the reduction cache.

        In "auto" mode, above-budget builds fall back to the sparse product.
        In "on" mode, they proceed with a warning. "off" skips the cache.
        max_memory_mib is a nonnegative integer for the build estimate.
        """
        if mode not in ("auto", "off", "on"):
            raise ValueError("mode must be 'auto', 'off', or 'on'")
        if isinstance(max_memory_mib, (bool, np.bool_)):
            raise TypeError("max_memory_mib must be an integer")
        budget_mib = index(max_memory_mib)
        if budget_mib < 0:
            raise ValueError("max_memory_mib must be nonnegative")
        budget = budget_mib * _MIB
        if (mode, budget) != (self._reduction_cache_mode, self._reduction_cache_budget):
            self._reduction_cache_mode = mode
            self._reduction_cache_budget = budget
            self._reduction = None
            self._reduced_cache = None
            self.invalidate_factorization()

    def _reduced_system_matrix(self):
        """Return MatCB.T A MatCB, the system matrix on the free dof.

        Cached while A and MatCB are the same objects, so that with
        factorization reuse (:meth:`set_reuse_factorization`) the elastic
        prediction and the line-search trials skip the sparse triple product
        as well as the factorization.
        """
        A, mat_cb = self.__A, self._MatCB
        cache = getattr(self, "_reduced_cache", None)
        if cache is None or cache[0] is not A or cache[1] is not mat_cb:
            cache = (A, mat_cb, self._reduce(A, mat_cb))
            self._reduced_cache = cache
        return cache[2]

    def _reduce(self, A, mat_cb):
        """MatCB.T A MatCB on a sparsity pattern that does not change.

        The sparse triple product drops the entries that cancel, so its
        pattern changes between Newton iterations and the direct solver redoes
        its analysis. From the second time the same pattern of A and the same
        MatCB are seen, R.data = op @ A.data on the structural pattern instead.
        """
        if (
            self._reduction_cache_mode == "off"
            or not (sparse.issparse(A) and A.format == "csr")
            or mat_cb.shape[1] == 0
        ):
            return mat_cb.T @ A @ mat_cb
        red = getattr(self, "_reduction", None)
        same = (
            red is not None
            and np.array_equal(A.indptr, red["A_indptr"])
            and np.array_equal(A.indices, red["A_indices"])
            # MatCB is rebuilt at each increment: compare its content
            and _same_sparse(mat_cb, red["mat_cb"])
        )
        if not same:
            self._reduction = {
                "A_indptr": A.indptr.copy(),
                "A_indices": A.indices.copy(),
                "mat_cb": mat_cb,
                "op": None,
            }
            return mat_cb.T @ A @ mat_cb
        if red["op"] is None:
            operator = _reduction_operator(
                A,
                mat_cb,
                budget=self._reduction_cache_budget,
                mode=self._reduction_cache_mode,
            )
            if operator is None:
                # Remember the fallback until A's pattern or the constraints change.
                red["op"] = False
            else:
                red["op"], red["indices"], red["indptr"] = operator
        if red["op"] is False:
            return mat_cb.T @ A @ mat_cb
        m = mat_cb.shape[1]
        return type(A)(
            (_csr_matvec(red["op"], A.data), red["indices"], red["indptr"]),
            shape=(m, m),
        )

    def _assume_sym(self):
        """True if every leaf assembly of the problem is assembled with
        ``assume_sym=True``. An assembly that does not say so (a constraint
        with its own matrix, an unresolved option) counts as nonsymmetric."""
        assembly = getattr(self, "assembly", None)
        if assembly is None or not hasattr(assembly, "iter_leaf"):
            return False
        leaves = list(assembly.iter_leaf())
        return bool(leaves) and all(
            getattr(leaf, "assume_sym", None) is True for leaf in leaves
        )

    def _rigid_body_modes(self):
        """Rigid body modes of the displacement (and rotation) dof, on the
        free dof: near null space of a mechanical problem, for the algebraic
        multigrid preconditioners (PETSc GAMG). None without a "Disp" vector.
        With multi-point constraints, their projection MatCB.T @ modes."""
        space = self.space
        if (
            self.mesh is None
            or "Disp" not in space.list_vectors()
            or len(self._dof_free) == 0
        ):
            return None
        disp = space.get_rank_vector("Disp")
        ndim = len(disp)
        rot = None
        if ndim == 3 and "Rot" in space.list_vectors():
            rot = space.get_rank_vector("Rot")
        n_nodes = self.mesh.n_nodes
        nodes = np.arange(n_nodes)
        x = self.mesh.nodes[:, :ndim] - self.mesh.nodes[:, :ndim].mean(axis=0)
        # rotation about the axis: u_i = -x_j, u_j = x_i
        planes = [(0, 1, 2)] if ndim == 2 else [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        modes = np.zeros((self.n_dof, ndim + len(planes)))
        for i, r in enumerate(disp):
            modes[r * n_nodes + nodes, i] = 1.0
        for k, (i, j, axis) in enumerate(planes):
            modes[disp[i] * n_nodes + nodes, ndim + k] = -x[:, j]
            modes[disp[j] * n_nodes + nodes, ndim + k] = x[:, i]
            if rot is not None:
                modes[rot[axis] * n_nodes + nodes, ndim + k] = 1.0
        return self._MatCB.T @ modes

    def _solve_reduced(self, rhs):
        """Solve the free-dof system for a right-hand side (a
        back-substitution when the factorization of the current matrix is
        cached). Used by :meth:`solve` and by the line search for the
        simplified Newton correction K^-1 R(u + alpha dX)."""
        return self._solve(self._reduced_system_matrix(), rhs)

    def get_B(self):
        return self.__B

    def get_D(self):
        return self.__D

    def set_B(self, B):
        self.__B = B

    def set_D(self, D):
        self.__D = D

    def solve(self, **kargs):
        n_dof = self.n_dof
        if np.isscalar(self.__X) and self.__X == 0:
            self.__X = np.ndarray(self.n_dof)  # empty array

        if len(self.__A.shape) == 2:  # A is a matrix
            if self.__A.shape[0] != n_dof:
                self.__A.resize(n_dof, n_dof)

            if len(self._dof_free) != 0:
                if np.isscalar(self.__D) and self.__D == 0:
                    rhs = self._MatCB.T @ (self.__B - self.__A @ self._Xbc)
                else:
                    rhs = self._MatCB.T @ (self.__B + self.__D - self.__A @ self._Xbc)
                self.__X[self._dof_free] = self._solve_reduced(rhs)

                self.__X = self._MatCB * self.__X[self._dof_free] + self._Xbc
            else:
                self.__X[:] = self._Xbc[:]

            # compute matrix conditionment. Uncomment for debug purpose
            # lambda_min = sparse.linalg.eigs(self._MatCB.T @ self.__A @ self._MatCB , 1, which="SM", return_eigenvectors=False)
            # lambda_max = sparse.linalg.eigs(self._MatCB.T @ self.__A @ self._MatCB , 1, which="LM", return_eigenvectors=False)
            # print('cond: ', lambda_max/lambda_min)

        elif (
            len(self.__A.shape) == 1
        ):  # A is a diagonal matrix stored as a vector containing diagonal values
            # No need to account for boundary condition here because the matrix is diagonal and the resolution is direct

            assert not (np.isscalar(self.__D)), "internal error, contact developper"

            if self.__A.shape[0] != n_dof:  # probably not required
                self.__A.resize((n_dof))

            free_diagonal = self.__A[self._dof_free]
            if np.any(free_diagonal == 0):
                n_zero = int(np.count_nonzero(free_diagonal == 0))
                raise ZeroDivisionError(
                    f"{n_zero} free DOF(s) have a zero diagonal in the lumped "
                    "mass matrix (e.g. a rotational/drilling DOF, or a node with "
                    "no inertia contribution). Provide inertia for every active "
                    "DOF, or constrain the massless DOFs, before solving."
                )
            self.__X[self._dof_free] = (
                self.__B[self._dof_free] + self.__D[self._dof_free]
            ) / free_diagonal

    def get_X(self):  # solution of the linear system
        return self.__X

    def set_X(self, value):  # solution of the linear system
        self.__X = value

    def get_dof_solution(
        self, name="all"
    ):  # solution of the problem (same as get_X for linear problems if name=='all')
        return self._get_vect_component(self.__X, name)

    def set_dof(self, name, value):
        """Set values in the current degree-of-freedom vector.

        ``name`` may identify a scalar variable, a vector, a registered global
        degree of freedom, or ``"all"``. Scalar values are broadcast over the
        selected field.

        Returns
        -------
        Problem
            This problem, to allow chained configuration calls.
        """
        if np.isscalar(self.__X):
            vector = self._new_vect_dof()
        else:
            vector = np.asarray(self.__X).copy()
        self._set_vect_component(vector, name, value)
        self.set_X(vector)
        return self

    def _get_orphan_dofs(self):
        """Global indices of DOFs that no element of the problem interpolates.

        A CombinedElement can interpolate a variable on only the first nodes
        of each element (e.g. linear pressure on a quadratic mesh). The other
        nodes are orphans unless another assembly of the same dimension
        interpolates the variable there. Lower-dimensional boundary loads do
        not count as interpolating it. The result is cached.
        """
        from fedoo.lib_elements.element_list import (
            get_element,
            get_node_elm_coordinates,
        )

        assembly = getattr(self, "assembly", None)
        leaves = (
            [
                leaf
                for leaf in assembly.iter_leaf()
                if getattr(leaf, "elm_type", None) is not None
                and getattr(leaf, "mesh", None) is not None
            ]
            if assembly is not None
            else []
        )
        n_nodes = self.mesh.n_nodes
        key = (tuple(id(a) for a in leaves), n_nodes, self.space.nvar)
        cache = getattr(self, "_orphan_dof_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]

        leaf_elements = [(leaf, get_element(leaf.elm_type)) for leaf in leaves]
        orphans = set()
        if any(hasattr(element, "get_elm_type") for _, element in leaf_elements):
            interpolations = []
            combined_dims = []
            for leaf, element in leaf_elements:
                is_combined = hasattr(element, "get_elm_type")
                geometry = element.base_elm if is_combined else element
                try:
                    coordinates = get_node_elm_coordinates(geometry.name)
                except (AttributeError, KeyError):
                    coordinates = None
                dimension = None if coordinates is None else coordinates.shape[1]
                interpolations.append((leaf.mesh.elements, element, dimension))
                if is_combined and dimension is not None:
                    combined_dims.append(dimension)
            dim = max(combined_dims, default=None)

            for var in self.space.list_variables():
                candidates = set()
                used_node_counts = []
                for elements, element, leaf_dim in interpolations:
                    n_used = None
                    if hasattr(element, "get_elm_type"):
                        n_used = getattr(element.get_elm_type(var), "n_nodes", None)
                    if n_used is not None and n_used < elements.shape[1]:
                        candidates.update(elements[:, n_used:].ravel().tolist())
                    else:
                        n_used = None
                    used_node_counts.append(n_used)
                # Variables interpolated on every element node need no scan
                # of the connectivity to identify unused DOFs.
                if not candidates:
                    continue

                for (elements, element, leaf_dim), n_used in zip(
                    interpolations, used_node_counts
                ):
                    if n_used is not None:
                        used_nodes = elements[:, :n_used]
                    elif (
                        not hasattr(element, "get_elm_type")
                        and dim is not None
                        and leaf_dim is not None
                        and leaf_dim < dim
                    ):
                        continue
                    else:
                        used_nodes = elements
                    candidates.difference_update(used_nodes.ravel().tolist())
                    if not candidates:
                        break
                if candidates:
                    rank = self.space.variable_rank(var)
                    orphans.update(rank * n_nodes + node for node in candidates)
        self._orphan_dof_cache = (key, orphans)
        return orphans

    def apply_boundary_conditions(self, t_fact=1, t_fact_old=None):
        n_dof = self.n_dof
        self._Xbc = np.zeros(n_dof)
        self._bc_residual_norm = 0.0
        F = np.zeros(n_dof)

        build_mpc = False
        dof_blocked = set()  # only dirichlet bc dof
        dof_slave = set()  # dirichlet + mpc elminated dof
        data = []
        row = []
        col = []

        # entries are only collected when the list of bc changed since the
        # last consistency check (see ListBC.check)
        checked_entries = [] if self.bc._check_required() else None

        for e in self.bc.generate(self, t_fact, t_fact_old):
            if checked_entries is not None:
                checked_entries.append(e)

            if e.bc_type == "Dirichlet":
                self._Xbc[e._dof_index] = e._current_value
                dof_blocked.update(e._dof_index)

            if e.bc_type == "Neumann":
                # generalized forces from distinct bc are summed. A dof
                # repeated inside a single bc is still counted once.
                F[e._dof_index] += e._current_value
                # own contribution, used by init_bc_start_value
                e._applied_dof_index = e._dof_index
                e._applied_value = e._current_value

            if e.bc_type == "MPC":
                self._Xbc[e._dof_index[0]] = (
                    e._current_value
                )  # valid in this case ??? need to be checked
                dof_slave.update(e._dof_index[0])  # eliminated dof
                build_mpc = True

                n_fact = len(e._factors)  # only factor for non eliminated (master) dof
                data.append(np.array(e._factors.T).ravel())
                row.append(
                    (np.array(e._dof_index[0]).reshape(-1, 1) * np.ones(n_fact)).ravel()
                )  # slave dof (elimated)
                col.append(e._dof_index[1:].T.ravel())  # master dofs

        if checked_entries is not None:
            self.bc._check_entries(self, checked_entries)

        # DOFs that no element interpolates (mid-side pressure nodes of a
        # Taylor-Hood CombinedElement) have empty rows and columns: they are
        # blocked at 0, unless a boundary condition already eliminates them.
        orphans = self._get_orphan_dofs().difference(dof_blocked, dof_slave)
        dof_blocked.update(orphans)

        dof_slave.update(dof_blocked)
        dof_slave = np.fromiter(dof_slave, int, len(dof_slave))
        # dof_slave= np.unique(np.hstack(dof_slave)).astype(int)
        dof_free = np.setdiff1d(range(n_dof), dof_slave).astype(int)

        # build matrix MPC
        if build_mpc:
            # M is a matrix such as Xblocked = M@X + Xbc
            M = sparse.coo_matrix(
                (np.hstack(data), (np.hstack(row), np.hstack(col))),
                shape=(n_dof, n_dof),
            )

            # Treating the case where MPC includes some blocked nodes as master nodes
            # Compute M + M@M - require if slave dof in one mpc is master in another
            if self.enable_mpc_coupling:
                M = (M + M @ M).tocoo()
            # update Xbc with the eliminated dof that may be used as slave dof in mpc
            self._Xbc = self._Xbc + M @ self._Xbc

            data = M.data
            row = M.row
            col = M.col

            # modification col numbering from dof_free to np.arange(len(dof_free))
            changeInd = np.full(
                n_dof, np.nan
            )  # nan used instead of 0 to generate an error
            changeInd[dof_free] = np.arange(len(dof_free))
            col = changeInd[np.hstack(col)]

            mask = np.logical_not(np.isnan(col))  # mask to delete nan value
            col = col[mask]
            row = row[mask]
            data = data[mask]

            self._MFext = M
            self._dof_blocked = dof_blocked
        else:
            self._MFext = None

        # adding identity for free nodes
        col = np.hstack(
            (col, np.arange(len(dof_free)))
        )  # np.hstack((col,dof_free)) #col.append(dof_free)
        row = np.hstack((row, dof_free))  # row.append(dof_free)
        data = np.hstack(
            (data, np.ones(len(dof_free)))
        )  # data.append(np.ones(len(dof_free)))

        mat_cb = sparse.coo_matrix(
            (data, (row, col)), shape=(n_dof, len(dof_free))
        ).tocsc()  # so that self._MatCB.T is csr
        if self._factor_valid and not _same_sparse(self._MatCB, mat_cb):
            # a cached factorization (set_reuse_factorization) is that of
            # MatCB.T A MatCB: stale if the constraint matrix changed
            self.invalidate_factorization()
        self._MatCB = mat_cb

        self.__B = F
        self._dof_slave = dof_slave
        self._dof_free = dof_free

    def update_boundary_conditions(self):
        t_fact = self.t_fact
        self.apply_boundary_conditions(t_fact, t_fact)

    def check_boundary_conditions(self):
        """Look for boundary conditions applied twice on the same dof.

        Shortcut for ``self.bc.check(self)``. See
        :py:meth:`fedoo.ListBC.check` for the description of the returned
        report.
        """
        return self.bc.check(self)

    def init_bc_start_value(self):
        ### is used only for incremental problems
        U = self.get_dof_solution()
        if np.isscalar(U) and U == 0:
            return
        F = self.get_ext_forces()
        n_nodes = self.mesh.n_nodes

        # Generalized forces are summed over the Neumann bc. The part of F
        # applied by the other bc should then be removed to get the start
        # value of a given bc.
        F_applied = None
        if not (np.isscalar(F) and F == 0):
            for e in self.bc.list_all():
                if e.bc_type == "Neumann" and hasattr(e, "_applied_value"):
                    if len(e._applied_dof_index) == 0:
                        continue
                    if F_applied is None:
                        F_applied = np.zeros(self.n_dof)
                    F_applied[e._applied_dof_index] += e._applied_value

        # for e in self.bc.generate(self):
        for e in self.bc.list_all():
            if e.bc_type == "Dirichlet":
                if e._start_value_default is None:
                    if not (np.isscalar(U) and U == 0):
                        e.start_value = U[e.variable * n_nodes + e.node_set]
            if e.bc_type == "Neumann":
                if e._start_value_default is None:
                    if not (np.isscalar(F) and F == 0):
                        dof = e.variable * n_nodes + e.node_set
                        start_value = F[dof]
                        if F_applied is not None:
                            other = F_applied[dof]
                            if hasattr(e, "_applied_value") and np.array_equal(
                                e._applied_dof_index, dof
                            ):
                                other = other - e._applied_value
                            if np.any(other):
                                start_value = start_value - other
                        e.start_value = start_value

    def _get_force_vector(self):
        """Recover the force vector of the current linear system."""
        operator = self.get_A()
        solution = self.get_X()
        if np.isscalar(operator):
            force = self._new_vect_dof()
        elif operator.ndim == 1:
            force = operator * solution
        else:
            force = operator @ solution
        return force - self.get_D()

    def get_ext_forces(self, name="all", include_mpc=True):
        """Return the nodal Forces in global coordinates system.

        The resulting forces are the sum of :
        - External forces (associated to Neumann boundary conditions)
        - Node reaction (associated to Dirichelet boundary conditions)
        - Inertia forces

        Parameters
        ----------
        name : str
            Can be either the name of a variable associated to the requested force,
            the name of a vector or 'all'.
        include_mpc: bool (default = True)
            if True, the multi_point_constraint (mpc) are included in the returned ext forces. This make the external force
            accessible on mpc global dof (dof only used in mpc and not linked to a mesh). A direct consequence
            is that the external force can't be accessed on the mpc slave dof.

        Returns
        -------
        np.ndarray
            The external forces. If a vector name is given, the function returns
            the external force of every vector component.
            if name == 'all', return a 1d numpy array containing the external forces
            associated to every dof. In this case, the returned array may be easily reshaped
            to separated components by using: pb.get_ext_forces().reshape(pb.space.nvar,-1)

        Notes
        -----
        The "force" mentionned here must be seen as a generic term.
        The true physical meanings of the "external forces" depends
        on the problem and the nature of the dof (for instance moment for rotational dof or
        heat flux for temperature).

        NonLinear returns the latest evaluated residual balance: custom loops
        must update the vector after applying a correction. Linear implicit
        dynamics retain the completed integrator balance. ExplicitDynamic
        evaluates A @ X - D on demand (A * X - D for a diagonal operator);
        extract its forces after solve or update, before the next preparation.
        Explicit rollback does not restore the previous solved system's forces.
        Generalized-alpha enforces equilibrium at its evaluation point, so the
        recovered balance need not represent the end-step state. This getter does not
        update constitutive history. The returned vector contains both nodal
        loads and reactions, rather than constraint reactions alone.
        """
        force = self._get_force_vector()
        if self._MFext is not None and include_mpc:
            M = self._MFext
            # adding identity for all dof execpted slave dof in mpc
            dof_idt = list(self._dof_free) + list(self._dof_blocked)
            col = np.hstack((M.col, dof_idt))
            row = np.hstack((M.row, dof_idt))
            data = np.hstack((M.data, np.ones(len(dof_idt))))
            M = sparse.coo_matrix((data, (row, col)), shape=M.shape).tocsr().T
            force = M @ force
        return self._get_vect_component(force, name)

    @property
    def results(self):
        return self._problem_output.data_sets

    @property
    def n_dof(self):
        return self.mesh.n_nodes * self.space.nvar + self.n_global_dof

    @property
    def n_node_dof(self):
        return self.mesh.n_nodes * self.space.nvar
