from itertools import product

import numpy as np

_KERNELS = []  # [small_det, small_inv] numba kernels, or [None, None]
_JACOBIAN_3X3_REL_TOL = 1e-8
_EMPTY_MASK = np.empty(0, dtype=bool)


def _kernels():
    """Return the numba det/inv kernels, or [None, None] without numba.

    Imported on first use: fedoo.core imports this module.
    """
    if not _KERNELS:
        try:
            from fedoo.core._numba_kernels import small_det, small_inv
        except ImportError:
            small_det = small_inv = None
        _KERNELS.extend((small_det, small_inv))
    return _KERNELS


def _as_stack(a):
    """(..., d, d) float64 array as a C contiguous (n, d, d) stack, or None if
    the numba kernels do not apply."""
    if (
        a.dtype != np.float64
        or a.ndim < 2
        or a.shape[-1] not in (2, 3)
        or a.shape[-2] != a.shape[-1]
        or a.size == 0
        or _kernels()[0] is None
    ):
        return None
    from fedoo.core._sparsematrix import _set_numba_threads

    _set_numba_threads()
    return np.ascontiguousarray(a).reshape(-1, a.shape[-1], a.shape[-1])


def _det_3x3(a):
    return (
        a[..., 0, 0] * (a[..., 1, 1] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 1])
        + a[..., 0, 1] * (a[..., 1, 2] * a[..., 2, 0] - a[..., 1, 0] * a[..., 2, 2])
        + a[..., 0, 2] * (a[..., 1, 0] * a[..., 2, 1] - a[..., 1, 1] * a[..., 2, 0])
    )


def _jacobians_needing_lapack(a, det):
    # Compare against a bound on the determinant based on the row 1-norms.
    # Unlike an absolute determinant threshold, this is insensitive to scale.
    scale = np.prod(np.sum(np.abs(a), axis=-1), axis=-1)
    tiny = np.finfo(np.result_type(scale.dtype, np.float32)).tiny
    return (
        ~np.isfinite(scale)
        | ~np.isfinite(det)
        | (scale < tiny)
        | (np.abs(det) <= _JACOBIAN_3X3_REL_TOL * scale)
    )


def _small_det(a):
    """Closed-form determinants, with a LAPACK fallback for suspect 3x3 matrices."""
    is_3x3 = a.shape[-1] == 3
    stack = _as_stack(a)
    if stack is not None:
        out = np.empty(len(stack))
        flagged = np.empty(len(stack), dtype=bool) if is_3x3 else _EMPTY_MASK
        if _kernels()[0](stack, out, flagged, _JACOBIAN_3X3_REL_TOL):
            out[flagged] = np.linalg.det(stack[flagged])
        return out.reshape(a.shape[:-2])
    if not is_3x3:
        return a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    with np.errstate(over="ignore", invalid="ignore"):
        det = np.asarray(_det_3x3(a))
        flagged = _jacobians_needing_lapack(a, det)
    if np.any(flagged):
        det[flagged] = np.linalg.det(a[flagged])
    return det[()]


def _small_inv(a):
    """Inverses of a stack of square matrices: closed form (adjugate) for 2x2
    and 3x3, with a LAPACK fallback on suspect 3x3 matrices.

    Singular matrices raise LinAlgError from numpy.linalg.inv.
    """
    if a.shape[-1] not in (2, 3) or a.shape[-2] != a.shape[-1]:
        return np.linalg.inv(a)
    is_3x3 = a.shape[-1] == 3
    stack = _as_stack(a)
    if stack is not None:
        out = np.empty_like(stack)
        flagged = np.empty(len(stack), dtype=bool) if is_3x3 else _EMPTY_MASK
        if _kernels()[1](stack, out, flagged, _JACOBIAN_3X3_REL_TOL):
            if not is_3x3:
                return np.linalg.inv(a)
            out[flagged] = np.linalg.inv(stack[flagged])
        return out.reshape(a.shape)
    inv = np.empty_like(a)
    if not is_3x3:
        inv[..., 0, 0] = a[..., 1, 1]
        inv[..., 0, 1] = -a[..., 0, 1]
        inv[..., 1, 0] = -a[..., 1, 0]
        inv[..., 1, 1] = a[..., 0, 0]
        det = _small_det(a)
        if np.any(det == 0):
            return np.linalg.inv(a)
        inv /= det[..., None, None]
        return inv
    with np.errstate(over="ignore", invalid="ignore"):
        inv[..., 0, 0] = a[..., 1, 1] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 1]
        inv[..., 1, 0] = a[..., 1, 2] * a[..., 2, 0] - a[..., 1, 0] * a[..., 2, 2]
        inv[..., 2, 0] = a[..., 1, 0] * a[..., 2, 1] - a[..., 1, 1] * a[..., 2, 0]
        inv[..., 0, 1] = a[..., 0, 2] * a[..., 2, 1] - a[..., 0, 1] * a[..., 2, 2]
        inv[..., 1, 1] = a[..., 0, 0] * a[..., 2, 2] - a[..., 0, 2] * a[..., 2, 0]
        inv[..., 2, 1] = a[..., 0, 1] * a[..., 2, 0] - a[..., 0, 0] * a[..., 2, 1]
        inv[..., 0, 2] = a[..., 0, 1] * a[..., 1, 2] - a[..., 0, 2] * a[..., 1, 1]
        inv[..., 1, 2] = a[..., 0, 2] * a[..., 1, 0] - a[..., 0, 0] * a[..., 1, 2]
        inv[..., 2, 2] = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
        det = _det_3x3(a)
        flagged = _jacobians_needing_lapack(a, det)
    if np.any(flagged):
        np.divide(inv, det[..., None, None], out=inv, where=~flagged[..., None, None])
        inv[flagged] = np.linalg.inv(a[flagged])
    else:
        inv /= det[..., None, None]
    return inv


def _monomial_exponents(ndim, max_degree):
    """Exponent tuples of the monomials in ``ndim`` variables, ordered by
    total degree, then by maximum partial degree, then lexicographically."""

    exponents = [
        e for e in product(range(max_degree + 1), repeat=ndim) if sum(e) <= max_degree
    ]
    exponents.sort(key=lambda e: (sum(e), max(e), e))
    return exponents


def _evaluate_monomials(xi, exponents):
    xi = np.asarray(xi, dtype=float)
    return np.column_stack(
        [np.prod(xi ** np.asarray(e, dtype=float), axis=1) for e in exponents]
    )


def gausspoint_extrapolation_matrix(xi_gp, xi_nd, shape_function_gp, rtol=1e-10):
    """Matrix extrapolating Gauss-point values to the element nodes.

    Parameters
    ----------
    xi_gp : ndarray of shape (n_gp, ndim)
        Gauss-point coordinates in the element reference frame.
    xi_nd : ndarray of shape (n_nodes, ndim)
        Node coordinates in the element reference frame.
    shape_function_gp : ndarray of shape (n_gp, n_nodes)
        Element shape functions evaluated at the Gauss points.
    rtol : float, optional
        Relative tolerance used to detect linearly dependent monomials.

    Returns
    -------
    ndarray of shape (n_nodes, n_gp)

    Notes
    -----
    When the number of Gauss points is at least the number of nodes, the
    extrapolation is the least-squares fit in the element shape-function
    basis, i.e. the pseudo-inverse of ``shape_function_gp``.

    When there are fewer Gauss points than nodes this pseudo-inverse is the
    minimum-norm solution of an under-determined system and does not
    reproduce a constant field (for a tet10 with 4 Gauss points, the rows
    sum to -0.2 at the corners and 0.8 at the mid-edge nodes). In that
    case the values are instead interpolated in a reduced polynomial basis
    with as many monomials as Gauss points (Hinton & Campbell, 1974): the
    monomials are taken in increasing degree and kept only if they are
    linearly independent on the Gauss points, so that the basis is exact
    for constant and, whenever the quadrature allows it, linear fields.
    """
    shape_function_gp = np.asarray(shape_function_gp, dtype=float)
    n_gp, n_nodes = shape_function_gp.shape
    if n_gp >= n_nodes or xi_nd is None:
        return np.linalg.pinv(shape_function_gp)

    xi_gp = np.asarray(xi_gp, dtype=float).reshape(n_gp, -1)
    xi_nd = np.asarray(xi_nd, dtype=float)
    if xi_nd.ndim == 1:
        xi_nd = xi_nd.reshape(-1, 1)
    if xi_nd.shape[0] != n_nodes:
        raise ValueError(
            "xi_nd must contain one coordinate per interpolation node; "
            "use the element's geometry_elm for enriched elements"
        )
    xi_nd = xi_nd.reshape(n_nodes, -1)
    ndim = xi_gp.shape[1]

    max_degree = n_gp  # enough to interpolate n_gp distinct points
    exponents = []
    basis_gp = np.empty((n_gp, 0))
    for e in _monomial_exponents(ndim, max_degree):
        candidate = np.column_stack((basis_gp, _evaluate_monomials(xi_gp, [e])))
        sv = np.linalg.svd(candidate, compute_uv=False)
        if sv[-1] > rtol * sv[0]:
            basis_gp = candidate
            exponents.append(e)
            if len(exponents) == n_gp:
                break

    basis_nd = _evaluate_monomials(xi_nd, exponents)
    if basis_gp.shape[1] < n_gp:
        # degenerate quadrature (coincident points): least-squares fallback
        return basis_nd @ np.linalg.pinv(basis_gp)
    return np.linalg.solve(basis_gp.T, basis_nd.T).T


class Element:
    # Evaluate the physical derivative transformation at the element center.
    use_center_jacobian = False

    # Lines of xi should contains the coordinates of each point to consider
    def shape_function(self, xi):
        pass  # to be defined in inherited classes

    # def shape_function_derivative(self,xi): pass # defined in inherited classes

    # return an array whose lines are the values of the form functions
    # (one line per point defined in xi)

    def compute_det_jacobian(self, vec_x, vec_xi):
        """
        Compute the Jacobian matrix and its determinent at Gauss points.

        This method assume an isoparametric element, i.e., the same shape functions are
        used for both field and geometry interpolation.

        Parameters
        ----------
        vec_x : 3D numpy.ndarray
            3D array where vec_x[el, i] contains the coordinates of the i-th node
            of the element `el`.
        vec_xi : 2D numpy.ndarray
            A 2D array where each row represents the local coordinates of a point
            (typically Gauss points) in the reference element. These coordinates are
            generally denoted ξ, η, and ζ.


        Notes
        -----
        The Jacobian matrix is computed and stored in the `jacobian_matrix` attribute,
        where `self.jacobian_matrix[el,k]` is the Jacobian of element el at Gauss point
        k, in the form:
            [[dx/dξ, dy/dξ, ...],
             [dx/dη, dy/dη, ...],
             ...]

        The determinant of the Jacobian matrix for the k-th Gauss point of element el
        is also computed and stored in self.detJ[el,k].
        """
        # Shape function derivatives - shape = (n_gp, dim_ref, n_nodes)
        dnn_xi = self.shape_function_derivative(vec_xi)

        # Jacobian matrix
        # gin: Gauss, RefDim, Nodes
        # enj: Element, Nodes, PhysDim
        # Result: (Nel, n_gp, dim_ref, dim_phys)
        n_nodes = dnn_xi[0].shape[-1]
        # tensordot (one matrix product), same values as
        # np.einsum("gin,enj->egij", dnn_xi, vec_x[:, :n_nodes])
        self.jacobian_matrix = np.ascontiguousarray(
            np.tensordot(np.asarray(dnn_xi), vec_x[:, :n_nodes], axes=(2, 1)).transpose(
                2, 0, 1, 3
            )
        )

        # Determinant calculation based on dimensions
        # Last two dims of jacobian_matrix are (dim_ref, dim_phys)
        d_ref = self.jacobian_matrix.shape[-2]
        d_phys = self.jacobian_matrix.shape[-1]

        if d_ref == d_phys:
            # Standard square Jacobian (e.g., 2D element in 2D space)
            if d_ref in (2, 3):
                self.detJ = np.abs(_small_det(self.jacobian_matrix))
            else:
                self.detJ = np.abs(np.linalg.det(self.jacobian_matrix))

        elif d_ref == 1:
            # 1D Element in 2D or 3D space (Line/Bar)
            # detJ is simply the Euclidean norm of the tangent vector
            self.detJ = np.linalg.norm(self.jacobian_matrix, axis=-1).squeeze(axis=-1)

        elif d_ref == 2 and d_phys == 3:
            # 2D Element in 3D space (Shell/Surface)
            # detJ is the magnitude of the cross product of the two tangent vectors
            # J[..., 0, :] is dX/dxi, J[..., 1, :] is dX/deta
            cross_prod = np.cross(
                self.jacobian_matrix[..., 0, :], self.jacobian_matrix[..., 1, :]
            )
            self.detJ = np.linalg.norm(cross_prod, axis=-1)

        else:
            # General case (e.g., higher dimensions or mixed manifolds)
            # Uses the property: det(J) = sqrt(det(J * J_transpose))
            # This is the most general way to find the "area/volume" scaling factor
            jtj = np.einsum(
                "egij,egik->egjk", self.jacobian_matrix, self.jacobian_matrix
            )
            self.detJ = np.sqrt(np.abs(np.linalg.det(jtj)))

    def compute_jacobian_with_inverse(self, vec_x, vec_xi=None, local_frame=None):
        """
        Compute the Jacobian matrix and its inverse at Gauss points.

        This method assume an isoparametric element, i.e., the same shape functions are
        used for both field and geometry interpolation. The Jacobian matrix and its
        inverse may be computed relatively to a local frame.

        Parameters
        ----------
        vec_x : 3D numpy.ndarray
            3D array where vec_x[el, i] contains the coordinates of the i-th node
            of the element `el`.
        vec_xi : 2D numpy.ndarray
            A 2D array where each row represents the local coordinates of a point
            (typically Gauss points) in the reference element. These coordinates are
            generally denoted ξ, η, and ζ.
        local_frame: numpy.ndarray, optional
            local frames defined at elements or Gauss points. If given, the derivative
            are computed with respect to the local frame.

        Notes
        -----
        The Jacobian matrix and its inverse are computed and stored in the
        `jacobian_matrix` and `inv_jacobian_matrix` attributes,
        where `self.jacobian_matrix[el,k]` is the Jacobian of element el at Gauss point
        k, in the form:
            [[dx/dξ, dy/dξ, ...],
             [dx/dη, dy/dη, ...],
             ...]
        and `self.inv_jacobian_matrix[el,k]` is the inverse of the Jacobian of element
        el at Gauss point k, in the form:
            [[dξ/dx, dη/dx, ...],
             [dξ/dy, dη/dy, ...],
             ...]
        The determinant of the Jacobian matrix for the k-th Gauss point of element el
        is stored in self.detJ[el,k].
        """
        if vec_xi is None:
            vec_xi = self.xi_pg

        self.compute_det_jacobian(vec_x, vec_xi)

        if local_frame is not None:
            # local_frame = self.interpolate_local_frame(
            #     local_frame, vec_xi
            # )  # interpolation from node to gauss points
            self.jacobian_matrix = self.jacobian_matrix @ local_frame.transpose(
                0, 1, 3, 2
            )

        # 3. Inverse Calculation
        J = self.jacobian_matrix

        if J.shape[-2] == J.shape[-1]:
            # Square matrix: (e.g., 2D element in 2D space)
            self.inv_jacobian_matrix = _small_inv(J)
        else:
            # Manifold case: (e.g., 2D shell in 3D space)
            JT = J.transpose(0, 1, 3, 2)
            # Gramian-based pseudo-inverse
            self.inv_jacobian_matrix = JT @ np.linalg.inv(J @ JT)
            # inverseJacobian.shape = (Nel,n_elm_gp, ndim_phy, ndim_ref_elm)

    def interpolate_local_frame(self, local_frame_node, vec_xi=None):
        if vec_xi is None:
            vec_xi = self.xi_pg

        # N shape: (n_gp, n_nodes)
        N = self.shape_function(vec_xi)

        # R_gp shape: (Nel, n_gp, 3, 3)
        R_gp = np.einsum("gn,enij->egij", N, local_frame_node)

        # To keep it a valid rotation matrix (orthonormal):
        # We use a simplified Gram-Schmidt or SVD to "clean" the rotation
        u, s, vh = np.linalg.svd(R_gp)
        R_gp_ortho = u @ vh

        return R_gp_ortho

    def get_local_frame_from_jacobian(self, guide=None):
        n_elements, n_elm_gp = self.inv_jacobian_matrix.shape[:2]
        local_frames = np.zeros((n_elements, n_elm_gp, 3, 3))
        local_frames[..., [0, 1, 2], [0, 1, 2]] = 1.0
        return local_frames

    def get_local_frame(self, vec_x, vec_xi, guide=None):
        self.compute_det_jacobian(vec_x, vec_xi)
        return self.get_local_frame_from_jacobian(guide)


class Element1D(Element):
    def __init__(self, n_elm_gp):
        if n_elm_gp == 0:  # if n_elm_gp == 0, we take the position of the nodes
            self.xi_pg = self.xi_nd
        else:
            self.xi_pg = self.get_gp_elm_coordinates(n_elm_gp)  # = np.c_[xi,eta]
            self.w_pg = self.get_gp_weight(n_elm_gp)

        self.shape_function_gp = self.shape_function(self.xi_pg)

        if hasattr(self, "shape_function_derivative"):
            self.shape_function_derivative_gp = self.shape_function_derivative(
                self.xi_pg
            )

    def get_gp_elm_coordinates(self, n_elm_gp):
        if n_elm_gp == 1:
            return np.array([[0.5]])
        elif n_elm_gp == 2:  # exact order 2
            return np.c_[[0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6]]
        elif n_elm_gp == 3:  # exact order 3
            return np.c_[[0.5 - np.sqrt(0.15), 0.5, 0.5 + np.sqrt(0.15)]]
        elif n_elm_gp == 4:
            a_1 = 0.5 * (1 + np.sqrt((3.0 - 2.0 * np.sqrt(6.0 / 5.0)) / 7.0))
            b_1 = 0.5 * (1 - np.sqrt((3.0 - 2.0 * np.sqrt(6.0 / 5.0)) / 7.0))
            a_2 = 0.5 * (1 + np.sqrt((3.0 + 2.0 * np.sqrt(6.0 / 5.0)) / 7.0))
            b_2 = 0.5 * (1 - np.sqrt((3.0 + 2.0 * np.sqrt(6.0 / 5.0)) / 7.0))
            return np.c_[[b_2, b_1, a_1, a_2]]
        else:
            assert 0, (
                "Number of gauss points "
                + str(n_elm_gp)
                + " unavailable for 1D element"
            )

    def get_gp_weight(self, n_elm_gp):
        if n_elm_gp == 1:
            return np.array([1.0])
        elif n_elm_gp == 2:  # exact order 2
            return np.array([1.0 / 2, 1.0 / 2])
        elif n_elm_gp == 3:  # exact order 3
            return np.array([5.0 / 18, 8.0 / 18, 5.0 / 18])
        elif n_elm_gp == 4:
            w_1 = 0.5 + 1.0 / (6.0 * np.sqrt(6.0 / 5.0))
            w_2 = 0.5 - 1.0 / (6.0 * np.sqrt(6.0 / 5.0))
            return np.array([w_2 / 2, w_1 / 2, w_1 / 2, w_2 / 2])
        else:
            assert 0, (
                "Number of gauss points "
                + str(n_elm_gp)
                + " unavailable for 1D element"
            )

    def compute_det_jacobian(self, vec_x, vec_xi):
        dnn_xi = self.shape_function_derivative(vec_xi)

        # Compute the tangent vector (Jacobian in 1D)
        # Result shape: (Nel, n_gp, 1, dim_phys)
        tangent_vector = np.einsum("gin,enj->egij", dnn_xi, vec_x)

        # Compute the determinant (the length of the tangent vector)
        # self.detJ shape: (Nel, n_gp)
        self.detJ = np.linalg.norm(tangent_vector, axis=-1).squeeze(axis=-1)

        # Store the "Matrix" form if needed by other methods
        self.jacobian_matrix = self.detJ[..., np.newaxis, np.newaxis]

    def compute_jacobian_with_inverse(self, vec_x, vec_xi=None, local_frame=None):
        """Compute the Jacobian matrix and its inverse at Gauss points for 1d element.

        The local frame isn't used
        The jacobian is computed along the axis of the 1D element
        """
        if vec_xi is None:
            vec_xi = self.xi_pg
        self.compute_det_jacobian(vec_x, vec_xi)
        self.inv_jacobian_matrix = 1.0 / self.jacobian_matrix  # dxi_dx

    def _complete_beam_frame(self, x_vec, guide=None, guide_direction="y"):
        """Complete the frame using vectorized cross products.

        x_vec: (Nel, n_gp, 3) - The normalized tangents.
        """
        if x_vec.shape[-1] == 2:  # 2d space
            # guide and guide_direction are ignored.
            # the y direction is set so that the x,y,z local frame is direct
            y_vec = np.stack([-x_vec[..., 1], x_vec[..., 0]], axis=-1)
            return np.stack([x_vec, y_vec], axis=-2)

        if guide_direction not in ("y", "z"):
            raise ValueError("guide_direction must be 'y' or 'z' for a beam")

        # Guide Vector
        default_guide = guide is None
        if default_guide:
            guide = (
                np.array([0.0, 1.0, 0.0])
                if guide_direction == "y"
                else np.array([0.0, 0.0, 1.0])
            )
        guide = np.asarray(guide, dtype=float)
        if guide.ndim == 2 and guide.shape == (x_vec.shape[0], x_vec.shape[-1]):
            guide = guide[:, np.newaxis, :]
        try:
            guide = np.broadcast_to(guide, x_vec.shape)
        except ValueError as exc:
            raise ValueError(
                "beam guide must be a vector or contain one vector per element "
                "and evaluation point"
            ) from exc

        # Compute Orthogonal Vector with Guide
        # We'll compute the cross product for everything first
        v_ortho = (
            np.cross(x_vec, guide) if guide_direction == "y" else np.cross(guide, x_vec)
        )
        norm_v = np.linalg.norm(v_ortho, axis=-1, keepdims=True)

        # Handle Singularity (Parallel cases)
        singular = norm_v[..., 0] < 1e-6
        if np.any(singular) and not default_guide:
            raise ValueError("beam guide is parallel to the element tangent")
        if np.any(singular):
            # For singular elements, find the global axis least parallel to x_vec
            # We compare absolute components of the tangent
            # If |x| is smallest, Global X is the best fallback, etc.
            x_abs = np.abs(x_vec[singular])
            min_axis = np.argmin(x_abs, axis=-1)  # 0 for X, 1 for Y, 2 for Z

            # Pick the best fallback guide for each singular element
            best_fallbacks = np.eye(3)[min_axis]

            # Recalculate for singular cases
            if guide_direction == "y":
                v_singular = np.cross(x_vec[singular], best_fallbacks)
            else:
                v_singular = np.cross(best_fallbacks, x_vec[singular])

            v_ortho[singular] = v_singular
            norm_v[singular] = np.linalg.norm(v_singular, axis=-1, keepdims=True)

        # Finalize the Orthonormal Set
        v_ortho /= norm_v

        if guide_direction == "y":
            # Primary was y_guide -> v_ortho is z_vec
            z_vec = v_ortho
            y_vec = np.cross(z_vec, x_vec)
        else:
            # Primary was z_guide -> v_ortho is y_vec
            y_vec = v_ortho
            z_vec = np.cross(x_vec, y_vec)

        return np.stack([x_vec, y_vec, z_vec], axis=-2)

    def get_local_frame(self, vec_x, vec_xi, guide=None, guide_direction="y"):
        """Compute the orthonormal local frame for beam elements.

        x_axis is Tangent to the beam (from Jacobian).
        y/z_axis: Derived from the guide vector that approximate y or z direction.
        """
        # Compute Tangent (Local X-axis)
        dnn_xi = self.shape_function_derivative(vec_xi)
        tangent = np.einsum("gin,enj->egj", dnn_xi, vec_x)
        x_vec = tangent / np.linalg.norm(tangent, axis=-1, keepdims=True)
        # returned shape = (Nel, len(listX) = n_elm_gp, dim:listvec, dim:coordinates)
        return self._complete_beam_frame(x_vec, guide, guide_direction)


class Element1DGeom2(Element1D):
    def compute_det_jacobian(self, vec_x, vec_xi):
        """
        Compute the Jacobian matrix and its determinent for 1D linear element.

        Parameters
        ----------
        vec_x : 3D numpy.ndarray
            3D array where vec_x[el, i] contains the coordinates of the i-th node
            of the element `el`.
        vec_xi : 2D numpy.ndarray
            A 2D array where each row represents the local coordinate of a point
            (typically Gauss points) in the reference element. As the element is 1d,
            these local coordinate is a scalar generally denoted ξ.
        """
        x1 = vec_x[:, 0]
        x2 = vec_x[:, 1]
        self.jacobian_matrix = np.linalg.norm(
            x2 - x1, axis=1
        )  # True element length because the ref element length is 1.
        # shape = (vec_x.shape[0] = Nel, len(vec_xi)=n_elm_gp, nb_dir_derivative, vec_x.shape[2] = dim)
        self.detJ = self.jacobian_matrix.reshape(-1, 1) * np.ones(
            len(vec_xi)
        )  # detJ is constant over the element.

    def compute_jacobian_with_inverse(self, vec_x, vec_xi=None, rep_loc=None):
        # rep_loc inutile ici : le repère local élémentaire est utilisé (x : tangeante à l'élément)
        if vec_xi is None:
            vec_xi = self.xi_pg
        self.compute_det_jacobian(vec_x, vec_xi)
        self.inv_jacobian_matrix = (1.0 / self.jacobian_matrix).reshape(
            -1, 1, 1, 1
        )  # dxi/dx -> scalar #shape = (vec_x.shape[0] = Nel, len(vec_xi)=n_elm_gp, nb_dir_derivative, vec_x.shape[2] = dim)

    def get_local_frame(self, vec_x, vec_xi, guide=None, guide_direction="y"):
        """Compute the orthonormal local frame for beam elements.

        x_axis is Tangent to the beam (from Jacobian).
        y/z_axis: Derived from the guide vector that approximate y or z direction.
        """
        # Compute Tangent (Local X-axis)
        if len(vec_x.shape) == 2:
            vec_x = np.array([vec_x])
        tangent = vec_x[:, 1, :] - vec_x[:, 0, :]
        x_vec = tangent / np.linalg.norm(tangent, axis=-1, keepdims=True)

        # Expand the constant tangent to every requested evaluation point.
        x_vec = np.broadcast_to(
            x_vec[:, np.newaxis, :],
            (x_vec.shape[0], len(vec_xi), x_vec.shape[-1]),
        )

        return self._complete_beam_frame(x_vec, guide, guide_direction)


class Element2D(Element):
    def compute_jacobian_with_inverse(self, vec_x, vec_xi=None, local_frame=None):
        if vec_xi is None:
            vec_xi = self.xi_pg

        self.compute_det_jacobian(vec_x, vec_xi)

        if self.jacobian_matrix.shape[-2] == self.jacobian_matrix.shape[-1]:
            # CASE: 2D Elements in 2D Space
            if local_frame is not None:
                # J_local = J_global @ R.T
                self.jacobian_matrix = self.jacobian_matrix @ local_frame.transpose(
                    0, 1, 3, 2
                )
        else:
            # CASE: 2D Elements in 3D Space (Shells)
            # We MUST have a local frame to project into a 2x2 matrix
            if local_frame is None:
                # Fallback if no frame provided: generate one from Jacobian
                local_frame = self.get_local_frame_from_jacobian()

            # Slicing: [..., :2, :] picks the two in-plane basis vectors
            # Resulting local_frame: (Nel, n_gp, 2, 3)
            R_plane = local_frame[..., :2, :]

            # Project: (Nel, n_gp, 2, 3) @ (Nel, n_gp, 3, 2) -> (Nel, n_gp, 2, 2)
            # This makes the Jacobian square and invertible!
            self.jacobian_matrix = self.jacobian_matrix @ R_plane.transpose(0, 1, 3, 2)

        self.inv_jacobian_matrix = _small_inv(self.jacobian_matrix)

    def get_local_frame_from_jacobian(self, guide_x=None):
        """Compute a local orthonormal frame (x, y, z) for shells.

        listZ is the normal. listX is the projection of 'guide_x' onto the plane.
        """
        # Compute Normal (Z-axis)
        # J is (Nel, n_gp, 2, 3). J[..., 0] is dX/dxi, J[..., 1] is dX/deta
        listZ = np.cross(
            self.jacobian_matrix[..., 0, :], self.jacobian_matrix[..., 1, :]
        )
        listZ /= np.linalg.norm(listZ, axis=-1, keepdims=True)

        # Define the Guide Vector (Approximate X)
        default_guide = guide_x is None
        if default_guide:
            # Default guide is global X
            x_guide = np.array([1.0, 0.0, 0.0])
        else:
            x_guide = np.asarray(guide_x, dtype=float)

        if x_guide.ndim == 2 and x_guide.shape == (
            listZ.shape[0],
            listZ.shape[-1],
        ):
            x_guide = x_guide[:, np.newaxis, :]
        try:
            x_guide = np.broadcast_to(x_guide, listZ.shape)
        except ValueError as exc:
            raise ValueError(
                "shell guide must be a vector or contain one vector per element "
                "and evaluation point"
            ) from exc

        # Project Guide X onto the tangent plane: X_local = X_guide - (X_guide . Z) * Z
        dot_z_x = np.einsum("...i,...i->...", listZ, x_guide)
        listX = x_guide - dot_z_x[..., np.newaxis] * listZ

        # Handle Singularity (if guide_x is parallel to the normal listZ)
        normX = np.linalg.norm(listX, axis=-1)
        mask_singular = normX < 1e-6

        if np.any(mask_singular) and not default_guide:
            raise ValueError("shell guide is parallel to the element normal")
        if np.any(mask_singular):
            # Use Global Y as a fallback guide for singular points
            y_fallback = np.array([0.0, 1.0, 0.0])
            dot_z_y = np.einsum("...i,i->...", listZ[mask_singular], y_fallback)
            listX[mask_singular] = (
                y_fallback - dot_z_y[..., np.newaxis] * listZ[mask_singular]
            )
            normX[mask_singular] = np.linalg.norm(listX[mask_singular], axis=-1)

        # Finalize Orthonormal Frame
        listX /= normX[..., np.newaxis]  # Normalize X
        listY = np.cross(listZ, listX)  # Y = Z cross X

        # Return shape (Nel, n_gp, 3, 3)
        # where [..., 0, :] is X, [..., 1, :] is Y, [..., 2, :] is Z
        return np.stack([listX, listY, listZ], axis=-2)
