"""Internal helpers for 2Daxi weakforms.

Centralises the ``2*pi*r`` axisymmetric volume / surface integration
weight so that every mechanical, inertial, damping, contact and
interface weakform applies the factor consistently.
"""

import numpy as np


def axi_volume_weight(assembly, *, reference=False):
    """Return ``2*pi*r`` evaluated at each Gauss point.

    Reuses the radius cached by :class:`fedoo.weakform.StressEquilibrium`
    when available. Otherwise interpolates the radius from the mesh.

    Parameters
    ----------
    assembly : fedoo.Assembly
        The assembly the weakform integrates over. Must be associated
        with a 2Daxi ``ModelingSpace``.
    reference : bool, default False
        Use the reference radius instead of the current radius.

    Returns
    -------
    ndarray, shape (n_gauss_points,)
        ``2*pi*r`` at every Gauss point of the selected configuration.
    """
    return (2 * np.pi) * axi_radius(assembly, reference=reference)


def axi_radius(assembly, *, reference=False):
    """Return the radius ``r`` at each Gauss point (see :func:`axi_volume_weight`)."""
    rr = assembly.sv.get("_R0_gausspoints" if reference else "_R_gausspoints")
    if rr is None:
        if reference:
            mesh = getattr(assembly, "_reference_assembly", assembly).mesh
        else:
            mesh = assembly.current.mesh
        rr = mesh.convert_data(
            mesh.nodes[:, 0],
            "Node",
            "GaussPoint",
            n_elm_gp=assembly.n_elm_gp,
        )
    return rr


def axi_reference_radius(assembly):
    """Return the reference radius ``R`` at each Gauss point.

    Unlike :func:`axi_radius`, the value does not follow the updated mesh of
    an updated Lagrangian assembly: with the reference area weight it gives
    the reference volume ``2*pi*R dA0``, as needed to conserve the mass.
    """
    rr = assembly.sv.get("_R0_gausspoints")
    if rr is None:
        mesh = getattr(assembly, "_reference_assembly", None)
        mesh = assembly.mesh if mesh is None else mesh.mesh
        rr = mesh.convert_data(
            mesh.nodes[:, 0],
            "Node",
            "GaussPoint",
            n_elm_gp=assembly.n_elm_gp,
        )
    return rr


def axi_hoop_strain_op(space, rr):
    """Hoop strain operator ``u_r / r``, set to 0 on the axis (``r = 0``)."""
    return space.variable("DispX") * np.divide(
        1, rr, out=np.zeros_like(rr), where=rr != 0
    )
