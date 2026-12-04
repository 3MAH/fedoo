r"""
Monolithic thermo-mechanical coupling: heated bar
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A bar is clamped at its left end, kept there at 293.15 K, and its right end
is heated to 343.15 K in one second. The temperature diffuses along the bar,
which expands. Displacement and temperature are solved together: the weak
forms :py:class:`~fedoo.weakform.StressEquilibrium` and
:py:class:`~fedoo.weakform.HeatEquation` are summed and share the same
:py:class:`~fedoo.constitutivelaw.SimcoonThermoMechanical` material.

The model is described in :doc:`/thermomechanical`. SI units, plane strain,
temperatures in kelvin. Set ``nlgeom`` to ``"TL"`` or ``"UL"`` for the
finite-strain variants: the result is the same here, the strains being small.

.. note::
   This example requires simcoon.
"""

import matplotlib.pyplot as plt
import numpy as np

import fedoo as fd

###############################################################################
# Material
# --------
# ``props`` follow the layout of the thermal law of Simcoon: the density and
# the specific heat at constant stress come first, then the elastic constants
# and the expansion coefficient. The conductivity is given separately.

nlgeom = False  # or "TL", "UL"

E, nu, alpha = 70e9, 0.3, 23e-6
rho, cp, conductivity, T0 = 2700.0, 900.0, 180.0, 293.15

fd.ModelingSpace("2Dplane")
material = fd.constitutivelaw.SimcoonThermoMechanical(
    "ELISO",
    [rho, cp, E, nu, alpha],
    conductivity,
    reference_temperature=T0,
)

###############################################################################
# Coupled problem
# ---------------
# The two weak forms are summed *before* the assembly is created: they share
# the Gauss-point state of the material, hence the coupling terms. The heat
# equation is transient: its time integrator is declared on the problem. The
# initial temperature is mandatory.

L, H = 0.02, 0.004
mesh = fd.mesh.rectangle_mesh(nx=21, ny=5, x_max=L, y_max=H, elm_type="quad4")

weakform = fd.weakform.StressEquilibrium(
    material, nlgeom=nlgeom
) + fd.weakform.HeatEquation(material)
assembly = fd.Assembly.create(weakform, mesh)

pb = fd.problem.NonLinear(assembly)
pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
pb.set_dof("Temp", T0)

###############################################################################
# Boundary conditions and convergence
# -----------------------------------
# ``start_value`` gives the value of a prescribed temperature at the start of
# the analysis: without it the ramp would start from 0 K. Faces without any
# thermal condition are insulated. The ``Fields`` criterion checks the
# residual of each field against its own reactions.

left = mesh.find_nodes("X", 0)
right = mesh.find_nodes("X", L)
pb.bc.add("Dirichlet", left, "Disp", 0)
pb.bc.add("Dirichlet", left, "Temp", T0, start_value=T0)
pb.bc.add("Dirichlet", right, "Temp", T0 + 50, start_value=T0)

pb.set_nr_criterion(
    "Fields",
    fields={
        "Disp": {"atol": 1e-5, "rtol": 1e-8},
        "Temp": {"atol": 1e-6, "rtol": 1e-8},
    },
)

###############################################################################
# Solve
# -----

axis = mesh.find_nodes("Y", 0)
axis = axis[np.argsort(mesh.nodes[axis, 0])]
time, elongation, profiles = [0.0], [0.0], {}


def record(pb):
    time.append(pb.time)
    elongation.append(pb.get_disp("DispX")[right].mean())
    profiles[pb.time] = pb.get_temp()[axis].copy()


pb.nlsolve(
    dt=0.1,
    tmax=1.0,
    update_dt=False,
    print_info=0,
    callback=record,
    exec_callback_at_each_iter=True,
)

temperature = pb.get_temp()
print(f"temperature: {temperature.min():.2f} .. {temperature.max():.2f} K")
print(f"elongation: {elongation[-1]:.4g} m")

###############################################################################
# Temperature and elongation
# --------------------------
# The heat has not reached the clamped end after one second: the bar is far
# from the steady linear profile, and its elongation is still increasing.

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
x = mesh.nodes[axis, 0]
for t in sorted(profiles)[1::3]:
    ax.plot(1e3 * x, profiles[t], label=f"t = {t:.1f} s")
ax.set_xlabel("x [mm]")
ax.set_ylabel("temperature [K]")
ax.set_title("Temperature along the bar")
ax.legend()
ax.grid(True)
ax = axes[1]
ax.plot(time, 1e6 * np.array(elongation), "o-", ms=3)
ax.set_xlabel("time [s]")
ax.set_ylabel(r"elongation [$\mu$m]")
ax.set_title("Displacement of the heated end")
ax.grid(True)
fig.tight_layout()
plt.show()
