<p align="center">
  <a href="https://3mah.github.io/fedoo-docs/">
    <img src="https://raw.githubusercontent.com/3MAH/fedoo/master/docs/_static/fedoo_logos_ss_fond.png" alt="fedoo" width="60%">
  </a>
</p>

<p align="center">
  <b>Finite elements in Python for nonlinear solids, structures and heterogeneous materials.</b>
</p>

<p align="center">
  <a href="https://3mah.github.io/fedoo-docs/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-24445c" alt="Documentation"></a>
  <a href="https://pypi.org/project/fedoo/"><img src="https://img.shields.io/pypi/v/fedoo?color=a61b29" alt="PyPI"></a>
  <a href="https://anaconda.org/set3mah/fedoo"><img src="https://img.shields.io/conda/vn/set3mah/fedoo?color=a61b29" alt="conda"></a>
  <a href="https://pypi.org/project/fedoo/"><img src="https://img.shields.io/pypi/pyversions/fedoo?color=24445c" alt="Python versions"></a>
  <a href="https://github.com/3MAH/fedoo/actions/workflows/build-and-test.yml"><img src="https://github.com/3MAH/fedoo/actions/workflows/build-and-test.yml/badge.svg" alt="Build and test"></a>
  <a href="https://github.com/3MAH/fedoo/actions/workflows/build-doc.yml"><img src="https://github.com/3MAH/fedoo/actions/workflows/build-doc.yml/badge.svg" alt="Documentation build"></a>
  <a href="https://github.com/3MAH/fedoo/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="GPL-3.0"></a>
</p>

<p align="center">
  <a href="https://3mah.github.io/fedoo-docs/stable/examples/contact/ipc_gyroid_compression_plastic.html"><img src="https://3mah.github.io/fedoo-docs/media/examples/contact/ipc_gyroid_compression_plastic.gif" alt="Crushing of an elastoplastic gyroid with self-contact" title="Crushing of an elastoplastic gyroid with self-contact" width="24%"></a>
  <a href="https://3mah.github.io/fedoo-docs/stable/examples/plasticity/plastic_bending_3d.html"><img src="https://3mah.github.io/fedoo-docs/media/examples/plasticity/plastic_bending_3d.gif" alt="Elastoplastic three-point bending" title="Elastoplastic three-point bending" width="24%"></a>
  <a href="https://3mah.github.io/fedoo-docs/stable/examples/plasticity/shear_test.html"><img src="https://3mah.github.io/fedoo-docs/media/examples/plasticity/shear_test.gif" alt="Finite-strain shear test" title="Finite-strain shear test" width="24%"></a>
  <a href="https://3mah.github.io/fedoo-docs/stable/examples/plasticity/heterogeneous_struct_nl.html"><img src="https://3mah.github.io/fedoo-docs/media/examples/plasticity/heterogeneous_struct_nl.gif" alt="Elastoplastic matrix with an inclusion at finite strain" title="Elastoplastic matrix with an inclusion at finite strain" width="24%"></a>
</p>

**fedoo** is a finite element library written in Python. A problem is a short
script: a mesh, a weak form with its constitutive law, an assembly, boundary
conditions and a solver. It is aimed at the mechanics of heterogeneous
materials, with the constitutive laws of
[simcoon](https://github.com/3MAH/simcoon) at finite strain and the
microstructures of [microgen](https://github.com/3MAH/microgen).

- **Solids at small and finite strain**: total and updated Lagrangian
  formulations, elasticity, elastoplasticity, hyperelasticity and
  viscoelasticity, with every simcoon law as a material.
- **Structures**: beams, plates and shells, laminates, cohesive elements.
- **Contact**: incremental potential contact (IPC) in 2D and 3D with
  self-contact and friction, penalty contact, rigid bodies and rigid ties.
- **Coupled problems**: thermo-mechanical coupling solved monolithically, heat
  transfer, poromechanics at finite strain.
- **Heterogeneous materials**: periodic boundary conditions, homogenized
  tangent stiffness, FE² multiscale analysis.
- **Analyses**: nonlinear statics with adaptive time stepping, implicit and
  explicit dynamics, modal analysis, linear buckling.
- **Your own equations**: write a weak form in a few lines and solve it with
  the same assemblies and solvers.
- **Results**: interactive viewer based on PyVista, compact FDH5 output
  files.

Hello, cantilever
-----------------

```python
import fedoo as fd

fd.ModelingSpace("3D")
mesh = fd.mesh.box_mesh(nx=31, ny=7, nz=7, x_max=1000, y_max=100, z_max=100)

material = fd.constitutivelaw.ElasticIsotrop(200e3, 0.3)  # E [MPa], nu
weakform = fd.weakform.StressEquilibrium(material, nlgeom=True)  # finite strain
assembly = fd.Assembly.create(weakform, mesh)

pb = fd.problem.NonLinear(assembly)
pb.bc.add("Dirichlet", "left", "Disp", 0)  # clamped end
pb.bc.add("Dirichlet", "right", "DispY", -500)  # deflection of half the length
pb.nlsolve(dt=0.2)

pb.get_results(assembly, ["Stress", "Disp"]).plot("Stress", "XX")
```

A beam is clamped at one end and bent to half its length at the other, at
finite strain. The script runs in a few seconds and plots the axial stress on
the deformed beam. The [quick start](https://3mah.github.io/fedoo-docs/stable/quick_start.html) explains each
step, and the [gallery of examples](https://3mah.github.io/fedoo-docs/stable/examples/index.html) covers the
other weak forms.

Install
-------

```bash
pip install "fedoo[all]"                          # with solver, plotting, contact and file formats
conda install -c conda-forge -c set3mah fedoo     # or with conda
```

Python 3.10 or later. `pip install fedoo` gives a minimal installation;
the [installation page](https://3mah.github.io/fedoo-docs/stable/install.html) lists the optional groups and
the sparse solvers recommended on each platform. On macOS and ARM, `fedoo[all]` includes
python-mumps, which has no PyPI wheels: install it from conda-forge first
(`conda install -c conda-forge python-mumps`), or pip will try to build it from source.

Examples
--------

Click on an image to open the example in the
[gallery](https://3mah.github.io/fedoo-docs/stable/examples/index.html) of the documentation. The images are
rendered by the documentation build.

### Solids and structures

<p>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/basic/cantilever_beam_3d_nlgeom.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_cantilever_beam_3d_nlgeom_001.png" alt="Large deflection of a cantilever beam" title="Large deflection of a cantilever beam" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/basic/i_beam_three_point_bending.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_i_beam_three_point_bending_001.png" alt="Three-point bending of an I-beam" title="Three-point bending of an I-beam" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/basic/plate_with_hole_tension.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_plate_with_hole_tension_001.png" alt="Plate with a hole in tension" title="Plate with a hole in tension" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/basic/modal_analysis.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_modal_analysis_001.png" alt="Free vibration of a clamped square plate" title="Free vibration of a clamped square plate" height="150"></a>
</p>

### Finite strain and hyperelasticity

<p>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/finite_strain/neohookean_cantilever.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_neohookean_cantilever_001.png" alt="Neo-Hookean cantilever" title="Neo-Hookean cantilever" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/finite_strain/neohookean_snap_through.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_neohookean_snap_through_001.png" alt="Snap-through of a compressed Neo-Hookean blade" title="Snap-through of a compressed Neo-Hookean blade" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/plasticity/heterogeneous_struct.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_heterogeneous_struct_001.png" alt="Matrix with a stiff inclusion" title="Matrix with a stiff inclusion" height="150"></a>
</p>

### Contact and interfaces

<p>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/contact/ipc_self_contact.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_ipc_self_contact_001.png" alt="Self-contact with the incremental potential contact method" title="Self-contact with the incremental potential contact method" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/contact/ipc_indentation_2d.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_ipc_indentation_2d_001.png" alt="Indentation by a rigid disk" title="Indentation by a rigid disk" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/contact/cohesive_dcb_3d.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_cohesive_dcb_3d_001.png" alt="Delamination of a double cantilever beam" title="Delamination of a double cantilever beam" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/boundary_conditions/rigid_tie.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_rigid_tie_001.png" alt="Rigid tie driven in rotation" title="Rigid tie driven in rotation" height="150"></a>
</p>

### Beams, plates and shells

<p>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/basic/spherical_shell_compression.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_spherical_shell_compression_001.png" alt="Compression of a ping-pong ball" title="Compression of a ping-pong ball" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/shells/laminate_cantilever.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_laminate_cantilever_001.png" alt="Laminated plate" title="Laminated plate" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/basic/lattice_beam.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_lattice_beam_001.png" alt="Lattice of beam elements" title="Lattice of beam elements" height="150"></a>
</p>

### Heterogeneous materials and homogenization

<p>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/boundary_conditions/periodic_bc_3d_gyroid_off_axis.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_periodic_bc_3d_gyroid_off_axis_001.png" alt="Periodic gyroid cell loaded off axis" title="Periodic gyroid cell loaded off axis" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/boundary_conditions/periodic_bc_composite_ply.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_periodic_bc_composite_ply_001.png" alt="Periodic cell of a woven composite ply" title="Periodic cell of a woven composite ply" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/homogenization/periodic_homogenization.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_periodic_homogenization_001.png" alt="Directional stiffness from periodic homogenization" title="Directional stiffness from periodic homogenization" height="150"></a>
</p>

### Coupled problems

<p>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/thermal/thermal_conduction_3d.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_thermal_conduction_3d_001.png" alt="Transient heat conduction in a gyroid" title="Transient heat conduction in a gyroid" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/thermal/thermomechanical_monolithic.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_thermomechanical_monolithic_001.png" alt="Thermo-mechanical coupling: heated bar" title="Thermo-mechanical coupling: heated bar" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/poromechanics/indentation_soft_tissue.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_indentation_soft_tissue_001.png" alt="Poroelastic indentation of a soft tissue" title="Poroelastic indentation of a soft tissue" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/poromechanics/terzaghi_1d.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_terzaghi_1d_001.png" alt="Terzaghi consolidation" title="Terzaghi consolidation" height="150"></a>
</p>

### Your own equations

<p>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/custom_weak_forms/navier_stokes.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_navier_stokes_001.png" alt="Navier-Stokes flow around a cylinder" title="Navier-Stokes flow around a cylinder" height="150"></a>
<a href="https://3mah.github.io/fedoo-docs/stable/examples/custom_weak_forms/recirculating_flow.html"><img src="https://3mah.github.io/fedoo-docs/stable/_images/sphx_glr_recirculating_flow_001.png" alt="Lid-driven cavity, Stokes flow" title="Lid-driven cavity, Stokes flow" height="150"></a>
</p>

Documentation
-------------

- [Stable documentation](https://3mah.github.io/fedoo-docs/stable/)
- [Beta documentation](https://3mah.github.io/fedoo-docs/beta/)
- [Development documentation](https://3mah.github.io/fedoo-docs/dev/)
- [Release notes](https://github.com/3MAH/fedoo/releases) and
  [changelog](https://github.com/3MAH/fedoo/blob/master/CHANGELOG.md)

The 3MAH ecosystem
------------------

| | |
|---|---|
| [**microgen**](https://github.com/3MAH/microgen) | Geometry and periodic meshes of microstructures |
| **fedoo** | Nonlinear finite elements and periodic homogenization |
| [**simcoon**](https://github.com/3MAH/simcoon) | Constitutive laws and mean-field micromechanics |

More on the [3MAH website](https://3mah.github.io/).

Performance
-----------

fedoo relies on numpy, on a sparse direct solver and, for the constitutive
laws, on simcoon, which is written in C++. Make sure numpy uses a fast BLAS
(MKL on Linux and Windows, Accelerate on macOS). The default number of
threads is not always the best one: set it before importing numpy.

```python
import os

n_threads = "4"
os.environ["OMP_NUM_THREADS"] = n_threads
os.environ["OPENBLAS_NUM_THREADS"] = n_threads
os.environ["MKL_NUM_THREADS"] = n_threads
os.environ["VECLIB_MAXIMUM_THREADS"] = n_threads
os.environ["NUMEXPR_NUM_THREADS"] = n_threads
```

License
-------

fedoo is distributed under the [GPL-3.0 license](https://github.com/3MAH/fedoo/blob/master/LICENSE).
