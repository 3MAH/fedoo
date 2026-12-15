Installation
=================================

This documentation covers Fedoo |fedoo_version|. It requires Python
|python_requirement|.

Install the published release from `PyPI <https://pypi.org/project/fedoo/>`_:

.. code-block:: console

    $ pip install fedoo

Pip installs the required packages automatically: |core_requirements|.
`Simcoon <https://simcoon.readthedocs.io/en/latest/>`_ provides nonlinear
material models, including finite-strain models.

A Conda package is also available from the
`set3mah channel <https://anaconda.org/set3mah/fedoo>`_:

.. code-block:: console

    $ conda install -c conda-forge -c set3mah fedoo

Check the channel's available versions when you need a specific release.
You can also run the pip command from an activated Conda environment.


Full pip install
----------------

It is also possible to install fedoo with all recommended dependencies
(sparse solver, plotting, IPC contact) in one line:

.. code-block:: none

    $ pip install "fedoo[all]"

This installs the following optional groups: ``solver``, ``plot``,
``test``, ``ipc``, ``io`` and ``zstd``. Zstandard compression for FDH5 can
also be installed separately with ``pip install "fedoo[zstd]"``; both writers
and readers need the optional ``hdf5plugin`` package.

``pyvistaqt``, which is required for the viewer, is not included in the all
group. This allows you to choose your preferred Qt binding (``pyqt5``,
``pyqt6`` or ``pyside6``). We recommend installing only one of these to avoid
potential library conflicts.

To enable the viewer, you can install the dependencies explicitly:

.. code-block:: none

    $ pip install "fedoo[all]" pyvistaqt pyqt5

Alternatively, use the ``gui`` install group that includes ``pyvistaqt``
and ``pyside6``:

.. code-block:: none

    $ pip install "fedoo[all,gui]"


Individual optional groups
--------------------------

You can also install optional groups individually:

.. code-block:: none

    $ pip install "fedoo[solver]"   # platform-specific sparse solver
    $ pip install "fedoo[plot]"     # Matplotlib and PyVista
    $ pip install "fedoo[ipc]"      # IPC contact (ipctk)
    $ pip install "fedoo[io]"       # optional mesh I/O (meshlane)
    $ pip install "fedoo[zstd]"     # Zstandard compression for FDH5
    $ pip install "fedoo[plot,gui]" # interactive Qt viewer


Sparse solvers
--------------

Fedoo's default direct solver tries pypardiso, python-mumps, and petsc4py
in that order. If none are available, it uses SciPy's sparse direct solver.

    * `PyPardiso <https://pypi.org/project/pypardiso/>`_
      provides the PARDISO solver on x86-64 Windows and Linux.

    * `python-mumps <https://pypi.org/project/python-mumps/>`_
      standalone Python bindings for the MUMPS direct solver. Recommended
      on macOS and arm64 (ARM Linux), where pypardiso is not available
      (``fedoo[solver]`` and ``fedoo[all]`` install it there), and as a
      lighter alternative to PETSc when only direct solving is needed.
      PyPI has no wheels for these platforms, so pip builds it from source,
      which needs a C compiler and a system MUMPS. Install it from
      conda-forge first (see the note below): pip then uses that package.

    * `Petsc4Py <https://pypi.org/project/petsc4py/>`_
      mainly compatible with linux or macos including the MUMPS solver.
      Use this if you need PETSc's iterative solvers or MPI parallelism.

    * `Scikit-umfpack <https://scikit-umfpack.github.io/scikit-umfpack/>`_
      optional UMFPACK backend for SciPy's sparse solver. Install it
      separately if you want to use that backend.

.. note::

    On macOS, prefer ``conda install -c
    conda-forge python-mumps`` over ``pip install python-mumps``: the
    PyPI sdist requires a system MUMPS lib via pkg-config, while the
    conda-forge package bundles ``mumps-seq`` directly. Pin the BLAS
    variant to Accelerate at the same time to route the dense block
    kernels through Apple's vecLib::

        $ conda install -c conda-forge "libblas=*=*accelerate" python-mumps

    On Linux and Windows x86_64 (Intel or AMD), prefer the MKL variant,
    with pypardiso, which then shares the same MKL::

        $ conda install -c conda-forge "libblas=*=*mkl" pypardiso

    On arm64 Linux, use the OpenBLAS variant::

        $ conda install -c conda-forge "libblas=*=*openblas" python-mumps

    You can verify which BLAS got linked with::

        $ python -c "import numpy; numpy.show_config()"
        $ otool -L $(python -c 'import numpy.linalg._umath_linalg as m; print(m.__file__)')   # macOS
        $ ldd  $(python -c 'import numpy.linalg._umath_linalg as m; print(m.__file__)')      # Linux
