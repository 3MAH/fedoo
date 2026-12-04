# Build and test recipes (macOS arm64 dev machine)

Verify before use: environments and paths move.

## Environments

- `base` conda env is the **system** env: never install or test there. Always activate a
  named env. Working env for fedoo: `3mah` (also `fedoo_rigid` for rigid-body work; there is
  **no env named `fedoo`**, that name is only the CI env from `environment.yml`).

```bash
source /Users/ychemisky/miniconda3/etc/profile.d/conda.sh && conda activate 3mah
export KMP_DUPLICATE_LIB_OK=TRUE          # duplicate OpenMP runtime on macOS
export MPLBACKEND=Agg                     # never pop matplotlib windows on the user's screen
python -c "import fedoo; print(fedoo.__file__)"   # must print the checkout (editable install)
```

- Verified 2026-09-22: `fedoo` is an **editable** install in `3mah` pointing at the checkout,
  so tests run against the working tree. `fedoo.__version__` prints `None` and
  `pip show fedoo` says `1.0.0b1` while `pyproject.toml` says `1.0.0b2`: the editable
  metadata is stale, do not use it as evidence of what is installed.
- `simcoon` comes from the env (`site-packages`), not from the sibling checkout. To test
  against a rebuilt simcoon, follow the `simcoon-code` skill of that repo (shim +
  `DYLD_LIBRARY_PATH`).
- simcoon `umat()` with ≥ 2 gauss points hung on macOS with simcoon 1.11-1.12 (GCD × GIL);
  fixed upstream, but if a multi-GP UMAT call hangs, suspect the env before fedoo.

## Running tests

```bash
KMP_DUPLICATE_LIB_OK=TRUE pytest tests/test_<one>.py -x -q          # one file
KMP_DUPLICATE_LIB_OK=TRUE pytest tests -n auto -q                    # what the CI runs
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE pytest tests/test_x.py   # bit-reproducible A/B
```

- Let the user run the full suite and heavy tests; propose the command, do not launch it
  unasked. Heavy ones: `test_finite_strain_tangent_consistency.py` (FD over several laws),
  `test_thermal3D.py` and `test_octet.py` (real `.msh`), IPC tests (need `ipctk>=1.6`),
  the poro analytical tests (a few seconds each).
- Tests are plain functions, no conftest, no markers, no xfail. Every test creates its own
  `fd.ModelingSpace(...)` at the top; 24 files call `fd.Assembly.delete_memory()`. Optional
  dependencies: `pytest.importorskip("simcoon")`, `pytest.importorskip("ipctk")`, backend
  probes in `test_factor_reuse.py`. Files are written to `tmp_path`.
- `pytest -n auto` isolates per worker process but tests in the same worker share the
  global registries (`ModelingSpace`, named meshes/assemblies/laws): never rely on a name
  registered by another test.
- A deliberately singular direct solve (LBB failure at nu ≈ 0.5) corrupts the in-process
  MUMPS state for the following solves: never put one in a pytest module with other tests;
  in a script run it last.
- Known flaky: `test_poromech_taylor_hood.py` (near-singular undrained Q2-Q1 saddle, MUMPS
  noise), pre-existing.

## Templates to imitate

| need | file |
|---|---|
| FD check of the assembled tangent (directional, free DOFs, `err < 1e-6`) | `tests/test_finite_strain_tangent_consistency.py` (`_directional_fd_error`) and `tests/test_mean_dilatation.py` |
| symmetry of the assembled matrix (`< 1e-10`) and equivalence of two weak forms (`rtol=1e-10`) | `tests/test_mean_dilatation.py`, `tests/test_stress_equilibrium_bbar.py` |
| analytical series reference | `tests/test_poromech_terzaghi_analytical.py`, `tests/test_poromech_mandel_analytical.py` |
| golden scalar regression on a real mesh | `tests/test_octet.py`, `tests/test_platewithhol.py` |
| parametrized table over element types | `tests/test_gausspoint_extrapolation.py` |
| backend-conditional skips and monkeypatched solver modules | `tests/test_factor_reuse.py` |
| rollback / restart protection | `tests/test_rigid_tie_rollback.py`, `tests/test_time_integrator_restart_state.py` |
| energy conservation in dynamics | `tests/test_explicit_dynamic_energy.py` |

## Formatting, docs, CI

```bash
pre-commit run --files $(git diff --name-only)      # ruff-format is the only hook
sphinx-build -b html -D plot_gallery=0 docs docs/build/html 2>&1 | grep -iE "warning|error"
```

- CI: `build-and-test.yml` (ubuntu, conda env from `environment.yml`, `pip install .`,
  `pytest tests -n auto`), `build-doc.yml` (runs **every** example in a folder that has a
  `README.rst`, publishes to `3MAH/fedoo-docs`), `pre-commit.yml`. Packaging workflows are
  manual. Keep the CI multithreaded: robustness to floating-point noise is the goal.
- `environment.yml` installs pypardiso, scikit-umfpack **and** python-mumps together on CI
  (the selector comments are inert), so `USE_PYPARDISO` wins there; the mumps path is only
  exercised locally on arm64.
- Gallery examples headless: `pyvista.OFF_SCREEN = True`, `pyvista.BUILDING_GALLERY = True`,
  `fedoo.core.dataset.USE_PYVISTA_QT = False` (as `docs/conf.py`). To truncate an example,
  remove only explicit `res.plot(` / `.show(` calls, never a generic `.plot(` pattern.
- Example runtime under a minute (coarse mesh, few increments); optional dependencies stated
  in the header; never run `examples/contact` or gyroid meshes without permission.

## Benchmarks for driver changes (scratchpad scripts, single-threaded)

- Tube compression (`examples/03-advanced/tube_compression.py` without pyvista, ~65 s):
  reference natural line search 135 increments / 3 cuts / 914 NR iterations.
- Cantilever force (`examples/03-advanced/neohookean_cantilever_force.py` without plots,
  ~170 s): 45.59 mm tip, 0 cuts, 569 NR.
  Re-measure before trusting these numbers: they date from 2026-09-04.
