---
name: fedoo-doc
description: >-
  Review and enforce fedoo's documentation conventions: numpy-style docstrings
  (napoleon) are the contract of every public class, method and attribute and
  are rendered by autosummary; the module docstrings of
  `fedoo/<package>/__init__.py` are the narrative Sphinx pages and their
  autosummary lists decide which classes exist for the reader; `examples/` are
  sphinx-gallery scripts; math is LaTeX (`:math:`, `.. math::`), never raw
  Unicode; every behaviour change lands in docstring + CHANGELOG (+ page or
  example when user facing); formatting is checked by the ruff-format pre-commit
  hook. Use when the user asks to review, clean up or audit docstrings,
  comments or docs/*.rst, to document a change or a PR, to add a class to the
  docs, or to check documentation coverage. Produces a read-only report grouped
  by action; applies fixes only when explicitly asked (e.g. "--fix").
---

# fedoo-doc — Python documentation & comment reviewer for fedoo

Enforce fedoo's house style for docstrings, Sphinx pages, gallery examples and
the changelog. Behaviour must not change: this is comments and docs only.
Sibling of `simcoon-doc-cpp` (same buckets, same workflow) for a Python code
base documented with Sphinx.
Complements `fedoo-code` (where a feature plugs in, engineering rules) and
`fedoo-theory` (formulation, conventions, verification plan): those two produce
planning briefs, this one checks that what landed is documented.

## Where the documentation lives (three layers)

1. **Docstrings = the contract.** `docs/conf.py` enables `sphinx.ext.autodoc`,
   `sphinx.ext.napoleon` (numpy style) and `sphinx.ext.autosummary`
   (`autosummary_generate = True`). Every public class is rendered through
   `docs/_templates/custom-class-template.rst`: class docstring, `__init__`,
   then an autosummary of **all public methods and attributes** (and
   `__call__`, `__mul__`, `__getitem__`, `__len__`). A public method or
   attribute without a docstring shows up as an empty entry on the site.
2. **Module docstrings = the narrative pages.** `docs/constitutive_law.rst`,
   `weak_form.rst`, `problem.rst`, `mesh.rst`, `assembly.rst`, `time.rst`,
   `post_processing.rst` are thin `.. automodule:: fedoo.<package>` wrappers
   with `:no-members:`: the page content is the docstring of
   `fedoo/<package>/__init__.py`, with its `.. autosummary::` blocks
   (`:toctree: generated/`, `:template: custom-class-template.rst`). **A public
   class that is not listed in an autosummary (module docstring or rst page)
   does not exist for the reader.** Hand-written pages: `overview.rst`,
   `install.rst`, `quick_start.rst`, `boundary_conditions.rst` (constraints,
   with its own autosummary lists), `heterogeneous.rst`, `user_problems.rst`.
3. **Examples = sphinx-gallery.** `examples/<folder>/*.py`, one `README.rst`
   per folder (title + two lines), files sorted by name (`FileNameSortKey`),
   every script executed by the docs CI (`build-doc.yml`, published to
   `3MAH/fedoo-docs`). The header docstring is rst: title underlined with `~`,
   what is demonstrated, `:class:` roles to the objects exercised, math with
   `.. math::`, cost and optional dependencies stated.

## Formatting and linting (what the CI enforces)

- `.pre-commit-config.yaml` runs **one hook: `ruff-format`** (astral-sh
  ruff-pre-commit `v0.4.8`). The `pre-commit` workflow runs
  `pre-commit --all-files` on every pull request and push to master.
- There is **no `ruff check`**, no `[tool.ruff]` section, no pydocstyle: the
  docstring rules below are conventions, not lint. Do not add lint config from
  this skill.
- ruff-format defaults apply: line length 88, double quotes, black-compatible
  layout. **ruff-format does not rewrap docstrings or comments**: keep them at
  88 columns by hand, and never leave a code line longer than that in an rst
  `.. code-block::` or a gallery script either.
- After any edit: `pre-commit run --files <changed files>` (the hook installs
  ruff itself; `ruff` is not in the conda env).

## Arguments / scope

Default to the **uncommitted / branch diff** when there is one, else ask.

- *(no arg)* → files changed on the current branch (`git diff --name-only
  master...HEAD` + working tree). Clean tree and no branch diff → ask for a
  scope before scanning everything.
- `diff` → same as default.
- a path, directory or glob (`fedoo/weakform`, `elastic_anisotropic`) → those
  files, plus the `__init__.py` that exposes them and the rst page wrapping it.
- `docs` → sweep `docs/*.rst` and every `fedoo/*/__init__.py` module docstring.
- `examples` → sweep the gallery headers and `README.rst` files.
- `coverage` → run the autosummary and Sphinx coverage checks (below) only.
- `all` → full sweep of `fedoo/`, `docs/`, `examples/` (large; warn first).
- `--fix` (combinable) → after reporting, apply the safe edits (buckets A and
  B), the metadata fixes and Unicode-to-LaTeX conversions, pausing on anything
  destructive. Never auto-apply bucket E.

Always read a changed source file together with the `__init__.py` that exposes
it and with `CHANGELOG.md`: a change is documented only when the three agree.

## The convention, precisely

### Docstrings (numpy style, napoleon) — target style

Real examples from this code base: `fedoo/problem/non_linear.py`
(`set_nr_criterion`, `nlsolve`), `fedoo/constraint/rigid_tie.py` (`RigidTie`),
`fedoo/weakform/stress_equilibrium.py` (`geometric_stiffness`).

```python
def nlsolve(self, dt=0.1, update_dt=True, tmax=None, ...):
    """Solve the non linear problem over time.

    Parameters
    ----------
    dt : float, default=0.1
        Initial time increment.
    update_dt : bool, default=True
        If True, the time increment may be modified during resolution:
        * decrease if the solver has not converged
        * increase if the solver has converged quickly.
    tol_nr : float, optional
        Tolerance of the Newton-Raphson algorithm. If omitted, the 'tol'
        field of the nr_parameters attribute is used (default 5e-3).
    """
```

Rules:
- One-line summary in the imperative, blank line, details. Sections
  `Parameters`, `Returns`, `Attributes`, `Notes`, `Examples`, `See Also` with
  a `----------` underline; `name : type, optional` / `default=value`.
- Public attributes documented right below their assignment (a string literal,
  as in `NonLinear.__init__` for `nr_parameters`) or in an `Attributes` section.
- Defaults, units and conventions stated. Voigt order is
  `XX, YY, ZZ, XY, XZ, YZ`; say it whenever a 6-component array is exposed.
- Multi-valued options list **every** value and what it does: `nlgeom`
  False / "UL" / "TL", `corate`, `geometric_stiffness` None / True / False,
  `tangent_mode`, `criterion`.
- Cross-references with roles: ``:py:class:`fedoo.weakform.StressEquilibrium```,
  ``:py:meth:`fedoo.problem.NonLinear.nlsolve```, ``:py:mod:`fedoo.mesh```.
  Code literals in double backticks.
- Math: inline `:math:`, display `.. math::`. A docstring holding math is a raw
  string (`r"""`) or escapes its backslashes (`\\tfrac`, as in
  `examples/03-advanced/neohookean_cantilever.py`), otherwise Python eats
  them. Tensors bold (`\boldsymbol{\sigma}`, `\mathbf{F}`), consistent with the
  neighbouring docstrings.
- Known limitations go in a `.. warning::` or `.. note::` directive
  (`ElastoPlasticity`: pedagogical law, continuum tangent), never in a bare
  comment.
- Examples in docstrings are runnable, start with `import fedoo as fd` and use
  the public API (`fd.mesh.box_mesh`, `fd.weakform.StressEquilibrium`,
  `fd.Assembly.create`, `fd.problem.NonLinear`).

### `#` comments — minimal, load-bearing only

A comment earns its place only if it explains what the code does not: a sign
or frame convention, a frozen state during an increment, a workaround for a
solver quirk, a citation. Everything that restates the docstring, the code or
a removed behaviour is noise.

### Module docstrings (`fedoo/<package>/__init__.py`)

- Title block `Name (:mod:`fedoo.package`)` with `====` over and under, then
  `.. currentmodule::`, then prose and `.. autosummary::` lists grouped by
  usage ("Solid mechanical constitutive laws", "Beam constitutive laws").
- Every class imported in the `__init__` and meant for users is in exactly one
  autosummary list; private helpers (leading underscore) are not.
- Lists go from the most common object to the most specialised.

### Sphinx pages (`docs/*.rst`) and gallery examples

- Math is LaTeX: never a raw Unicode Greek letter, subscript or superscript in
  prose, tables or docstrings (`α` → `\alpha`, `σ` → `\sigma`, `ε` →
  `\varepsilon`, `E₁` → `E_1`, `ν₁₂` → `\nu_{12}`, `R²` → `R^2`,
  `×` → `\times`, `∂` → `\partial`). One `:math:` role per symbol run.
  **Exception: code blocks and `#` comments** are code, leave them alone.
- `.. code-block:: python` blocks are complete and runnable.
- Gallery header: title (`~` underline), what is demonstrated, which classes,
  expected order of magnitude of the result, runtime kept under a minute
  (coarse mesh, few increments: see `examples/README.rst`), optional
  dependencies stated (``Requires ``ipctk`` and ``gmsh``.``). Plots use
  `show=False` or pyvista off-screen so the gallery scraper captures them.

### CHANGELOG.md (Keep a Changelog)

- Under `## [Unreleased]`: `### Added`, `### Changed`, `### Fixed`, plus
  `### Migration — ...` when an API changes meaning.
- One bullet per change, bold lead-in naming the object
  (`- **`StressEquilibrium.geometric_stiffness` now defaults to `None`, ...**`),
  then what changed and why in two or three lines, wrapped at ~80 columns.
- Any change of a default, a convention (stress measure, sign, Voigt order) or
  of results users may have saved gets a `### Changed` entry even when the
  tests stay green.

### Behaviour-change checklist

When a diff changes what a public object does, all four must be present:

1. the docstring of the object (and of the option involved);
2. the `CHANGELOG.md` entry;
3. the module docstring or rst page when the concept is user facing (new class,
   new option value, new solving method);
4. an example or a test showing the intended use when the change adds a
   feature.

## What to look for (classification buckets)

Group findings by **ACTION**, not by file:

- **A — DELETE dead code and stale comments.** Commented-out code, `print`
  debugging, comments describing removed behaviour, done TODOs. Large
  deletions are listed explicitly and confirmed before removal.
- **B — DELETE or FOLD redundant comments.** `#` comments restating the
  docstring or the code, summaries duplicated between the class and
  `__init__` docstrings, Unicode math to convert. Low risk; verify the
  docstring truly covers it first.
- **C — ADD or MOVE documentation (net-new value).** Public method or
  attribute without docstring (empty autosummary entry), class missing from
  every autosummary list, option value missing from a docstring, explanation
  living only in a comment or a commit message, missing CHANGELOG entry, rst
  page or example to update for a user-facing change.
- **D — KEEP (judgment).** Load-bearing "why this code" comments. Do not
  strip; at most trim what restates the docstring. When unsure, keep.
- **E — BUGS surfaced (DO NOT auto-edit).** Docstring contradicting the code
  (default value, parameter name, units, shape), parameter documented but
  unused or used but undocumented, autosummary entry naming a removed class,
  example or rst code block calling a renamed API, CHANGELOG describing
  something the code does not do. Report for the user to reconcile against
  the code.

## Workflow

1. **Resolve scope** and state the file list, including the paired
   `__init__.py`, rst page and CHANGELOG.
2. **Read-only sweep.** For each public object in scope check: docstring
   present and numpy style, options fully listed, math in LaTeX, cross-refs
   valid, presence in an autosummary list, CHANGELOG entry, example or page
   when user facing. Run the checks below.
3. **Report**, grouped A to E, one line per finding with `file:line` and a
   short "what". Lead with the highest value, lowest risk items. End with a
   short suggested phasing (mechanical first, net-new docs, then the bug
   reconciliations).
4. **Apply only if asked** (`--fix` or explicit go-ahead): A and B, metadata
   fixes and Unicode-to-LaTeX automatically; C with care in the house style;
   never E. Then `pre-commit run --files ...`, the checks below, and remind
   that nothing is committed or pushed (the user handles git).

## Checks

```bash
# 1. Unicode math in rst and in docstrings (lines with '#' are comments: skip)
grep -rnP '[\x{0370}-\x{03FF}\x{2080}-\x{209C}\x{2070}-\x{207F}\x{00B2}\x{00B3}\x{00B9}\x{2202}\x{00D7}]' --include='*.rst' docs/
grep -rnP '[\x{0370}-\x{03FF}\x{2080}-\x{209C}\x{2070}-\x{207F}\x{00B2}\x{00B3}\x{00B9}\x{2202}\x{00D7}]' --include='*.py' fedoo/ examples/ | grep -v '#'

# 2. Public classes of a package absent from every autosummary/autoclass entry
#    (module docstrings and docs/*.rst). Known gaps on 2026-09-18: poromechanics
#    weak forms and laws, Heterogeneous, ShellBase, RigidBody(Assembly),
#    ImplicitDynamic2, HeatCapacity, ExplicitSecondOrderIntegrator.
python - <<'EOF'
import glob, importlib, re
docs = "\n".join(open(f).read() for f in glob.glob("docs/*.rst"))
entry = re.compile(r"^\s{3,}(?:\w+\.)*(\w+)\s*$|auto(?:class|function)::\s*(?:\w+\.)*(\w+)", re.M)
listed = {a or b for a, b in entry.findall(docs)}
for name in ["constitutivelaw", "weakform", "constraint", "problem", "time", "mesh"]:
    pkg = importlib.import_module("fedoo." + name)
    listed |= {a or b for a, b in entry.findall(pkg.__doc__ or "")}
    public = {n for n in dir(pkg) if not n.startswith("_") and isinstance(getattr(pkg, n), type)
              and getattr(pkg, n).__module__.startswith("fedoo")}
    print(f"{name:16s} missing from the docs: {sorted(public - listed)}")
EOF

# 3. Formatting (the only CI lint)
pre-commit run --files $(git diff --name-only)

# 4. Sphinx (needs the doc extras: sphinx-gallery, pyvista, matplotlib,
#    pypandoc, sphinx_design, sphinx_rtd_theme; not in the conda env by default)
sphinx-build -b html -D plot_gallery=0 docs docs/build/html 2>&1 | grep -i "warning\|error" | head -40
make -C docs coverage && cat docs/build/coverage/python.txt   # undocumented objects
make -C docs html                                            # full build, runs every example
```

## Notes specific to fedoo

- Finite-strain vocabulary to keep consistent: `nlgeom` False / "UL" / "TL";
  `corate` (default `log_r`); Cauchy stress in `assembly.sv["Stress"]`, PK2 in
  `assembly.sv["PK2"]` (TL), `assembly.sv["F"]` of shape
  `(3, 3, n_gauss_points)`; native laws work on the logarithmic strain and
  return Cauchy = tau / J; `geometric_stiffness` None / True / False.
- `docs/conf.py` also loads `pyvista.ext.plot_directive`,
  `pyvista.ext.viewer_directive` and `sphinx_design`; the theme is
  `sphinx_rtd_theme` with `toc_object_entries = False` and
  `add_module_names = False` (write `fd.Assembly`, not `fedoo.core.assembly.Assembly`, in prose).
- `.claude/` is git-ignored in this repository: this skill is local to the
  clone; copy it by hand to another clone. A skill created during a session is
  only discovered at the next session start.
- Never commit, push or open a PR: the user handles the git workflow (a
  pre-commit style hook in `.claude/settings.local.json` blocks those
  commands).
