# fedoo — instructions for AI coding agents

This file is tool-agnostic (Codex, Claude Code, Cursor, Gemini CLI, Copilot…).
`CLAUDE.md` only imports it.

## Project

fedoo is a Python finite element library (`import fedoo as fd`): weak forms, elements,
constitutive laws (native or simcoon UMATs), constraints and contact, linear/nonlinear and
dynamic problems, homogenization.

- `fedoo/core/`: modeling space, assembly, weak-form base, problem base and solver wiring.
- `fedoo/weakform/`, `fedoo/constitutivelaw/`, `fedoo/lib_elements/`, `fedoo/constraint/`,
  `fedoo/problem/`, `fedoo/time/`, `fedoo/homogen/`, `fedoo/mesh/`, `fedoo/util/`.
- `tests/`: plain pytest. `docs/`: Sphinx (module docstrings are the narrative pages).
  `examples/`: sphinx-gallery scripts.

The full code map and engineering rules are in the `fedoo-code` skill.

## Skills

Project skills live in `.agents/skills/` (`.claude/skills` is a symlink to it).
Load the matching skill before starting the work:

| Skill | Use it |
|---|---|
| `fedoo-theory` | before planning a new weak form, element formulation, coupling, time integrator or constraint: strong/weak forms in fedoo conventions, linearization, symmetry, verification plan |
| `fedoo-code` | before implementing a feature (weak form, law or UMAT callback, element, constraint, solver or NR driver, integrator, mesh/IO, homogenization), or to review a plan/diff against the architecture rules |
| `fedoo-doc` | to review or fix docstrings, comments, `docs/*.rst`, examples and the CHANGELOG |

For the material law itself, see the `simcoon-theory` skill of the simcoon repository.

## Build and test

Full recipes and known traps: `.agents/skills/fedoo-code/references/build-and-test.md`.

- Use the conda env `3mah` (fedoo is an editable install there). Never install or test in
  `base`. Export `KMP_DUPLICATE_LIB_OK=TRUE` and `MPLBACKEND=Agg`.
- One file: `pytest tests/test_<one>.py -x -q`. What the CI runs: `pytest tests -n auto -q`.
- Do not launch the full suite or heavy tests unasked: propose the command.

## Documentation conventions

- Numpy-style docstrings (napoleon) are the contract of every public class, method and
  attribute. Module docstrings of `fedoo/<package>/__init__.py` are the Sphinx pages.
- Math is LaTeX (`:math:`, `.. math::`), never raw Unicode Greek letters or exponents.
- Every behaviour change goes in the docstring and the `CHANGELOG.md`, plus a page or
  example when user facing. Formatting is enforced by the ruff-format pre-commit hook.

## Git

- Never commit without asking. Never push, and never create, comment on, edit, merge or
  close a pull request: the maintainer does it.
- No AI attribution anywhere (no `Co-Authored-By` line for an AI, no "Generated with…").
- `.claude/settings.local.json` and other local agent state are not versioned.
