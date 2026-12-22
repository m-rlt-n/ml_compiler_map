# Code style guide

How code in this project is written. The general rules come from our Python
standards; the project rules at the end cover what is special about this
project: it records what a compiler did and draws it, so the data has to be
right.

## Contents

1. [Automated tooling](#automated-tooling)
2. [Imports and packages](#imports-and-packages)
3. [Type hints](#type-hints)
4. [Classes](#classes)
5. [Third-party tools](#third-party-tools)
6. [Error handling](#error-handling)
7. [Naming](#naming)
8. [Code organization](#code-organization)
9. [Tests](#tests)
10. [Notebooks](#notebooks)
11. [Project rules: captured, not authored](#project-rules-captured-not-authored)
12. [Viewer (HTML and JavaScript)](#viewer-html-and-javascript)
13. [Other standards](#other-standards)

## Automated tooling

Git pre-push hooks and CI run, wherever feasible:

- `ruff` formatter and linter, maximum line length 120.
- `ty` static type checker.
- [pyproject-fmt](https://github.com/tox-dev/pyproject-fmt) for a stable `pyproject.toml`.
- Standard pre-commit hooks: `trailing-whitespace`, `check-added-large-files`, `check-yaml`.

Captured traces can be large. Keep committed traces under the large-file limit
or keep them out of git.

## Imports and packages

- No relative imports. Write `from ml_compiler_map.machine import analyze_kernel`, not
  `from .machine import analyze_kernel`.
- No `__init__.py` files. Packages are implicit namespace packages, and imports
  name the module they come from.
- The command line is a console script declared in `pyproject.toml`
  (`[project.scripts]`), not `python -m` on a package.
- Imports of `torch` internals (`torch._inductor`, `torch._dynamo`) stay inside
  the functions that use them, so the rest of the package imports without them
  and a missing internal fails in one place.

## Type hints

- Every function signature has type hints, for arguments and return values.
- Use native types: `list[str]`, `dict[str, int]`, `X | None`, not `typing.List` or `Optional`.
- Hint variables only when the type is not obvious from the value.
  - Bad: `MAX_LINES: int = 120`
  - Good: `MAX_LINES = 120`
- torch internals have no stable types. Where a value comes from one, hint it
  as `Any` and say in the name what it is (`scheduler_node: Any`).

## Classes

Use data class libraries for state, and add methods as needed. In order of
preference:

1. **`attrs.frozen`**: the default. Immutable records, such as one serialized node or
   one disassembled instruction.
2. **`attrs.define`**: when the object genuinely changes during its life, such as the
   recording that hooks append to during a capture.
3. **`pydantic`**: only for validating data from outside, such as reading a trace file
   written by another version.

Do not use `dataclasses`. Avoid hand-written `__init__`: use `__attrs_post_init__`,
`@property` and `@functools.cached_property` instead.

## Third-party tools

- Use `pathlib.Path`, not `os.path` and raw strings, for file paths.
- Use `typer` (or `click`) for the command line, not `argparse`.
- Run external tools (`objdump`, `llvm-symbolizer`, compilers) with
  `subprocess.run` and a list of arguments, never a shell string, and always
  with a timeout.

## Error handling

Write `try`/`except` only when it adds clear value:

- adding context the error message lacks, or
- a retry or a fallback.

Let exceptions with clear messages propagate.

The one standing fallback in this project: **a hook into torch must never break
compilation.** A hook that fails records what went wrong in the trace's
warnings and lets compilation continue. That is the only place a broad
`except Exception` is allowed, and it always records the error, never
swallows it.

## Naming

Avoid redundant names in modules and paths:

- Bad: `ml_compiler_map.machine_code.MachineCodeAnalyzer`
- Better: `ml_compiler_map.machine.Analyzer`

Ids in traces use the level prefixes in `docs/trace-format.md` (`fx:`, `aten:`,
`ind:`, `k:` …). Do not invent new prefixes without updating that document and
the validator.

## Code organization

Arrange each module bottom-up: if `foo` uses `bar` from the same module,
define `bar` first.

## Tests

- Use `pytest`.
- Put tests beside the module they test: `ml_compiler_map/machine.py` is tested in
  `ml_compiler_map/tests/test_machine.py`.
- Test on real captures. Every capture test also asserts that `validate()`
  returns no problems.
- Parsing tests can use small text fixtures (a saved `objdump` listing, a
  saved `output_code.py`), copied from a real run, not written by hand.
- Tests that need a specific tool or platform skip with a reason, such as
  "needs GNU addr2line"; they never silently pass.

## Notebooks

Notebooks only drive a capture somewhere else, such as on Colab for GPUs.
They import from the package and hold as little code as possible: no
function definitions.

## Project rules: captured, not authored

These come first when they conflict with convenience.

1. **Every value in a trace is captured.** Each label, number or link comes from
   the compiler, a tool's output, or a computation on those. The code that
   writes it can say where it came from. Prose in the viewer lives only in the
   fixed glossary.
2. **Missing beats made up.** If a hook or tool is unavailable, the trace says
   what is missing and why. It never fills the gap with a guess or a default
   that looks like data.
3. **Observe, don't change.** Hooks wrap Inductor functions, record, and call the
   original. Config changes made for a capture (one compile thread, caches off)
   are listed in one place and written into the trace's metadata.
4. **Every link is validated.** `validate()` checks that every reference resolves.
   A check that compared nothing is a failure, not a pass: zero functions
   compared is an error.
5. **Traces are shareable.** No absolute paths from the capturing machine: the
   user's files are relative, the home directory is `~`, and the compiler cache
   is `<cache>`. A test checks this.
6. **torch internals drift.** Guard each hook on its own and record whether it was
   installed. Note in comments which torch version a hook point was read from.
7. **Words match the data.** Name things for what was measured: "instructions in
   the compiled kernel", not "instructions per thread", unless the capture
   shows it, for example with no loop around them.

## Viewer (HTML and JavaScript)

- One self-contained HTML file, with no build step, that works on desktop and phone.
- The page draws only what a trace contains, plus the fixed glossary.
- Escape all text from a trace before it goes into the page.
- The legend shows only the labels the current selection uses.
- A fold in a code listing never hides linked lines behind a "not linked" label.

## Other standards

Where they don't conflict with the above, follow
[PEP 8](https://peps.python.org/pep-0008/) and the
[Google Python style guide](https://google.github.io/styleguide/pyguide.html).
