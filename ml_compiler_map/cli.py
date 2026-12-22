"""Command line: ml-compiler-map summary|validate TRACE"""

import json
from pathlib import Path
from typing import Annotated

import typer

from ml_compiler_map.report import summary as summarize
from ml_compiler_map.validate import validate as check

app = typer.Typer(help="Read ml-compiler-map traces.", no_args_is_help=True)
TraceArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="A trace JSON file.")]


def _load(trace: Path) -> dict:
    return json.loads(trace.read_text(encoding="utf-8"))


@app.command()
def summary(trace: TraceArg) -> None:
    """Print one line per level of the stack."""
    typer.echo(summarize(_load(trace)))


@app.command()
def validate(trace: TraceArg) -> None:
    """Check that every link in the trace resolves."""
    errors = check(_load(trace))
    for e in errors:
        typer.echo(e)
    typer.echo(f"{len(errors)} problems" if errors else "ok: every link resolves")
    raise typer.Exit(code=1 if errors else 0)
