"""Run a mutation list against a throwaway copy of the working tree.

Why a copy: a mutation is applied by rewriting a file, and the restore lives in a
``finally``.  A ``finally`` does not run when the process is killed -- a shutdown,
a stopped background task, an out-of-memory kill -- and then the next test run
measures mutated code and reports it as the product's behaviour.  That happened
once: ``critique.py`` kept a live mutation and ``engine.py`` kept a rewrite, and a
round of numbers had to be thrown away.

So the default is to run the sweep against ``<tmp>/gf_mutation_copy``, built from
the working tree once per invocation.  Whatever happens to the sweep, the real
tree is untouched.  ``--in-place`` still exists for the case where a mutation has
to be checked with the exact files a reviewer will see; it writes a marker file
first and refuses to start while one is present, because that marker is the only
thing that can tell a later run "the tree may be mutated right now".

The mutation list is not defined here.  Each list is a Python file exposing
``MUTATIONS`` as ``(label, path, old, new, test_node)`` tuples; the paths in it are
resolved under whichever root this script runs against, so the same list works in
both modes.

Usage:
    python scripts/gf_mutation_sweep.py                       # every list found in temp/
    python scripts/gf_mutation_sweep.py --only coverage       # labels containing "coverage"
    python scripts/gf_mutation_sweep.py --list temp/_m3_mutations.py
    python scripts/gf_mutation_sweep.py --in-place            # guarded, see above
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PYTHON = r"D:\python_envs\gf_agent\Scripts\python.exe"
MARKER = ROOT / ".mutation-in-progress"
TESTS = Path("test") / "scenarios" / "gf_quant"
DEFAULT_LISTS = ("scripts/mutations",)

SKIP_DIRS = {
    ".git",
    "temp",
    "__pycache__",
    "node_modules",
    ".venv",
    "git_ignore_folder",
    ".pytest_cache",
}


def _load_list(path: Path) -> list[tuple[str, Path, str, str, str]]:
    spec = importlib.util.spec_from_file_location(f"mutation_list_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load mutation list {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(getattr(module, "MUTATIONS", []))


def _copy_tree(destination: Path) -> None:
    """Copy what a test run needs, and nothing that would make the copy slow."""

    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(ROOT, destination, ignore=shutil.ignore_patterns(*SKIP_DIRS, "*.pyc"))


def _relative(path: Path) -> Path:
    """The list's path, expressed under the repo root rather than absolutely."""

    resolved = Path(path)
    try:
        return resolved.resolve().relative_to(ROOT)
    except ValueError:
        return resolved


def _run_one(
    label: str,
    relative: Path,
    old: str,
    new: str,
    node: str,
    base: Path,
) -> tuple[str, bool]:
    """Apply, run, restore.  Returns ``(verdict, survived)``."""

    target = base / relative
    original = target.read_bytes()
    old_bytes = old.encode("utf-8")
    if original.count(old_bytes) != 1:
        return f"[SKIP] {label}: anchor found {original.count(old_bytes)} times in {relative.name}", True
    target.write_bytes(original.replace(old_bytes, new.encode("utf-8"), 1))
    try:
        environment = dict(os.environ)
        environment.setdefault("PYTHONIOENCODING", "utf-8")
        environment.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        completed = subprocess.run(
            [
                PYTHON,
                "-m",
                "pytest",
                str(TESTS / node),
                "-q",
                "--no-header",
                "-p",
                "no:cacheprovider",
            ],
            cwd=str(base),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
        )
    finally:
        target.write_bytes(original)
    if completed.returncode == 0:
        return f"[GREEN -- assertion does not guard this] {label} -> {node}", True
    return f"[red (guarded)] {label} -> {node}", False


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="append", default=[], help="mutation list file (repeatable)")
    parser.add_argument("--only", default="", help="run only labels containing this text")
    parser.add_argument("--in-place", action="store_true", help="run against the working tree (guarded)")
    args = parser.parse_args(argv)

    lists = [Path(item) for item in args.list] or [ROOT / name for name in DEFAULT_LISTS if (ROOT / name).exists()]
    if not lists:
        print("no mutation list found; pass --list")
        return 2
    # A directory means every list in it, sorted, so the repository's lists are
    # found without naming each one here -- a new file is picked up by existing.
    expanded: list[Path] = []
    for path in lists:
        candidate = Path(path)
        if candidate.is_dir():
            expanded.extend(sorted(child for child in candidate.glob("*.py") if child.is_file()))
        else:
            expanded.append(candidate)
    entries: list[tuple[str, Path, str, str, str]] = []
    for path in expanded:
        if not path.exists():
            print(f"missing list: {path}")
            return 2
        entries.extend(_load_list(path))
    wanted = [item for item in entries if not args.only or args.only in item[0]]
    if not wanted:
        print("no mutation matched")
        return 2

    if args.in_place:
        if MARKER.exists():
            print(
                f"{MARKER.name} is present: a previous in-place sweep may have been killed with a "
                "mutation applied. Restore the files with `git checkout -- <paths>`, then delete the marker."
            )
            return 2
        MARKER.write_text("in-place mutation sweep running\n", encoding="utf-8")
        base = ROOT
        cleanup = None
    else:
        cleanup = Path(tempfile.mkdtemp(prefix="gf_mutation_copy_"))
        print(f"copy: {cleanup}")
        _copy_tree(cleanup)
        base = cleanup

    survived: list[str] = []
    try:
        for label, path, old, new, node in wanted:
            verdict, lost = _run_one(label, _relative(path), old, new, node, base)
            print(verdict, flush=True)
            if lost:
                survived.append(label)
    finally:
        if args.in_place:
            MARKER.unlink(missing_ok=True)
        elif cleanup is not None:
            shutil.rmtree(cleanup, ignore_errors=True)

    print()
    print(f"mutations run: {len(wanted)} of {len(entries)}, survived: {len(survived)}")
    for label in survived:
        print(f"  survived: {label}")
    return 0 if not survived else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
