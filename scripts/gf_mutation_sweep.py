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
    converted = _normalize_line_endings(destination)
    if converted:
        print(f"normalised {converted} files from CRLF to LF in the copy", flush=True)


#: Files whose anchors can carry a newline.  A checkout on a machine with
#: ``core.autocrlf=true`` writes CRLF even though the blob in git is LF, and an
#: anchor holding ``"\n"`` then matches nothing -- four mutations reported SKIP
#: for that reason alone.  The copy is normalised rather than the anchors being
#: made line-ending agnostic, so a list written once behaves the same in the
#: working tree and in an archive extracted from a commit.
LINE_ENDING_SUFFIXES = {".py", ".js", ".css", ".html", ".md", ".json", ".txt", ".toml", ".cfg"}


def _normalize_line_endings(base: Path) -> int:
    changed = 0
    for path in base.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in LINE_ENDING_SUFFIXES:
            continue
        data = path.read_bytes()
        if b"\r\n" in data:
            path.write_bytes(data.replace(b"\r\n", b"\n"))
            changed += 1
    return changed


def _relative(path: Path) -> Path:
    """The list's path, expressed under the repo root rather than absolutely."""

    resolved = Path(path)
    try:
        return resolved.resolve().relative_to(ROOT)
    except ValueError:
        return resolved


def _node_under_base(node: str, base: Path) -> str:
    """The pytest node id, resolved against the copy exactly once.

    Lists are written two ways -- ``test_x.py::test_y`` and
    ``test/scenarios/gf_quant/test_x.py::test_y`` -- and the runner used to add
    the directory prefix to both, which turned the second form into
    ``test/scenarios/gf_quant/test/scenarios/gf_quant/...``.  pytest exits 4 on a
    path that does not exist, and every such run was scored as "the test went
    red".  The candidate is used only when the file is actually there.
    """

    head, _, tail = node.partition("::")
    for candidate in (head, (TESTS / head).as_posix()):
        if (base / candidate).exists():
            return f"{candidate}::{tail}" if tail else candidate
    return node


#: pytest exits a test run as failed with 1.  2 (interrupted), 3 (internal
#: error), 4 (usage error, including a path that does not exist) and 5 (nothing
#: collected) all mean the node never ran, so a non-zero exit other than 1 is an
#: invalid check rather than a guard.
PYTEST_FAILED = 1

#: The two probes the harness runs on itself before a sweep is believed.
SELF_CHECK_WHITESPACE = (
    "self-check: a whitespace-only edit",
    Path("rdagent/scenarios/gf_quant/strategy/search/intuition_reading.py"),
    'NODE_SOURCE = "node"',
    'NODE_SOURCE  =  "node"',
    "test/scenarios/gf_quant/test_m5_viewer_cards.py"
    "::test_the_report_and_the_card_agree_on_where_the_intuition_came_from",
)
SELF_CHECK_MISSING_NODE = (
    "self-check: a node that does not exist",
    Path("rdagent/scenarios/gf_quant/strategy/search/intuition_reading.py"),
    'NODE_SOURCE = "node"',
    'NODE_SOURCE = "node"',
    "test/scenarios/gf_quant/test_m5_viewer_cards.py::test_this_node_does_not_exist",
)


def _self_check(base: Path) -> bool:
    """Prove the runner can tell a guarded test from a test that never ran."""

    label, path, old, new, node = SELF_CHECK_WHITESPACE
    verdict, status = _run_one(label, _relative(path), old, new, node, base)
    print(verdict, flush=True)
    if status != "survived":
        print(
            "self-check FAILED: a whitespace-only edit must leave the test green "
            f"(got {status})",
            flush=True,
        )
        return False

    label, path, old, new, node = SELF_CHECK_MISSING_NODE
    verdict, status = _run_one(label, _relative(path), old, new, node, base)
    print(verdict, flush=True)
    if status != "invalid":
        print("self-check FAILED: a node that cannot exist was not reported as invalid", flush=True)
        return False
    print("self-check ok: whitespace stayed green, a missing node was invalid", flush=True)
    return True


def _run_one(
    label: str,
    relative: Path,
    old: str,
    new: str,
    node: str,
    base: Path,
) -> tuple[str, str]:
    """Apply, run, restore.  Returns ``(verdict_line, status)``.

    ``status`` is ``"guarded"`` (the test went red), ``"survived"`` (it stayed
    green), ``"skipped"`` (the anchor is not in the file) or ``"invalid"`` (pytest
    never ran the node).  Only ``guarded`` is evidence, and only exit code 1
    counts: a run that never reached the test is not a passing check either way.
    """

    target = base / relative
    original = target.read_bytes()
    old_bytes = old.encode("utf-8")
    if original.count(old_bytes) != 1:
        return f"[SKIP] {label}: anchor found {original.count(old_bytes)} times in {relative.name}", "skipped"
    target.write_bytes(original.replace(old_bytes, new.encode("utf-8"), 1))
    resolved_node = _node_under_base(node, base)
    try:
        environment = dict(os.environ)
        environment.setdefault("PYTHONIOENCODING", "utf-8")
        environment.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        completed = subprocess.run(
            [
                PYTHON,
                "-m",
                "pytest",
                resolved_node,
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
        return f"[GREEN -- assertion does not guard this] {label} -> {resolved_node}", "survived"
    if completed.returncode == PYTEST_FAILED:
        return f"[red (guarded)] {label} -> {resolved_node}", "guarded"
    return (
        f"[INVALID -- pytest never ran the test (exit {completed.returncode})] {label} -> {resolved_node}",
        "invalid",
    )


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

    # The harness proves itself before it is believed.  A whitespace-only edit
    # changes nothing a test can notice, so it must come back green; a node id
    # that names no test must come back INVALID rather than red.  Without both,
    # "the test went red" would be an unverified claim about the runner.
    if not _self_check(base):
        if cleanup is not None:
            shutil.rmtree(cleanup, ignore_errors=True)
        if args.in_place:
            MARKER.unlink(missing_ok=True)
        return 3

    survived: list[str] = []
    invalid: list[str] = []
    try:
        for label, path, old, new, node in wanted:
            verdict, status = _run_one(label, _relative(path), old, new, node, base)
            print(verdict, flush=True)
            if status == "survived":
                survived.append(label)
            elif status == "invalid":
                invalid.append(label)
    finally:
        if args.in_place:
            MARKER.unlink(missing_ok=True)
        elif cleanup is not None:
            shutil.rmtree(cleanup, ignore_errors=True)

    guarded = len(wanted) - len(survived) - len(invalid)
    print()
    print(
        f"mutations run: {len(wanted)} of {len(entries)}, "
        f"guarded: {guarded}, survived: {len(survived)}, invalid: {len(invalid)}"
    )
    for label in survived:
        print(f"  survived: {label}")
    for label in invalid:
        print(f"  invalid: {label}")
    return 0 if not survived and not invalid else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
