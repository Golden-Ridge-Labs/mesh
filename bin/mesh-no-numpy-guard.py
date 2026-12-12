#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PreToolUse and launch checks for NumPy, Torch dtypes and tensor operations."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("_mesh_no_numpy_guard", _ROOT / "compiler/mesh_compiler/no_numpy_guard.py")
guard = sys.modules.get(_SPEC.name)
if guard is None:
    guard = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(guard)


def _hook(payload: dict) -> list[tuple[str, str]]:
    name = payload.get("tool_name")
    data = payload.get("tool_input") or {}
    if name in ("Bash", "run_command"):
        return guard.lint_shell_command(data.get("command") or data.get("CommandLine") or "")
    if name not in ("Write", "Edit", "MultiEdit", "write_file", "edit_file"):
        return []
    path = data.get("file_path") or data.get("path") or data.get("Path") or "<edited>"
    if Path(path).name in guard._SELF_GUARD_BASENAMES:
        return []
    hits = []
    for edit in [data, *(data.get("edits") or data.get("Edits") or [])]:
        for key in ("content", "Content", "new_string", "Replacement"):
            text = edit.get(key)
            if not isinstance(text, str) or not text:
                continue
            if path.endswith(".py"):
                lint = guard.lint_inline_python if key in ("new_string", "Replacement") else guard.lint_mesh_source
                hits.extend((rule, f"{path}:{line}:{col} {msg}") for line, col, rule, msg in lint(text))
            else:
                hits.extend(guard.lint_shell_command(text))
    return hits


def main(argv: list[str]) -> int:
    mode, *args = argv or [""]
    if mode in ("--hook", "--match"):
        if mode == "--hook":
            hits = _hook(json.loads(sys.stdin.read().strip() or "{}"))
        else:
            hits = guard.lint_shell_command(" ".join(args))
        for rule, detail in hits:
            print(f"BLOCKED by mesh guard [{rule}] {detail}", file=sys.stderr)
        return 2 * bool(hits) if mode == "--hook" else int(not hits)
    if mode in ("--check", "--check-argv"):
        if mode == "--check":
            findings = guard.lint_mesh_paths(args or [_ROOT / "compiler"])
        else:
            findings = guard.lint_python_argv(args)
        for fn, line, col, rule, detail in findings:
            print(f"{fn}:{line}:{col} [{rule}] {detail}", file=sys.stderr)
        if findings:
            print(f"mesh-no-numpy-guard: {len(findings)} violation(s) found.", file=sys.stderr)
        return int(bool(findings))
    print("usage: mesh-no-numpy-guard.py --hook | --match command | --check paths... | --check-argv args...", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
