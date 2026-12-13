# SPDX-License-Identifier: Apache-2.0
"""Interpreter-level and static AST guard forbidding `numpy` in `mesh` and `metal-microbench`."""

from __future__ import annotations

import ast
import builtins
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import re
import shlex
import sys
import textwrap
import threading
from typing import Any, Iterable

_GUARD_LOCK = threading.RLock()
_GUARD_INSTALLED = False
_ORIG_IMPORT: Any = None
_ORIG_MODULE = importlib.import_module
_META_FINDER: Any = None

_PROTECTED_PATH_MARKERS = ("/mesh/", "/dox/mesh/", "/metal-microbench/", "/sillytavern-fork/")
_PROTECTED_ROOT_SUFFIXES = ("/mesh", "/dox/mesh", "/metal-microbench", "/sillytavern-fork")
_EXEMPT_LIBRARY_MARKERS = ("/site-packages/", "/dist-packages/", "/lib/python3.", "/Library/Frameworks/Python.framework/", "/opt/homebrew/Cellar/python", "<frozen ")
_SELF_GUARD_BASENAMES = frozenset({"no_numpy_guard.py", "mesh-no-numpy-guard.py", "dtype_lint.py", "eager_guard.py", "sitecustomize.py", "mesh-shell-guard.sh"})


class NumpyForbiddenError(ImportError):
    """Raised whenever code in `mesh` or `metal-microbench` attempts to import or use `numpy`."""


def _normalize_path(raw: str) -> str:
    if not raw or raw.startswith("<"):
        return raw
    try:
        return os.path.realpath(raw).replace("\\", "/")
    except OSError:
        return raw.replace("\\", "/")


def _path_in_protected_namespace(path: str) -> bool:
    if not path:
        return False
    norm = _normalize_path(path)
    return any(m in norm for m in _PROTECTED_PATH_MARKERS) or any(norm.endswith(s) for s in _PROTECTED_ROOT_SUFFIXES)


def _is_exempt_third_party(filename: str) -> bool:
    if not filename:
        return False
    norm = filename.replace("\\", "/")
    return norm.startswith("<frozen ") or any(m in norm for m in _EXEMPT_LIBRARY_MARKERS)


def _cwd_in_protected_namespace() -> bool:
    try:
        return _path_in_protected_namespace(os.getcwd())
    except OSError:
        return False


def _is_numpy_name(name: str) -> bool:
    return name == "numpy" or name.startswith("numpy.")


def _active_finder(owner: dict[str, Any]) -> Any:
    finder = owner.get("_META_FINDER")
    if (owner.get("_GUARD_INSTALLED") and finder in sys.meta_path
            and getattr(getattr(finder, "find_spec", None), "__globals__", None) is owner):
        return finder
    return None


def _find_caller_frame_info() -> tuple[str, bool]:
    enforce = os.environ.get("MESH_NO_NUMPY_ENFORCE") == "1"
    try:
        frame: Any = sys._getframe(2)
    except ValueError:
        return ("<unknown>", enforce or _cwd_in_protected_namespace())
    first_non_internal = ""
    while frame is not None:
        fn = frame.f_code.co_filename or ""
        norm_fn = fn.replace("\\", "/")
        # A site hook may wrap the import before the staged find_spec sees it.
        owner = frame.f_globals
        registered_hook = (frame.f_code is getattr(owner.get("_guarded_import"), "__code__", None)
                           and _active_finder(owner) is not None)
        if (registered_hook or fn == __file__ or fn.startswith("<frozen importlib")
                or "/importlib/" in norm_fn or norm_fn.endswith("/importlib/__init__.py")):
            frame = frame.f_back
            continue
        if enforce:
            return fn, not any(part in norm_fn for part in ("/site-packages/", "/dist-packages/"))
        if not first_non_internal:
            first_non_internal = fn
            if _is_exempt_third_party(fn):
                return (fn, False)
            if _path_in_protected_namespace(fn):
                return (fn, True)
            if fn in ("<string>", "<stdin>", "<module>", "") or fn.startswith(("/tmp/", "/private/tmp/")):
                if _cwd_in_protected_namespace() or _path_in_protected_namespace(sys.argv[0] if sys.argv else ""):
                    return (fn, True)
        elif _path_in_protected_namespace(fn):
            return (first_non_internal or fn, True)
        frame = frame.f_back
    return (first_non_internal or ("<cwd>" if _cwd_in_protected_namespace() else "<unknown>"), enforce or _cwd_in_protected_namespace())


def _format_error(target: str, caller: str) -> str:
    return (
        f"[mesh/metal-microbench NO-NUMPY GUARD] Forbidden `{target}` from `{caller}`. "
        "`numpy` is prohibited across `mesh` and `metal-microbench`; use DLPack or native C/Metal/RDMA / stdlib."
    )


class _NoNumpyMetaPathFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if _is_numpy_name(fullname):
            caller, block = _find_caller_frame_info()
            if block:
                raise NumpyForbiddenError(_format_error(f"import {fullname}", caller))
        return None


def _guarded_import(name: str, globals: dict[str, Any] | None = None, locals: Any = None, fromlist: tuple[str, ...] = (), level: int = 0) -> Any:
    if level == 0 and _is_numpy_name(name):
        caller = str(globals.get("__file__", "") or "") if isinstance(globals, dict) else ""
        if os.environ.get("MESH_NO_NUMPY_ENFORCE") == "1" or not _is_exempt_third_party(caller):
            stack_caller, block = _find_caller_frame_info()
            if block or (not _is_exempt_third_party(caller) and _path_in_protected_namespace(caller)):
                raise NumpyForbiddenError(_format_error(f"import {name}", caller or stack_caller))
    assert _ORIG_IMPORT is not None
    return _ORIG_IMPORT(name, globals, locals, fromlist, level)


def _guarded_import_module(name: str, package: str | None = None) -> Any:
    if _is_numpy_name(name):
        caller, block = _find_caller_frame_info()
        if block:
            raise NumpyForbiddenError(_format_error(f"import {name}", caller))
    return _ORIG_MODULE(name, package)


def install_no_numpy_guard() -> bool:
    """Guard normal and dynamic imports, including hits in sys.modules."""
    global _GUARD_INSTALLED, _ORIG_IMPORT, _META_FINDER
    with _GUARD_LOCK:
        if _GUARD_INSTALLED:
            return False
        # A site .pth and a staged checkout can load this file under different names.
        # Stacking the hooks makes one see the other as the caller of library imports.
        active = getattr(builtins.__import__, "__globals__", {})
        finder = _active_finder(active)
        if (finder is not None
                and active.get("_guarded_import") is builtins.__import__
                and active.get("_guarded_import_module") is importlib.import_module
                and active.get("_PROTECTED_PATH_MARKERS") == _PROTECTED_PATH_MARKERS
                and active.get("_PROTECTED_ROOT_SUFFIXES") == _PROTECTED_ROOT_SUFFIXES
                and active.get("_EXEMPT_LIBRARY_MARKERS") == _EXEMPT_LIBRARY_MARKERS):
            _META_FINDER = finder
            _GUARD_INSTALLED = True
            return False
        _META_FINDER = _NoNumpyMetaPathFinder()
        sys.meta_path.insert(0, _META_FINDER)
        _ORIG_IMPORT = builtins.__import__
        builtins.__import__ = _guarded_import
        importlib.import_module = _guarded_import_module
        _GUARD_INSTALLED = True
        return True


_DTYPES = frozenset("""
float64 double float32 float float16 half bfloat16 cfloat cdouble chalf complex32 complex64 complex128
int8 uint8 int16 short int32 int int64 long bool qint8 quint8 qint32 float8_e4m3fn float8_e5m2
float8_e4m3fnuz float8_e5m2fnuz float8_e8m0fnu uint16 uint32 uint64 bits8 bits16 byte char
quint4x2 quint2x4 float4_e2m1fn_x2 bits1x8 bits2x4 bits4x2 bit bcomplex32
int1 int2 int3 int4 int5 int6 int7 uint1 uint2 uint3 uint4 uint5 uint6 uint7
""".split())
_BRIDGES = {"numpy", "from_numpy", "asnumpy"}
_ARCHIVE = {"savez", "savez_compressed"}
_TENSOR = _BRIDGES | set("""
tolist cpu double float half bfloat16 item clone copy_ contiguous detach to type type_as
byte char short int long bool cuda mps pin_memory share_memory_
""".split())
_DTYPE_RULE = "forbidden_torch_dtype_decl"
_TENSOR_RULE = "forbidden_tensor_materialize_cast"
_DYNAMIC = {"__import__", "import_module", "find_spec"}
_SHELL = {".sh", ".bash", ".zsh"}
Finding = tuple[int, int, str, str]
Report = tuple[str, int, int, str, str]


def _attribute_rules(attr: str, torch: bool, called: bool) -> Iterable[str]:
    if torch and attr in _DTYPES:
        yield _DTYPE_RULE
    elif attr in _TENSOR:
        yield _TENSOR_RULE
    if called and attr in _BRIDGES:
        yield "forbidden_numpy_bridge"
    if called and attr in _ARCHIVE:
        yield "forbidden_numpy_npz_io"


def lint_mesh_source(source: str, filename: str = "<string>") -> list[Finding]:
    if Path(filename).name in _SELF_GUARD_BASENAMES:
        return []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return _fragments(source)
    torch = {"torch"}
    dynamic = _DYNAMIC.copy()
    numpy = {"numpy"}
    calls = set()
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch":
                    torch.add(alias.asname or "torch")
                if _is_numpy_name(alias.name):
                    numpy.add(alias.asname or alias.name.split(".")[0])
                    out.append((node.lineno, node.col_offset, "forbidden_numpy_import", f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            if _is_numpy_name(node.module or ""):
                out.append((node.lineno, node.col_offset, "forbidden_numpy_import", f"from {node.module} import"))
            for alias in node.names:
                if node.module == "torch" and alias.name in _DTYPES:
                    pos = getattr(alias, "lineno", node.lineno), getattr(alias, "col_offset", node.col_offset)
                    out.append((*pos, _DTYPE_RULE, f"from torch import {alias.name}"))
                if node.module in ("importlib", "importlib.util", "builtins") and alias.name in _DYNAMIC:
                    dynamic.add(alias.asname or alias.name)
        elif isinstance(node, ast.Call):
            calls.add(node.func)
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "dtype":
            out.append((node.lineno, node.col_offset, _DTYPE_RULE, "dtype="))
        elif isinstance(node, ast.Attribute):
            base = node.value.id if isinstance(node.value, ast.Name) else None
            col = node.end_col_offset - len(node.attr)
            for rule in _attribute_rules(node.attr, base in torch, node in calls):
                out.append((node.end_lineno, col, rule, f".{node.attr}"))
            if node in calls and base in numpy and node.attr not in _ARCHIVE | _BRIDGES:
                out.append((node.end_lineno, col, "forbidden_numpy_call", f"{base}.{node.attr}"))
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in dynamic:
                arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _is_numpy_name(arg.value):
                    out.append((node.lineno, node.col_offset, "forbidden_numpy_dynamic_import", f"{name}({arg.value!r})"))
    return sorted(out)


_PATTERNS = {
    "forbidden_numpy_import": r"\b(?:import\s+numpy\b|from\s+numpy[.\w]*\s+import\b)",
    "forbidden_numpy_dynamic_import": r"""\b(?:__import__|import_module|find_spec)\s*\(\s*['"]numpy\b""",
    "forbidden_numpy_install": r"\b(?:pip[\d.]*|uv)\b[^;|&\n]*\bnumpy\b",
    _DTYPE_RULE: r"\bdtype\s*=(?!=)",
}
_ATTR = re.compile(r"(?:(\w+)\s*)?\.\s*(\w+)\b(\s*\()?")


def _fragments(source: str) -> list[Finding]:
    out = []
    torch = {"torch", *re.findall(r"\bimport\s+torch\s+as\s+(\w+)", source)}
    for line, text in enumerate(source.splitlines(), 1):
        text = re.sub(r"\bsysctl\s+(?:-\w+\s+)*[\w.]+", lambda m: " " * len(m[0]), text)
        for rule, pattern in _PATTERNS.items():
            for match in re.finditer(pattern, text):
                out.append((line, match.start(), rule, match.group()))
        for match in _ATTR.finditer(text):
            base, attr, call = match.groups()
            for rule in _attribute_rules(attr, base in torch, bool(call)):
                out.append((line, match.start(2), rule, f".{attr}"))
        for match in re.finditer(r"\bfrom\s+torch\s+import\s+([^;]+)", text):
            for dtype in re.finditer(r"\w+", match[1]):
                if dtype.group() in _DTYPES:
                    out.append((line, match.start(1) + dtype.start(), _DTYPE_RULE, dtype.group()))
    return sorted(out)


def lint_inline_python(source: str) -> list[Finding]:
    hits = lint_mesh_source(source)
    positions = {(line, col) for line, col, rule, _ in hits if rule == _DTYPE_RULE}
    for line, text in enumerate(source.splitlines(), 1):
        for match in re.finditer(_PATTERNS[_DTYPE_RULE], text):
            if (line, match.start()) not in positions:
                hits.append((line, match.start(), _DTYPE_RULE, match.group()))
    return sorted(hits)


def _python_target(args: list[str]) -> tuple[str, str]:
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg == "--":
            return "file", args[i] if i < len(args) else ""
        if arg in ("-W", "-X", "--check-hash-based-pycs"):
            i += 1
        elif arg == "-" or not arg.startswith("-"):
            return "file", arg
        elif match := re.match(r"^-[bBdEiIOPqRsSuvVx]*([cm])(.*)$", arg, re.S):
            return match[1], match[2] or (args[i] if i < len(args) else "")
    return "", ""


def lint_python_argv(args: list[str]) -> list[Report]:
    kind, value = _python_target(args)
    if kind == "c":
        return [("-c", *hit) for hit in lint_inline_python(value)]
    if kind == "file" and value.endswith(".py") and Path(value).is_file():
        return lint_mesh_paths([value])
    if kind == "m" and _is_numpy_name(value):
        return [("-m", 1, 0, "forbidden_numpy_import", value)]
    if kind == "m" and value in ("pip", "uv"):
        return [("-m", *hit) for hit in _fragments(" ".join(args))]
    return []


_HEREDOC = re.compile(r"""(?<!<)<<(-?)[ \t]*['"]?(\w+)['"]?[^\n]*\n(.*?)^\t*\2[ \t]*$""", re.M | re.S)
_SEGMENTS = re.compile(r"""(?:[^'"\\;|&\n#]|\\.|'[^']*'|"(?:[^"\\]|\\.)*")+|#[^\n]*""", re.S)
_PYTHON = re.compile(r"python(?:[23](?:\.\d+)?)?")
_READ_ONLY = {"grep", "rg", "ag", "ack", "ls", "cat", "head", "tail"}


def _shell_reports(command: str, filename: str, cwd: Path, seen: set[Path]) -> list[Report]:
    out = []

    def inline(source: str, line: int, python: bool = False) -> None:
        hits = lint_inline_python(source) if python else _fragments(source)
        out.extend((filename, line + ln - 1, col, rule, msg) for ln, col, rule, msg in hits)

    def shell(body: str, line: int) -> None:
        nested = _shell_reports(body, filename, cwd, seen)
        out.extend((fn, ln + line - 1 if fn == filename else ln, col, rule, msg)
                   for fn, ln, col, rule, msg in nested)

    def heredoc(match: re.Match) -> str:
        body = textwrap.dedent(match[3]) if match[1] else match[3]
        line = command.count("\n", 0, match.start(3)) + 1
        prefix = command[command.rfind("\n", 0, match.start()) + 1:match.start()]
        if re.fullmatch(r"\s*(?:\S*/)?cat\s*", prefix) and "|" not in match[0].split("\n", 1)[0]:
            return "\n" * match[0].count("\n")
        if re.search(r"\b(?:bash|sh|zsh)\b", prefix):
            shell(body, line)
        else:
            inline(body, line, True)
        return "\n" * match[0].count("\n")

    command = _HEREDOC.sub(heredoc, command)
    for segment in _SEGMENTS.finditer(command):
        raw = segment.group().strip()
        if not raw or raw.startswith("#"):
            continue
        line = command.count("\n", 0, segment.start()) + 1
        try:
            words = shlex.split(raw)
        except ValueError:
            inline(raw, line)
            continue
        while words and (words[0] in ("env", "command", "exec", "sudo", "time", "if", "then", "do")
                         or re.match(r"^\w+=", words[0])):
            words.pop(0)
        if not words:
            inline(raw, line)
            continue
        exe = os.path.basename(words[0].lstrip("("))
        if exe == "cd" and len(words) > 1:
            cwd = cwd / os.path.expanduser(words[-1])
            continue
        inspection = (exe in _READ_ONLY or words[:2] == ["sed", "-n"] or
                      exe == "git" and any(w in {"grep", "diff", "show", "log", "status"} for w in words[1:]))
        if inspection:
            rest = command[segment.end():].partition("\n")[0]
            if not re.search(r"\$\(|`", raw) and not re.match(r"\|\s*(?:\S*/)?(?:python[\d.]*|[bz]?sh)\b", rest):
                continue
        if exe in _SELF_GUARD_BASENAMES:
            continue
        if _PYTHON.fullmatch(exe):
            kind, target = _python_target(words[1:])
            if kind == "c":
                inline(target, line, True)
                continue
            if kind == "m":
                out.extend((filename, line, col, rule, msg) for _, _, col, rule, msg in lint_python_argv(words[1:]))
                continue
            if kind == "file" and Path(target).name in _SELF_GUARD_BASENAMES:
                continue
        if exe in ("sh", "bash", "zsh") and len(words) > 2 and re.fullmatch("-[a-zA-Z]*c", words[1]):
            shell(words[2], line)
            continue
        inline(raw, line)
        for word in words:
            word = word.rstrip(")`")
            if word.endswith((".py", ".sh", ".bash", ".zsh")):
                path = cwd / os.path.expanduser(word)
                if not path.is_file() and filename != "<shell>":
                    path = Path(filename).parent / word
                if path.is_file():
                    out.extend(_file_reports(path, seen))
    return out


def _file_reports(path: Path, seen: set[Path]) -> list[Report]:
    if path.name in _SELF_GUARD_BASENAMES or path.suffix not in _SHELL | {".py"}:
        return []
    real = path.resolve()
    if real in seen:
        return []
    seen.add(real)
    source = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix in _SHELL:
        return _shell_reports(source, str(path), Path.cwd(), seen)
    return [(str(path), *hit) for hit in lint_mesh_source(source, str(path))]


def lint_shell_command(command: str) -> list[tuple[str, str]]:
    return [(rule, f"{fn}:{line}:{col} {msg}") for fn, line, col, rule, msg
            in _shell_reports(command, "<shell>", Path.cwd(), set())]


def lint_mesh_paths(
    paths: Iterable[str | Path], *,
    skip_dirs: frozenset[str] = frozenset({".venv", ".git", "__pycache__", "node_modules", "build", ".build"}),
) -> list[Report]:
    out = []
    seen = set()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for root, dirs, files in os.walk(path):
                dirs[:] = sorted(set(dirs) - skip_dirs)
                for name in sorted(files):
                    fp = Path(root) / name
                    if fp.is_file():
                        out.extend(_file_reports(fp, seen))
        else:
            out.extend(_file_reports(path, seen))
    return out


lint_no_numpy_source = lint_mesh_source
lint_shell_command_no_numpy = lint_shell_command
lint_no_numpy_paths = lint_mesh_paths


def _main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m mesh_compiler.no_numpy_guard <path> [<path> ...]", file=sys.stderr)
        return 2
    findings = lint_mesh_paths(args)
    for fn, ln, col, kind, msg in findings:
        print(f"{fn}:{ln}:{col} [{kind}] {msg}", file=sys.stderr)
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(_main())
