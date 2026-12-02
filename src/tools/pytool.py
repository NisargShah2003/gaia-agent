"""python: run model-written Python in a locked-down child process.

This is a *guard rail*, not a security boundary. The code comes from our own LLM, not from an
attacker, so the goal is "a buggy or silly snippet cannot hang the run, wipe files, read the
API keys or phone home", which is what these layers do:

  * separate process, so a crash / infinite loop / memory blow-up never touches the agent
  * hard timeout (config.PY_TIMEOUT_S) plus CPU / file-size rlimits (and memory on Linux)
  * the child gets a scrubbed environment: none of our API keys are visible to it
  * an audit hook inside the child refuses network, subprocesses, deleting or writing files
    outside its temp dir, and opening any ".env" file

A determined program could still get around an audit hook; do not feed this untrusted input.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .. import config
from .base import register

# Runs inside the child process. Kept as a string so the child starts with the guard already
# installed, before any user code is compiled.
_RUNNER = r'''
import ast, os, sys, runpy

TMP = os.path.realpath(sys.argv[1])
USER_FILE = sys.argv[2]
ECHO_LAST = sys.argv[3] == "1"

try:
    import resource
    cpu = int(os.environ.get("PY_CPU_S", "20"))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (20_000_000, 20_000_000))
    if sys.platform.startswith("linux"):          # RLIMIT_AS is unreliable on macOS
        resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))
except Exception:
    pass

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_BLOCKED = {
    "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
    "subprocess.Popen", "os.system", "os.fork", "os.forkpty", "os.posix_spawn", "os.spawn",
    "os.exec", "webbrowser.open",
}

def _inside_tmp(p):
    try:
        return os.path.realpath(os.fsdecode(p)).startswith(TMP)
    except Exception:
        return False

def _guard(event, args):
    if event in _BLOCKED:
        raise PermissionError(f"blocked in the python tool: {event}")
    if event in ("os.remove", "os.rmdir", "os.rename", "os.truncate", "os.chmod", "os.chown",
                 "shutil.rmtree", "shutil.move", "shutil.copyfile", "os.mkdir", "os.symlink"):
        paths = [a for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))]
        if not all(_inside_tmp(p) for p in paths):
            raise PermissionError(f"blocked in the python tool: {event} outside the temp dir")
    if event == "open":
        path, mode, flags = (list(args) + [None, None])[:3]
        if isinstance(path, (str, bytes, os.PathLike)):
            if os.path.basename(os.fsdecode(path)).startswith(".env"):
                raise PermissionError("blocked in the python tool: .env files")
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                      (isinstance(flags, int) and flags & _WRITE_FLAGS)
            if writing and not _inside_tmp(path):
                raise PermissionError("blocked in the python tool: writing outside the temp dir")

os.chdir(TMP)
sys.addaudithook(_guard)

if ECHO_LAST:
    # Like a notebook: if the last statement is a bare expression, print its value.
    src = open(USER_FILE, encoding="utf-8").read()
    tree = ast.parse(src, USER_FILE)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    g = {"__name__": "__main__"}
    exec(compile(tree, USER_FILE, "exec"), g)
    if last is not None:
        val = eval(compile(last, USER_FILE, "eval"), g)
        if val is not None:
            print(repr(val) if not isinstance(val, str) else val)
else:
    sys.path.insert(0, os.path.dirname(os.path.realpath(USER_FILE)))
    runpy.run_path(USER_FILE, run_name="__main__")
'''


def run_python(code: str | None = None, script_path: str | None = None,
               attached: str | None = None, timeout: float | None = None) -> str:
    """Execute `code` (or the file at `script_path`) in the sandboxed child. Returns text for the LLM."""
    timeout = timeout or config.PY_TIMEOUT_S
    with tempfile.TemporaryDirectory(prefix="gaia_py_") as tmp:
        tmp_dir = Path(tmp)
        runner = tmp_dir / "_runner.py"
        runner.write_text(_RUNNER, encoding="utf-8")
        if code is not None:
            target, echo = tmp_dir / "snippet.py", "1"
            target.write_text(code, encoding="utf-8")
        else:
            target, echo = Path(script_path), "0"      # run an existing file exactly as it is

        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": tmp,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "PY_CPU_S": str(int(timeout)),
        }
        if attached:
            env["ATTACHED_FILE"] = attached
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner), tmp, str(target), echo],
                cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: the code ran longer than {timeout:.0f}s and was stopped. Make it faster or simpler."

    out = (proc.stdout or "").rstrip()
    err = (proc.stderr or "").rstrip()
    if proc.returncode != 0:
        tail = "\n".join(err.splitlines()[-12:])
        if "blocked in the python tool: socket" in err:
            return ("ERROR: network access is blocked in the python tool (it has no internet). Get web content with fetch_page / search / "
                    "wikipedia, then paste the data you need into your code.")
        return (f"ERROR (exit code {proc.returncode}):\n{tail}" + (f"\n--- output before the error ---\n{out}" if out else ""))
    if not out:
        return "(the code ran fine but printed nothing: use print(...) to show the result)"
    return out


@register(
    "python",
    'Run Python 3 (pandas, numpy, openpyxl available). args: {"code": "print(2+2)"} runs your snippet; '
    '{"run_attached": true} runs the attached .py file exactly as it is. Only what is printed (or the value '
    "of the last expression) comes back. The attached file's path is in the variable-like env var "
    'ATTACHED_FILE: os.environ["ATTACHED_FILE"]. No internet, no installing packages, 20s limit. '
    "Use it for any arithmetic, counting, table or data work instead of doing it in your head.",
)
def python(ctx: dict, code: str | None = None, run_attached: bool = False) -> str:
    attached = ctx.get("file_path")
    if run_attached:
        if not attached or not str(attached).lower().endswith(".py"):
            return "ERROR: there is no attached .py file to run."
        return run_python(script_path=attached, attached=attached)
    if not code or not str(code).strip():
        return 'ERROR: give {"code": "..."} or {"run_attached": true}.'
    return run_python(code=str(code), attached=attached)
