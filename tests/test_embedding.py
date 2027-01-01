import os
import subprocess
from dataclasses import replace

import pytest

from fibrin.compiler import build_dir
from fibrin.embedding import _flags, embed, script_project
from fibrin.errors import FibrinError
from fibrin.toolchain import Target


def test_static_flags_and_shared_preference(tmp_path):
    target = Target.detect()
    config = {
        "LIBDIR": str(tmp_path),
        "LIBPL": None,
        "LDLIBRARY": "libpython.so",
        "LIBRARY": "libpython.a",
        "MODLIBS": r"-lz \ \  -lm",
        "LINKFORSHARED": "-Xlinker -export-dynamic",
    }
    platform = replace(target, platform="linux", config=config)
    with pytest.raises(FibrinError, match="cannot find libpython"):
        _flags(platform)
    archive = tmp_path / "libpython.a"
    archive.touch()
    flags = _flags(platform)
    assert str(archive) in flags
    assert "-export-dynamic" in flags
    assert "-lz" in flags and "-lm" in flags
    assert "-rpath" not in flags
    assert all(arg.strip() for arg in flags)
    shared = tmp_path / "libpython.so"
    shared.touch()
    flags = _flags(platform)
    assert str(shared) in flags and "-rpath" in flags
    assert str(archive) not in flags
    assert "-export-dynamic" not in flags


def test_executable_runs_the_selected_interpreter(tmp_path):
    script = tmp_path / "app" / "greet-☃.blood"
    script.parent.mkdir()
    script.write_text(
        """\
pub fn start() -> i64 needs { py.Python } fails { py.Error } {
    let helpers = py.import_module("fibrin_embed_helpers")?
    let _ = helpers.method("start", [])?
    py.eval("exit_status")?.as_i64()?
}
"""
    )
    (script.parent / "fibrin_embed_helpers.py").write_text(
        """\
import gc, _json, sys

def start():
    main = sys.modules.pop("__main__")
    assert main.__file__ == sys.argv[0]
    print(sys.executable, sys.argv[0], sys.argv[1], sep="\\n")
    main.exit_status = 23
    del main
    gc.collect()
"""
    )
    target = Target.detect()
    path = tmp_path / "my app"
    with build_dir(script_project(script), release=False) as build:
        embed(build, target, path, "start")
    env = dict(os.environ)
    env.pop("PYTHONSAFEPATH", None)
    env.pop("PYTHONPATH", None)
    run = subprocess.run([path, "--version"], capture_output=True, text=True, cwd=tmp_path, env=env)
    assert run.returncode == 23, run.stderr
    assert run.stdout.splitlines() == [target.executable, str(script), "--version"]
    env["PYTHONSAFEPATH"] = "1"
    run = subprocess.run([path, "ignored"], capture_output=True, text=True, cwd=tmp_path, env=env)
    assert run.returncode == 1
    assert "ModuleNotFoundError" in run.stderr and "fibrin_embed_helpers" in run.stderr
