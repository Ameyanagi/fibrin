"""Select a Python runner and execute it against the exact wheel under test."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import tomllib
import zipfile
from pathlib import Path

from .errors import FibrinError
from .paths import ignored
from .project import Project
from .toolchain import Target, run

_IMPORT = """\
import importlib, pathlib, sys
tree = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(tree))
stub = tree.joinpath(*sys.argv[2].split(".")).with_suffix(".pyi")
compile(stub.read_bytes(), str(stub), "exec")
mod = importlib.import_module(sys.argv[2])
location = pathlib.Path(mod.__file__).resolve()
if not location.is_relative_to(tree) or location.suffix not in (".so", ".pyd"):
    raise ImportError(f"{mod.__name__} loaded from {location} outside the wheel")
if sys.argv[3] == "check-gil" and sys._is_gil_enabled():
    raise RuntimeError(f"importing {mod.__name__} enabled the GIL")
"""

# unittest's exit code for empty suites differs between Python releases.
_UNITTEST = """\
import sys, unittest
suite = unittest.main(module=None, argv=["unittest", "discover", *sys.argv[1:]], exit=False)
result = suite.result
if not result.testsRun:
    sys.exit("unittest collected no tests. Install pytest for function-style tests.")
sys.exit(not result.wasSuccessful())
"""


def import_wheel(project: Project, target: Target, tree: Path, *, quiet: bool = False) -> None:
    if not quiet:
        print(f"Checking import of {project.module} from the wheel", flush=True)
    check = target.free_threaded and not project.gil_used
    run(
        [
            target.executable,
            "-I",
            "-c",
            _IMPORT,
            str(tree),
            project.module,
            "check-gil" if check else "skip",
        ],
        cwd=tree,
    )


def python_tests(root: Path) -> list[Path]:
    paths = [*root.glob("test*.py"), *root.glob("*_test.py")]
    folder = root / "tests"
    if folder.is_dir():
        paths.extend(p for p in folder.rglob("*.py") if not ignored(p.relative_to(folder)))
    return sorted(
        {
            p
            for p in paths
            if p.is_file()
            and (p.name.startswith("test") or p.stem.endswith("_test") or p.name == "conftest.py")
        }
    )


def _pytest_config(root: Path) -> str | None:
    """A project can configure testpaths outside the default search roots."""
    for file in ("pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "conftest.py"):
        if (root / file).is_file():
            return file
    for file, section in (("setup.cfg", b"tool:pytest"), ("tox.ini", b"pytest")):
        path = root / file
        if path.is_file() and re.search(rb"(?m)^\s*\[" + section + rb"\]", path.read_bytes()):
            return file
    with (root / "pyproject.toml").open("rb") as stream:
        if "pytest" in tomllib.load(stream).get("tool", {}):
            return "[tool.pytest]"
    return None


def pytest_evidence(root: Path, candidates: list[Path]) -> str | None:
    """Detect tests unittest would silently miss. Don't import project code."""
    if config := _pytest_config(root):
        return config
    for path in candidates:
        rel = path.relative_to(root).as_posix()
        if path.name == "conftest.py" or not path.name.startswith("test"):
            return rel
        if path.parent == root and (root / "tests").is_dir():
            return rel
        # Nested non-packages are invisible to default unittest discovery.
        parent = path.parent
        while parent not in (root, root / "tests"):
            if not (parent / "__init__.py").exists():
                return rel
            parent = parent.parent
        try:
            module = ast.parse(path.read_bytes(), filename=str(path))
        except (SyntaxError, ValueError):
            return rel
        test_cases = {"TestCase", "IsolatedAsyncioTestCase", "FunctionTestCase"}
        for item in module.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith(
                "test"
            ):
                return rel
            if isinstance(item, ast.ClassDef):
                bases = {
                    base.id if isinstance(base, ast.Name) else base.attr
                    for base in item.bases
                    if isinstance(base, (ast.Name, ast.Attribute))
                }
                if bases & test_cases:
                    test_cases.add(item.name)
                elif item.name.startswith("Test"):
                    return rel
            if isinstance(item, ast.ImportFrom) and item.module:
                package = item.module.split(".")[0]
                if package == "pytest":
                    return rel
                if package == "unittest":
                    test_cases.update(
                        n.asname for n in item.names if n.name in test_cases and n.asname
                    )
            if isinstance(item, ast.Import) and any(
                n.name.split(".")[0] == "pytest" for n in item.names
            ):
                return rel
    return None


def test_wheel(
    project: Project,
    target: Target,
    archive: Path,
    runner: str,
    extra: list[str],
    *,
    allow_smoke: bool = False,
    checked_bindings: bool = False,
) -> int:
    tree = archive.parent / "installed"
    with zipfile.ZipFile(archive) as z:
        z.extractall(tree)
    import_wheel(project, target, tree)
    root = project.root
    candidates = python_tests(root)
    if runner == "auto":
        runner = project.test_runner
    if (
        allow_smoke
        and runner == "auto"
        and not extra
        and not candidates
        # A binding suite may consist entirely of reference.py and saved cases.
        and (checked_bindings or not (root / "tests").is_dir())
        and not _pytest_config(root)
    ):
        return 0
    if runner != "unittest":
        probe = "import importlib.util; print(int(importlib.util.find_spec('pytest') is not None))"
        available = run([target.executable, "-I", "-c", probe]).strip() == "1"
        if available:
            runner = "pytest"
        elif runner == "pytest" or (evidence := pytest_evidence(root, candidates)):
            reason = "the requested runner" if runner == "pytest" else evidence
            raise FibrinError(
                f"pytest is required for {reason}. Install pytest in {target.executable} "
                "or select --runner unittest explicitly for a unittest-only suite."
            )
        else:
            runner = "unittest"
    print(f"Running Python tests with {runner} ({target.executable})", flush=True)
    if runner == "pytest":
        args = ["-m", "pytest", "--import-mode=append"]
    else:
        start = "tests" if (root / "tests").is_dir() else "."
        args = ["-c", _UNITTEST, "-s", start]
    env = os.environ.copy()
    # Keep the checkout available to test helpers, behind the fresh wheel.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tree), str(root), env.get("PYTHONPATH"))))
    return subprocess.call([target.executable, "-P", *args, *extra], cwd=root, env=env)
