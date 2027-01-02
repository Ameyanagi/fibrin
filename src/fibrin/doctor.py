"""Report the actual interpreter, package, wheel policy and native toolchain."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

from . import __version__
from .distribution import wheel
from .errors import FibrinError
from .manifest import Layout
from .portability import linux_policy
from .project import TOOLCHAIN, Project, cache_dir
from .scaffold import build_requirement
from .testing import import_wheel, pytest_evidence, python_tests
from .toolchain import Target, blood_env, blood_executable, cc_command, run


def _local_project(path: Path | None) -> Project | None:
    if path is not None:
        return Project.load(path)
    config = Path.cwd() / "pyproject.toml"
    if config.is_file():
        try:
            data = tomllib.loads(config.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise FibrinError(f"{config}: {exc}") from exc
        if (
            "fibrin" in data.get("tool", {})
            or data.get("build-system", {}).get("build-backend") == "fibrin.backend"
        ):
            return Project.load(config)
    return None


def doctor(target: Target, path: Path | None, *, machine: bool, probe: bool) -> int:
    p = _local_project(path)
    pin = p.toolchain if p else TOOLCHAIN
    abi = p.abi3 if p else None
    warnings: list[str] = []
    if p:
        p.check_interpreter(target)
        Layout.resolve(p)
        if p.manifest and not re.search(r"\bffi\s*:", p.manifest.read_text(encoding="utf-8")):
            raise FibrinError('add ffi: Ffi { symbols: ["fb_*"] } to the selected package.blood')
        if p.test_runner != "unittest":
            evidence = pytest_evidence(p.root, python_tests(p.root))
            if evidence or p.test_runner == "pytest":
                pycheck = "import importlib.util;print(int(importlib.util.find_spec('pytest') is not None))"
                if run([target.executable, "-I", "-c", pycheck]).strip() != "1":
                    warnings.append(f"Install pytest in {target.executable} before running verify")
    target.headers()
    compiler = blood_executable()
    blood = run(
        [compiler, "--version"], cwd=p.root if p else None, env=blood_env(pin, offline=True)
    ).strip()
    if not re.search(r"\bblood " + re.escape(pin) + r"\b", blood):
        raise FibrinError(f"expected Blood {pin}, found {blood}. Install the selected toolchain")
    cc = cc_command()
    clang = run([*cc, "--version"]).splitlines()[0]
    policy = p.compatibility if p else "native"
    tag = target.tag(abi)
    repair = linux_policy(policy, target)
    if repair:
        for program in ("auditwheel", "patchelf"):
            if not shutil.which(program):
                warnings.append(f"Install {program} for {policy} wheel repair")
    source = p.toolchain_source if p else "Fibrin default"
    report: dict[str, Any] = {
        "ok": True,
        "fibrin": __version__,
        "requirement": build_requirement(),
        "project": str(p.root) if p else None,
        "module": p.module if p else None,
        "python": {
            "executable": target.executable,
            "version": ".".join(map(str, target.version)),
            "include": target.include,
            "free_threaded": target.free_threaded,
            "venv": target.venv,
        },
        "wheel": {"tag": tag, "abi3": abi, "compatibility": policy, "repair": repair},
        "blood": {"executable": compiler, "version": blood, "toolchain": pin, "source": source},
        "cc": {"command": cc, "version": clang},
        "warnings": warnings,
    }
    if probe:
        if not p:
            raise FibrinError("doctor --probe requires a Fibrin project")
        with tempfile.TemporaryDirectory(dir=cache_dir()) as tmp:
            tree = Path(tmp) / "installed"
            archive = wheel(p, target, Path(tmp), release=False, offline=True)
            with zipfile.ZipFile(archive) as z:
                z.extractall(tree)
            import_wheel(p, target, tree, quiet=machine)
            report["probe"] = archive.name
    if machine:
        print(json.dumps(report))
    else:
        print(f"fibrin {__version__} ({report['requirement']})")
        if p:
            print(f"{p.module} in {p.root}")
        print(f"{target.executable} ({tag}, {policy})")
        print(f"{blood} [pinned by {source}]")
        print(clang)
        for warning in warnings:
            print(f"Warning: {warning}")
    return 0
