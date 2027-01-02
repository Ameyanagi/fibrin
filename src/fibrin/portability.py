"""Linux wheel policies. Delegate ELF inspection and repair to auditwheel."""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path

from packaging.utils import parse_wheel_filename

from .errors import FibrinError
from .toolchain import Target, run

REQUIREMENTS = ["auditwheel>=6.8", "patchelf>=0.17.2.1"]
_POLICY = re.compile(
    r"(?:manylinux(?:1|2010|2014|_2_\d+)?|musllinux(?:_1_\d+)?)(?:_(?:x86_64|aarch64))?"
)


def validate_policy(name: str) -> str:
    if name not in ("native", "linux", "pypi") and not _POLICY.fullmatch(name):
        raise FibrinError(
            f"invalid compatibility {name!r}. Use native, pypi, manylinux, musllinux "
            "or an explicit policy such as manylinux_2_34"
        )
    return name


def linux_policy(name: str, target: Target) -> str | None:
    validate_policy(name)
    if name == "native" or (name == "pypi" and target.platform in ("darwin", "win32")):
        return None
    if target.platform != "linux":
        raise FibrinError(f"{name} requires a native Linux build")
    if name == "linux":
        return None
    for arch in ("x86_64", "aarch64"):
        if name.endswith("_" + arch):
            if arch != target.machine:
                raise FibrinError(f"{name} is incompatible with the build machine {target.machine}")
            name = name.removesuffix("_" + arch)
    if name in ("pypi", "manylinux", "musllinux"):
        return "auto"
    return name + "_" + target.machine


def auditwheel() -> list[str]:
    if importlib.util.find_spec("auditwheel"):
        return [sys.executable, "-m", "auditwheel"]
    if path := shutil.which("auditwheel"):
        return [path]
    raise FibrinError(
        "portable Linux wheels require auditwheel and patchelf. "
        "Install them with python -m pip install 'auditwheel>=6.8' patchelf"
    )


def repair(wheel: Path, directory: Path, name: str, policy: str, *, verbose: bool) -> Path:
    """Never relabel a wheel without inspecting and repairing its binaries."""
    directory.mkdir()
    command = [*auditwheel(), "repair", "--plat", policy, "--wheel-dir", str(directory)]
    if policy != "auto":
        command.append("--only-plat")
    run([*command, str(wheel)], verbose=verbose)
    results = list(directory.glob("*.whl"))
    if len(results) != 1:
        raise FibrinError("auditwheel did not produce exactly one wheel")
    repaired = results[0]
    dist, version, build, tags = parse_wheel_filename(wheel.name)
    actual_dist, actual_version, actual_build, actual_tags = parse_wheel_filename(repaired.name)
    if (actual_dist, actual_version, actual_build) != (dist, version, build):
        raise FibrinError("auditwheel changed the distribution name or version")
    if {(t.interpreter, t.abi) for t in tags} != {(t.interpreter, t.abi) for t in actual_tags}:
        raise FibrinError("auditwheel changed the Python ABI")
    platforms = {tag.platform for tag in actual_tags}
    families = ("manylinux", "musllinux")
    required = next((value for value in families if name.startswith(value)), None)
    if not all(value.startswith(required or families) for value in platforms):
        raise FibrinError(f"wheel does not satisfy {name}. Found {sorted(platforms)}")
    if policy != "auto" and policy not in platforms:
        raise FibrinError(f"auditwheel did not confirm the requested policy {policy}")
    return repaired
