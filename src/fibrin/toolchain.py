"""Native toolchain discovery and isolated subprocesses for builds."""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .errors import FibrinError

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "native"

_PROBE = """
import json, sys, sysconfig, platform
config = {k: sysconfig.get_config_var(k) for k in (
    'EXT_SUFFIX', 'Py_GIL_DISABLED', 'LIBDIR', 'LIBPL', 'LDLIBRARY', 'LIBS',
    'SYSLIBS', 'LIBRARY', 'MODLIBS', 'LINKFORSHARED',
    'MACOSX_DEPLOYMENT_TARGET', 'PYTHONFRAMEWORK', 'SOABI',
    'PYTHONFRAMEWORKPREFIX', 'PYTHONFRAMEWORKINSTALLDIR', 'VERSION', 'ABIFLAGS'
)}
if sysconfig.is_python_build():
    config['build_dir'] = sysconfig.get_config_var('abs_builddir')
print(json.dumps({
    'executable': sys.executable, 'impl': sys.implementation.name,
    'version': list(sys.version_info[:3]), 'platform': sys.platform,
    'machine': platform.machine(), 'wheel_platform': sysconfig.get_platform(),
    'include': sysconfig.get_path('include'), 'platinclude': sysconfig.get_path('platinclude'),
    'venv': sys.prefix != sys.base_prefix, 'prefix': sys.prefix, 'base_prefix': sys.base_prefix,
    'config': config,
}))
"""


def run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    verbose: bool = False,
    quiet: bool = False,
    allowed_exit_codes: tuple[int, ...] = (),
) -> str:
    if verbose:
        print("+", shlex.join(command), file=sys.stderr, flush=True)
    try:
        p = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise FibrinError(f"could not run {command[0]}: {exc}") from exc
    if p.returncode and p.returncode not in allowed_exit_codes:
        details = p.stderr.strip()
        try:
            report = json.loads(p.stdout)
        except ValueError:
            report = {}
        if isinstance(report, dict) and report.get("diagnostics"):
            message = "\n".join(report["diagnostics"])
        elif isinstance(report, dict) and report.get("message"):
            message = report["message"]
        else:
            message = p.stdout.strip()
        detail = "\n".join(s for s in [details, message] if s)
        name = Path(command[0]).name
        if name.startswith("fibrin-gen-") and p.returncode == 1 and detail:
            raise FibrinError(detail)
        raise FibrinError(f"{name} exited with {p.returncode}\n{detail}")
    if verbose:
        if p.stderr:
            print(p.stderr.rstrip(), file=sys.stderr)
        if not quiet and p.stdout:
            print(p.stdout.rstrip(), file=sys.stderr)
    return p.stdout


def executable(name: str, default: str, install: str) -> str:
    requested = os.environ.get(name, default)
    found = shutil.which(requested)
    if not found:
        raise FibrinError(f"{requested} was not found. {install} or set {name} to its path")
    return os.path.abspath(found)


def blood_executable() -> str:
    return executable("BLOOD", "blood", "Install Blood from https://github.com/anomalyco/blood")


def cc_command() -> list[str]:
    value = os.environ.get("CC", "clang")
    command = [value] if shutil.which(value) else shlex.split(value)
    if not command or not shutil.which(command[0]):
        raise FibrinError("install Clang, or select a C11 compiler with CC")
    command[0] = os.path.abspath(shutil.which(command[0]) or command[0])
    return command


def blood_env(version: str, offline: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    requested = env.get("BLOOD_TOOLCHAIN", version)
    if requested not in (version, "v" + version, "local"):
        raise FibrinError(
            f"BLOOD_TOOLCHAIN={requested} conflicts with Blood {version}. Unset BLOOD_TOOLCHAIN to use the project pin."
        )
    if requested != "local":
        env["BLOOD_TOOLCHAIN"] = version
    env.setdefault("BLOOD_TOOLCHAIN_AUTO", "0")
    env.setdefault("BLOOD_JOBS", "2")
    env.setdefault("BLOOD_CPU", "generic")
    if offline:
        env["BLOOD_OFFLINE"] = "1"
    return env


def blood_version(compiler: str, version: str, cwd: Path, env: dict[str, str]) -> str:
    """A direct binary or a local toolchain can bypass Blood's version selector."""
    value = run([compiler, "--version"], cwd=cwd, env=env).strip()
    if not re.search(r"\bblood " + re.escape(version) + r"(?=\s|$)", value):
        raise FibrinError(
            f"expected Blood {version}, found {value}. Install the selected toolchain"
        )
    return value


@dataclass(frozen=True)
class Target:
    executable: str
    impl: str
    version: list[int]
    platform: str
    machine: str
    wheel_platform: str
    include: str
    platinclude: str
    venv: bool
    prefix: str
    base_prefix: str
    config: dict

    @classmethod
    def detect(cls, python: str | None = None) -> Target:
        exe = python or sys.executable
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?t?", exe):
            exe = "python" + exe
        target = cls(**json.loads(run([exe, "-I", "-c", _PROBE])))
        if target.impl != "cpython" or target.version[:2] < [3, 11]:
            raise FibrinError("this build requires CPython 3.11 or newer")
        if target.platform not in ("linux", "darwin", "win32") or target.platform != sys.platform:
            raise FibrinError("select a native Linux, macOS or Windows interpreter")
        if target.platform == "win32":
            if (
                target.machine.lower() not in ("amd64", "x86_64")
                or platform.machine().lower() not in ("amd64", "x86_64")
                or target.wheel_platform.replace("-", "_") != "win_amd64"
            ):
                raise FibrinError("Windows builds require x64 CPython on Windows x64")
            return target
        if target.platform == "darwin" and target.machine != "arm64":
            raise FibrinError("Blood static libraries on macOS require Apple Silicon (arm64)")
        if target.machine != platform.machine() or target.machine not in (
            "x86_64",
            "aarch64",
            "arm64",
        ):
            raise FibrinError(f"unsupported target architecture {target.machine!r}")
        return target

    @property
    def free_threaded(self) -> bool:
        return bool(self.config.get("Py_GIL_DISABLED"))

    def abi3_minor(self, setting: bool | str | None) -> int | None:
        if setting == "3.15t":
            if self.version[:2] < [3, 15]:
                raise FibrinError("abi3t requires CPython 3.15 or newer headers")
            return 15
        if setting and self.free_threaded:
            raise FibrinError(
                "abi3 targets GIL CPython. Omit abi3 for a native free-threaded wheel"
            )
        if self.free_threaded or setting is False:
            return None
        minimum = int(setting.split(".")[1]) if isinstance(setting, str) else 11
        if minimum > self.version[1]:
            raise FibrinError(
                f"abi3 for CPython 3.{minimum}+ needs headers from 3.{minimum} or newer"
            )
        return minimum

    def suffix(self, abi3: bool | str | None) -> str:
        if not self.abi3_minor(abi3):
            return self.config["EXT_SUFFIX"]
        if self.platform == "win32":
            return ".pyd"
        return ".abi3t.so" if abi3 == "3.15t" else ".abi3.so"

    def tag(self, abi3: bool | str | None) -> str:
        version = f"cp{self.version[0]}{self.version[1]}"
        minor = self.abi3_minor(abi3)
        if minor:
            tag = f"cp3{minor}-abi3" + (".abi3t" if abi3 == "3.15t" else "")
        else:
            tag = f"{version}-{version}{'t' if self.free_threaded else ''}"
        plat = self.wheel_platform.replace("-", "_").replace(".", "_")
        if self.platform == "darwin":
            # Blood's runtime targets modern macOS. Never advertise an older
            # Python build's deployment target or a universal2 binary.
            plat = f"macosx_15_0_{self.machine}"
        return f"{tag}-{plat}"

    def headers(self) -> list[str]:
        if not (Path(self.include) / "Python.h").exists():
            raise FibrinError(
                f"missing {self.include}/Python.h. Install the interpreter's development headers"
            )
        flags = ["-I" + d for d in dict.fromkeys([self.include, self.platinclude]) if d]
        if self.platform == "darwin":
            flags.append("-mmacosx-version-min=15.0")
        return flags

    def extension_flags(
        self, abi3: bool | str | None, leaf: str, work: Path, strip: bool
    ) -> list[str]:
        flags = self.headers()
        if minor := self.abi3_minor(abi3):
            flags.append(f"-DPy_LIMITED_API=0x03{minor:02x}0000")
        if abi3 == "3.15t":
            flags.append("-DPy_TARGET_ABI3T=0x030f0000")
        if self.platform == "win32":
            if self.free_threaded and not minor:
                flags.append("-DPy_GIL_DISABLED=1")
            return flags
        symbol = f"PyModExport_{leaf}" if abi3 == "3.15t" else f"PyInit_{leaf}"
        if self.platform == "darwin":
            flags += [
                "-bundle",
                "-undefined",
                "dynamic_lookup",
                f"-Wl,-exported_symbol,_{symbol}",
            ]
            if strip:
                flags.append("-Wl,-x")
        else:
            (work / "exports.map").write_text(
                f"{{global: {symbol}; local: *;}};\n", encoding="utf-8"
            )
            flags += ["-shared", "-Wl,--version-script=exports.map", "-Wl,-z,noexecstack"]
            if strip:
                flags.append("-s")
        return flags


def _compile_args(release: bool, embed: bool = False) -> list[str]:
    return [
        *cc_command(),
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Wno-deprecated-declarations",
        "-fPIC",
        "-fvisibility=hidden",
        "-O3" if release else "-O0",
        "-I.",
        "-I" + str(NATIVE),
        *shlex.split(os.environ.get("CPPFLAGS", "")),
        *shlex.split(os.environ.get("CFLAGS", "")),
        *(["-DFIBRIN_EMBED=1"] if embed else []),
        str(NATIVE / "fibrin.c"),
    ]


def compile_bridge(work: Path, output: Path, flags: list[str], verbose: bool) -> None:
    """Compile a development adapter separately when we can reuse it across edits."""
    defines = [f for f in flags if f.startswith(("-I", "-D", "-mmacosx-version-min="))]
    run([*_compile_args(False), *defines, "-c", "-o", str(output)], cwd=work, verbose=verbose)


def link(
    work: Path,
    target: Target,
    output: Path,
    flags: list[str],
    *,
    release: bool,
    verbose: bool,
    embed: bool = False,
    bridge: Path | None = None,
) -> None:
    if bridge:
        frontend = [*cc_command(), str(bridge)]
        flags = [f for f in flags if not f.startswith(("-I", "-D"))]
    else:
        frontend = _compile_args(release, embed)
    command = [
        *frontend,
        "fibrin.a",
        *flags,
        *shlex.split(os.environ.get("LDFLAGS", "")),
        "-lm",
        "-pthread",
        *(["-ldl"] if target.platform == "linux" else []),
        "-o",
        str(output),
    ]
    run(command, cwd=work, verbose=verbose)
