"""Build a single Windows .pyd through Blood's native cdylib linker."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from .compiler import RUNTIME, Build
from .errors import FibrinError
from .manifest import windows_link
from .toolchain import NATIVE, Target, blood_env, blood_executable, run


def import_library(target: Target, abi3: bool | str | None) -> Path:
    """Use the import library from the interpreter whose headers we selected."""
    stable = target.abi3_minor(abi3)
    threaded = "t" if target.free_threaded else ""
    name = "python3.lib" if stable else f"python3{target.version[1]}{threaded}.lib"
    for base in (target.base_prefix, target.prefix):
        candidate = Path(base) / "libs" / name
        if candidate.is_file():
            return candidate
    raise FibrinError(
        f"missing {name} in {target.base_prefix}/libs. Install the CPython development files"
    )


def _declarations(source: str) -> str:
    """Keep Blood responsible for lowering slices, mutable arguments and records."""
    signatures = re.findall(r'^@export\("fb_\w+"\)\s*\npub fn [^{}\n]+\{', source, re.MULTILINE)
    if not signatures or len(signatures) != source.count('\n@export("fb_'):
        raise FibrinError("unrecognized generated Blood export in Windows build")
    text = ["namespace fibrin"]
    for signature in signatures:
        ty = signature.partition(" -> ")[2].removesuffix("{").strip()
        value = {"": "()", "()": "()", "bool": "false", "f32": "0.0", "f64": "0.0"}.get(ty, "0")
        text.append(f"{signature} {value} }}")
    return "\n\n".join(text) + "\n"


def _header(build: Build) -> Path:
    # Blood emits a header only after a successful link. Generate one from the
    # export signatures in a separate package, before compiling the real C code.
    # The declaration DLL is never loaded, linked or included in the wheel.
    tmp = build.work / "declarations"
    interface = tmp / "fibrin_api.h"
    if interface.exists():
        return interface
    src = tmp / "src"
    src.mkdir(parents=True)
    manifest = (RUNTIME / "package.blood").read_text(encoding="utf-8")
    manifest = re.sub(r'toolchain: "[^"]+"', f'toolchain: "{build.project.toolchain}"', manifest)
    (tmp / "package.blood").write_text(manifest, encoding="utf-8")
    shutil.copyfile(RUNTIME / "src/complex.blood", src / "complex.blood")
    source = (build.work / "bindings.blood").read_text(encoding="utf-8")
    (src / "lib.blood").write_text(_declarations(source), encoding="utf-8")
    run(
        [
            blood_executable(),
            "--db",
            str(tmp / "store"),
            "build",
            "--emit",
            "cdylib",
            "--dev",
            "--emit-header",
            str(interface),
            "-o",
            str(tmp / "declarations.dll"),
        ],
        cwd=tmp,
        env=blood_env(build.project.toolchain, True),
        verbose=build.verbose,
    )
    return interface


def _exports(path: Path) -> list[str]:
    return sorted(
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("extern ") and " fb_" in line
    )


def extension(build: Build, target: Target, native: Path, flags: list[str]) -> None:
    if any(os.environ.get(k) for k in ("CFLAGS", "CPPFLAGS", "LDFLAGS")):
        raise FibrinError(
            "Windows links through Blood. Use Ffi.windows for native flags and unset CFLAGS, CPPFLAGS and LDFLAGS."
        )
    library = import_library(target, build.project.abi3)
    header = _header(build)
    directory = build.package / "fibrin_windows"
    if directory.exists():
        raise FibrinError("the staged package already contains a fibrin_windows directory")
    manifest = build.package / "package.blood"
    original = manifest.read_text(encoding="utf-8")
    revised = windows_link(
        original,
        {
            "c_sources": ["fibrin_windows/bridge.c"],
            "include_dirs": ["fibrin_windows/python"],
            "lib_dirs": ["fibrin_windows/libs"],
            "libs": [library.stem],
        },
    )
    directory.mkdir()
    try:
        for path in NATIVE.iterdir():
            if path.suffix in (".c", ".h"):
                shutil.copyfile(path, directory / path.name)
        shutil.copyfile(build.work / "fibrin_extension.c", directory / "fibrin_extension.c")
        shutil.copyfile(header, directory / header.name)
        for prefix in dict.fromkeys([target.include, target.platinclude]):
            if prefix:
                shutil.copytree(prefix, directory / "python", dirs_exist_ok=True)
        (directory / "libs").mkdir()
        shutil.copyfile(library, directory / "libs" / library.name)
        defines = [f"#define {f[2:].replace('=', ' ', 1)}" for f in flags if f.startswith("-D")]
        defines += [
            "#define fibrin_last_trap_code blood_last_trap_code",
            "#define fibrin_last_trap_msg blood_last_trap_msg",
            '#include "fibrin.c"',
        ]
        (directory / "bridge.c").write_text("\n".join(defines) + "\n", encoding="ascii")
        manifest.write_text(revised, encoding="utf-8")
        linked = build.work / "fibrin_windows.dll"
        actual = build.work / "windows.h.generated"
        build.blood(
            "build",
            "--emit",
            "cdylib",
            "--emit-header",
            str(actual),
            "--release" if build.release else "--dev",
            "-o",
            str(linked),
        )
        expected = _exports(header)
        if not expected or expected != _exports(actual):
            raise FibrinError(
                "the Windows library exports differ from the generated Blood interface"
            )
        shutil.copyfile(linked, native)
    finally:
        manifest.write_text(original, encoding="utf-8")
        shutil.rmtree(directory)
