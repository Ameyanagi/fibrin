"""Compile standalone Blood programs linked to the selected CPython runtime."""

from __future__ import annotations

import json
import os
import re
import shlex
from pathlib import Path

from packaging.version import Version
from pyproject_metadata import StandardMetadata

from .compiler import Build
from .errors import FibrinError
from .project import Project
from .signatures import parse_signature
from .toolchain import Target, link


def script_project(script: Path, module: str | None = None) -> Project:
    script = script.resolve()
    if not script.is_file() or script.suffix != ".blood":
        raise FibrinError(f"expected a Blood source file, got {script}")
    source = script.read_text(encoding="utf-8")
    found = re.search(r"(?m)^\s*namespace\s+([a-zA-Z_][\w.]*)", source, re.ASCII)
    namespace = found[1] if found else module or "fibrin_program"
    name = module or "fibrin_program"
    return Project(
        script.parent,
        StandardMetadata(name=name, version=Version("0.0.0")),
        name,
        namespace,
        script,
        script.parent / "python",
    )


def _literal(path: str) -> str:
    return '"' + "".join(f"\\{b:03o}" for b in os.fsencode(path)) + '"'


def _flags(target: Target) -> list[str]:
    config = target.config
    dirs = [Path(x) for x in (config.get("build_dir"), config["LIBDIR"], config["LIBPL"]) if x]
    library = config["LDLIBRARY"] or ""
    flags = target.headers()
    candidates = [
        directory / library for directory in dirs if library and not library.endswith(".a")
    ]
    if target.platform == "darwin":
        # python.org, Homebrew and setup-python place the framework in
        # different locations. Link the interpreter's actual versioned binary.
        version = config["VERSION"]
        abi = config.get("ABIFLAGS") or ""
        framework = config.get("PYTHONFRAMEWORK")
        candidates += [directory / f"libpython{version}{abi}.dylib" for directory in dirs]
        if framework:
            candidates.append(Path(target.base_prefix) / framework)
            if config.get("PYTHONFRAMEWORKINSTALLDIR"):
                candidates.append(Path(config["PYTHONFRAMEWORKINSTALLDIR"]) / framework)
            for prefix in (config.get("PYTHONFRAMEWORKPREFIX"), "/Library/Frameworks"):
                if prefix:
                    candidates.append(
                        Path(prefix) / f"{framework}.framework" / "Versions" / version / framework
                    )
    for archive in dict.fromkeys([library, config.get("LIBRARY") or ""]):
        if archive.endswith(".a"):
            # Some distributions also provide a position-independent archive.
            candidates.extend(directory / (archive[:-2] + "-pic.a") for directory in dirs)
            candidates.extend(directory / archive for directory in dirs)
    candidate = next((p for p in candidates if p.is_file()), None)
    if candidate is None:
        paths = ", ".join(str(p) for p in candidates)
        raise FibrinError(f"cannot find libpython for {target.executable}. Checked {paths}")
    if candidate.suffix != ".a":
        flags.extend([str(candidate), "-Xlinker", "-rpath", "-Xlinker", str(candidate.parent)])
    else:
        # Imported extension modules can use Python APIs the host never calls.
        # Retain the whole archive and make those symbols visible to dlopen.
        if target.platform == "darwin":
            flags.extend(["-Xlinker", "-force_load", "-Xlinker", str(candidate)])
            export = "-Wl,-export_dynamic"
        else:
            flags.extend(["-Wl,--whole-archive", str(candidate), "-Wl,--no-whole-archive"])
            export = "-Wl,--export-dynamic"
        flags.extend(shlex.split(config.get("LINKFORSHARED") or export))
        flags.extend(arg for arg in shlex.split(config.get("MODLIBS") or "") if arg.strip())
    for field in ("LIBS", "SYSLIBS"):
        flags.extend(shlex.split(config.get(field) or ""))
    return flags


def embed(build: Build, target: Target, output: Path, entry: str = "run") -> None:
    build.stage()
    program = build.project
    if not re.fullmatch(r"[A-Za-z_]\w*", entry, re.ASCII):
        raise FibrinError("entry must be a Blood function name")
    path = f"{program.namespace}.{entry}"
    info = json.loads(build.blood("--json", "show", "--sig", "--docs", path, quiet=True))
    sig = parse_signature(info["sig"])
    if (
        sig.params
        or sig.result not in ("()", "u8", "i32", "i64")
        or set(sig.needs) - {"py.Python"}
        or set(sig.failures) - {"py.Error"}
    ):
        raise FibrinError(
            "expected pub fn run() needs { py.Python } fails { py.Error } "
            "returning (), u8, i32 or i64"
        )
    call = f"r#{entry}()" + ("?" if sig.failures else "")
    result = {
        "()": f"{call}\n    py.int(0)?",
        "i64": f"py.int({call})?",
    }.get(sig.result, f"py.int(({call}).to_i64())?")
    adapter = f"""namespace {program.namespace}

priv fn fibrin_program_entry() -> py.Object needs {{ py.Python }} fails {{ py.Error }} {{
    {result}
}}

@export("fb_main")
pub fn fibrin_main() -> u64 {{
    provide {{ py.Python }} {{ py.finish(try fibrin_program_entry()) }}
}}
"""
    (build.source / "fibrin_entry.blood").write_text(adapter, encoding="utf-8")
    script = program.source
    (build.work / "fibrin_host.h").write_text(
        f"#define FB_PYTHON {_literal(target.executable)}\n"
        f"#define FB_SCRIPT {_literal(str(script))}\n"
        f"#define FB_SCRIPT_DIR {_literal(str(script.parent))}\n",
        encoding="ascii",
    )
    flags = _flags(target)
    build.archive()
    flags.extend(build.link_args)
    link(
        build.work,
        target,
        output.resolve(),
        flags,
        release=build.release,
        verbose=build.verbose,
        embed=True,
    )
