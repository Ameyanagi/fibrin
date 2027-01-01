"""The fibrin command line. Build operations share the PEP 517 implementation."""

from __future__ import annotations

import argparse
import ast
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

from . import __version__
from .compiler import build_dir
from .distribution import atomic_output, sdist, wheel, wheels
from .embedding import embed, script_project
from .errors import FibrinError
from .project import TOOLCHAIN, Project, cache_dir
from .scaffold import create
from .toolchain import Target, blood_env, blood_executable, cc_command, run


def _common(p: argparse.ArgumentParser, *, multiple: bool = False) -> None:
    p.add_argument("-r", "--release", action="store_true", help="optimize the native build")
    p.add_argument("-v", "--verbose", action="store_true", help="print the tool invocations")
    p.add_argument("--offline", action="store_true", help="disable Blood dependency downloads")
    p.add_argument(
        "-i",
        "--interpreter",
        action="append" if multiple else "store",
        metavar="PYTHON",
        help="Python executable or version" + (" (repeatable)" if multiple else ""),
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="fibrin", description="Build Python extensions and applications in Blood."
    )
    root.add_argument("-V", "--version", action="version", version=f"fibrin {__version__}")
    commands = root.add_subparsers(dest="cmd", title="commands", required=True)
    for cmd, help_ in (("new", "create a project"), ("init", "initialize an existing directory")):
        p = commands.add_parser(cmd, help=help_)
        if cmd == "init":
            p.add_argument("path", type=Path, nargs="?", default=Path.cwd())
        else:
            p.add_argument("path", type=Path)
        p.add_argument("--name", help="distribution name (defaults to the directory name)")
        p.add_argument(
            "--mixed", action="store_true", help="include a Python package around the native module"
        )

    for cmd, help_ in (
        ("build", "build a wheel"),
        ("develop", "build and install into a virtual environment"),
        ("check", "type-check generated and handwritten Blood"),
        ("stubgen", "write a Python type stub"),
        ("sdist", "build a source distribution"),
        ("test", "run Python tests against a freshly built wheel"),
        ("publish", "build a release wheel and source archive, then upload them"),
    ):
        p = commands.add_parser(cmd, help=help_)
        p.add_argument(
            "path",
            nargs="?",
            default=Path.cwd(),
            type=Path,
            help="project directory or pyproject.toml",
        )
        if cmd != "sdist":
            _common(p, multiple=cmd in ("build", "publish"))
            abi = p.add_mutually_exclusive_group()
            abi.add_argument(
                "--abi3",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="override stable-ABI selection",
            )
            abi.add_argument(
                "--abi3t",
                action="store_const",
                dest="abi3",
                const="3.15t",
                help="build one stable wheel for standard and free-threaded CPython 3.15+",
            )
            abi.add_argument(
                "--abi3-min",
                choices=("3.11", "3.12", "3.13", "3.14", "3.15"),
                dest="abi3",
                help="choose the stable ABI minimum on standard CPython",
            )
            p.add_argument("--strip", action="store_true", help="strip local symbols")
        if cmd in ("build", "publish"):
            p.add_argument(
                "--compatibility",
                "--compat",
                metavar="POLICY",
                help="native, pypi, manylinux, musllinux or an explicit policy such as manylinux_2_34",
            )
        if cmd in ("build", "publish", "sdist", "stubgen"):
            p.add_argument("-o", "--out", type=Path, help="output directory (default: dist)")
        if cmd == "build":
            p.add_argument("--sdist", action="store_true", help="also build the source archive")
        if cmd == "develop":
            p.add_argument("--no-deps", action="store_true", help="do not install dependencies")
        if cmd == "test":
            p.add_argument("--runner", choices=("auto", "pytest", "unittest"), default="auto")
        if cmd == "publish":
            p.add_argument(
                "--dry-run", action="store_true", help="build and validate without uploading"
            )
            p.add_argument("--repository-url", help="custom Python package upload URL")

    for cmd, help_ in (
        ("embed", "build an executable that embeds Python"),
        ("run", "run a Blood file with embedded Python"),
    ):
        p = commands.add_parser(cmd, help=help_)
        _common(p)
        p.add_argument("script", type=Path)
        p.add_argument("--entry", default="run", help="Blood entry function (default: run)")
        if cmd == "embed":
            p.add_argument("-o", "--out", type=Path, help="executable path")
    doctor = commands.add_parser("doctor", help="check the Python and native toolchains")
    doctor.add_argument("-i", "--interpreter", metavar="PYTHON")
    return root


def _target(opts: argparse.Namespace) -> Target:
    interpreter = opts.interpreter
    if isinstance(interpreter, list):
        interpreter = interpreter[0]
    if not interpreter and os.environ.get("VIRTUAL_ENV"):
        interpreter = str(Path(os.environ["VIRTUAL_ENV"]) / "bin" / "python")
    return Target.detect(interpreter)


def _install(target: Target, project: Project, archive: Path, no_deps: bool) -> int:
    uv = shutil.which("uv")
    if uv:
        cmd = [
            uv,
            "pip",
            "install",
            "--python",
            target.executable,
            "--reinstall-package",
            project.metadata.name,
        ]
    else:
        cmd = [target.executable, "-m", "pip", "install", "--force-reinstall"]
    if no_deps:
        cmd.append("--no-deps")
    return subprocess.call([*cmd, str(archive)])


def _test(project: Project, target: Target, archive: Path, runner: str, extra: list[str]) -> int:
    tree = archive.parent / "installed"
    with zipfile.ZipFile(archive) as z:
        z.extractall(tree)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tree), env.get("PYTHONPATH"))))
    if runner == "auto":
        probe = "import importlib.util; print('pytest' if importlib.util.find_spec('pytest') else 'unittest')"
        runner = run([target.executable, "-c", probe], cwd=project.root, env=env).strip()
    args = ["pytest"] if runner == "pytest" else ["unittest", "discover", "-s", "tests"]
    return subprocess.call([target.executable, "-m", *args, *extra], cwd=project.root, env=env)


def _publish(opts: argparse.Namespace, artifacts: list[Path]) -> int:
    paths = [str(path) for path in artifacts]
    if twine := shutil.which("twine"):
        run([twine, "check", "--strict", *paths], verbose=opts.verbose)
    if opts.dry_run:
        print("Dry run complete. No files uploaded.")
        return 0
    if twine:
        args = [twine, "upload"]
        if opts.repository_url:
            args += ["--repository-url", opts.repository_url]
    elif uv := shutil.which("uv"):
        args = [uv, "publish"]
        if opts.repository_url:
            args += ["--publish-url", opts.repository_url]
    else:
        raise FibrinError("install twine or uv to upload packages")
    return subprocess.call([*args, *paths])


def dispatch(opts: argparse.Namespace, extra: list[str]) -> int:
    cmd = opts.cmd
    if cmd in ("new", "init"):
        dest = create(opts.path, name=opts.name, mixed=opts.mixed, init=cmd == "init")
        print(f"Created {dest}\nRun 'fibrin test' inside this directory.")
        return 0
    if cmd == "sdist":
        project = Project.load(opts.path)
        print(sdist(project, opts.out or project.root / "dist"))
        return 0
    target = _target(opts)
    if cmd == "doctor":
        print(f"fibrin {__version__}")
        print(f"{target.executable} ({target.tag(None)})")
        target.headers()
        print(
            run([blood_executable(), "--version"], env=blood_env(TOOLCHAIN, offline=True)).strip()
        )
        print(run([*cc_command(), "--version"]).splitlines()[0])
        return 0

    build_opts = dict(
        verbose=opts.verbose,
        release=opts.release or cmd == "publish",
        strip=getattr(opts, "strip", False),
        offline=opts.offline,
    )
    if cmd in ("embed", "run"):
        with build_dir(script_project(opts.script), **build_opts) as build:
            if cmd == "run":
                exe = build.work / "program"
                embed(build, target, exe, opts.entry)
                return subprocess.call([str(exe), *extra])
            path = opts.out or opts.script.with_suffix("")
            if path.exists() and path.samefile(opts.script):
                raise FibrinError("program output cannot replace the Blood source")
            with atomic_output(path) as temp:
                embed(build, target, temp, opts.entry)
            print(path)
            return 0

    project = Project.load(opts.path)
    if opts.abi3 is not None:
        project = replace(project, abi3=opts.abi3)
    dest = getattr(opts, "out", None) or project.root / "dist"
    if cmd in ("check", "stubgen"):
        with build_dir(project, **build_opts) as build:
            spec = build.generate()
            stubs = build.work / "interface.pyi"
            ast.parse(stubs.read_text(encoding="utf-8"))
            build.blood("check")
            if cmd == "check":
                print(f"Checked {spec.name} ({len(spec.functions)} bindings)")
            else:
                path = dest / project.module_path.with_suffix(".pyi")
                with atomic_output(path) as temp:
                    shutil.copyfile(stubs, temp)
                print(path)
        return 0
    if cmd in ("develop", "test"):
        if cmd == "develop" and not target.venv:
            raise FibrinError("activate a virtual environment or use -i /path/to/venv/bin/python")
        with tempfile.TemporaryDirectory(dir=cache_dir(), prefix="dev-") as tmp:
            path = wheel(project, target, Path(tmp), editable=cmd == "develop", **build_opts)
            if cmd == "test":
                return _test(project, target, path, opts.runner, extra)
            return _install(target, project, path, opts.no_deps)
    if opts.compatibility is not None:
        project = replace(project, compatibility=opts.compatibility)
    elif cmd == "publish" and project.compatibility == "native":
        project = replace(project, compatibility="pypi")
    targets = [target, *(Target.detect(exe) for exe in (opts.interpreter or [])[1:])]
    artifacts = wheels(project, targets, dest, **build_opts)
    if cmd == "publish" or opts.sdist:
        artifacts.append(sdist(project, dest))
    for artifact in artifacts:
        print(artifact, flush=True)
    if cmd == "publish":
        return _publish(opts, artifacts)
    return 0


def main(args: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if args is None else args)
    extra = []
    if args and args[0] in ("test", "run") and "--" in args:
        i = args.index("--")
        args, extra = args[:i], args[i + 1 :]
    opts = parser().parse_args(args)
    try:
        return dispatch(opts, extra)
    except (FibrinError, OSError) as exc:
        print(f"fibrin: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
